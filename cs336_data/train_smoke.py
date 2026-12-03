"""Exercise the staff training loop with a small local CPU configuration."""

import argparse
import json
import logging
from pathlib import Path
from time import perf_counter

import torch

from cs336_basics.train_config import Config, ModelConfig, PathsConfig, TrainingConfig


class _ValidationLog(logging.Handler):
    def __init__(self, eval_interval: int, steps: int):
        super().__init__()
        self.eval_interval = eval_interval
        self.steps = steps
        self.started = perf_counter()
        self.rows = []

    def emit(self, record: logging.LogRecord) -> None:
        message = record.getMessage()
        prefix, separator, loss = message.partition(": ")
        if separator and prefix in (
            "Estimated validation loss",
            "Final estimated validation loss",
        ):
            step = (
                self.steps
                if prefix.startswith("Final")
                else (len(self.rows) + 1) * self.eval_interval + 1
            )
            self.rows.append(
                {
                    "step": step,
                    "seconds": perf_counter() - self.started,
                    "valid_loss": float(loss),
                }
            )


def _write_curve(rows: list[dict], path: Path) -> None:
    low = min(row["valid_loss"] for row in rows)
    high = max(row["valid_loss"] for row in rows)
    margin = max((high - low) * 0.1, 0.01)
    lo, hi = low - margin, high + margin
    final_step = rows[-1]["step"]
    elements = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="640" height="360" viewBox="0 0 640 360">',
        "<title>Validation loss in the local CPU run</title>",
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="system-ui, sans-serif" fill="#233042" font-size="13">',
        '<text x="60" y="28" font-weight="bold" font-size="19">Validation loss (nats/token)</text>',
        '<path d="M 60 50 V 290 H 600" fill="none" stroke="#65788b"/>',
        '<text x="60" y="311" text-anchor="middle">0</text>',
        f'<text x="600" y="311" text-anchor="middle">{final_step}</text>',
        '<text x="330" y="338" text-anchor="middle">Gradient steps</text>',
    ]
    for index in range(5):
        y = 290 - index * 60
        tick = lo + index * (hi - lo) / 4
        elements.append(f'<line x1="60" x2="600" y1="{y}" y2="{y}" stroke="#e2e9ef"/>')
        elements.append(f'<text x="52" y="{y + 4}" text-anchor="end">{tick:.3f}</text>')
    coordinates = [
        (
            60 + 540 * row["step"] / final_step,
            290 - 240 * (row["valid_loss"] - lo) / (hi - lo),
        )
        for row in rows
    ]
    points = " ".join(f"{x:.2f},{y:.2f}" for x, y in coordinates)
    elements.append(
        f'<polyline points="{points}" fill="none" stroke="#1757a5" stroke-width="2.5"/>'
    )
    elements.extend(
        f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3" fill="#1757a5"/>'
        for x, y in coordinates
    )
    elements.append("</g></svg>")
    path.write_text("\n".join(elements) + "\n", encoding="utf-8")


def run_smoke(
    train_bin: Path, valid_bin: Path, output: Path, *, steps: int = 12, threads: int = 2
) -> dict:
    """Validate loading, optimization and evaluation using the original staff functions."""
    from scripts.train import logger, train_from_config

    if train_bin.resolve() == valid_bin.resolve():
        raise ValueError("Training and validation require separate token files")
    if steps < 2 or threads < 1:
        raise ValueError("Needs at least two training steps and one CPU thread")
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(threads)
    torch.manual_seed(0)
    evaluation_interval = max(1, steps // 4)
    cfg = Config(
        paths=PathsConfig(train_bin, valid_bin, output),
        model=ModelConfig(
            context_length=16, d_model=32, d_ff=64, num_layers=1, num_heads=4
        ),
        training=TrainingConfig(
            device="cpu",
            dtype="float32",
            compile=False,
            train_batch_size=4,
            eval_batch_size=4,
            train_steps=steps,
            eval_interval=evaluation_interval,
            eval_iterations=3,
        ),
    )
    handler = _ValidationLog(evaluation_interval, steps)
    old_level = logger.level
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    try:
        train_from_config(cfg)
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)
    result = {
        "device": "cpu",
        "training_tokens": steps
        * cfg.training.train_batch_size
        * cfg.model.context_length,
        "evaluation_tokens_per_point": cfg.training.eval_batch_size
        * cfg.model.context_length
        * cfg.training.eval_iterations,
        "best_local_validation_loss": min(row["valid_loss"] for row in handler.rows),
        "measurements": handler.rows,
    }
    (output / "metrics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    _write_curve(handler.rows, output / "validation.svg")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_bin", type=Path)
    parser.add_argument("valid_bin", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    print(json.dumps(run_smoke(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
