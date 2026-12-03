"""Filter Common Crawl WET shards into one JSON Lines record per kept document."""

import argparse
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import repeat
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

from .classifiers import identify_language
from .extraction import iter_archive_text
from .harmful_content import classify_nsfw, classify_toxic_speech
from .pii import mask_emails, mask_ips, mask_phone_numbers
from .quality_classifier import classify_quality
from .quality_rules import passes_gopher_quality


REJECTIONS = ("empty", "language", "nsfw", "toxicity", "gopher", "quality_classifier")


@dataclass(frozen=True)
class FilterConfig:
    language_threshold: float | None = 0.7
    harmful_threshold: float | None = None
    quality_threshold: float | None = None


def _filter_shard(source: Path, output: Path, config: FilterConfig) -> Counter[str]:
    counts: Counter[str] = Counter()
    stage = NamedTemporaryFile(
        dir=output.parent, mode="w", encoding="utf-8", delete=False
    )
    stage_path = Path(stage.name)
    try:
        with stage:
            for _, text in iter_archive_text(source, record_type="conversion"):
                counts["read"] += 1
                if not text.strip():
                    counts["empty"] += 1
                    continue
                if config.language_threshold is not None:
                    label, confidence = identify_language(text)
                    if label != "en" or confidence < config.language_threshold:
                        counts["language"] += 1
                        continue
                if config.harmful_threshold is not None:
                    label, confidence = classify_nsfw(text)
                    if label == "nsfw" and confidence >= config.harmful_threshold:
                        counts["nsfw"] += 1
                        continue
                    label, confidence = classify_toxic_speech(text)
                    if label == "toxic" and confidence >= config.harmful_threshold:
                        counts["toxicity"] += 1
                        continue
                if not passes_gopher_quality(text):
                    counts["gopher"] += 1
                    continue
                if config.quality_threshold is not None:
                    label, confidence = classify_quality(text)
                    if label == "cc" and confidence >= config.quality_threshold:
                        counts["quality_classifier"] += 1
                        continue
                for mask, key in (
                    (mask_emails, "emails"),
                    (mask_ips, "ipv4"),
                    (mask_phone_numbers, "phones"),
                ):
                    text, count = mask(text)
                    counts[f"masked_{key}"] += count
                stage.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
                counts["kept"] += 1
        stage_path.replace(output)
    finally:
        stage_path.unlink(missing_ok=True)
    return counts


def filter_wet_files(
    sources: list[Path], output_directory: Path, config: FilterConfig, workers: int
) -> dict:
    """Filter shard files in parallel, reporting first rejection and PII counts."""
    if not sources or workers < 1:
        raise ValueError("Need at least one WET file and at least one worker")
    if any(
        value is not None and not 0 <= value <= 1 for value in vars(config).values()
    ):
        raise ValueError("Thresholds must be in [0, 1]")
    output_directory.mkdir(parents=True, exist_ok=True)
    outputs = [output_directory / f"{index:05d}.jsonl" for index in range(len(sources))]
    for output in outputs:
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
    workers = min(workers, len(sources))
    total: Counter[str] = Counter()
    started = perf_counter()
    if workers == 1:
        for source, output in zip(sources, outputs, strict=True):
            total.update(_filter_shard(source, output, config))
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            for counts in executor.map(_filter_shard, sources, outputs, repeat(config)):
                total.update(counts)

    rejected = total["read"] - total["kept"]
    remaining = total["read"]
    filter_breakdown = {}
    for name in REJECTIONS:
        remaining -= total[name]
        filter_breakdown[name] = {
            "rejected": total[name],
            "remaining": remaining,
            "share_of_rejections": total[name] / rejected if rejected else 0,
        }
    return {
        "read": total["read"],
        "kept": total["kept"],
        "filters": filter_breakdown,
        "masked": {
            name: total[f"masked_{name}"] for name in ("emails", "ipv4", "phones")
        },
        "workers": workers,
        "seconds": perf_counter() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_directory", type=Path)
    parser.add_argument("sources", type=Path, nargs="+")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--language-threshold", type=float, default=0.7)
    parser.add_argument("--english-prefiltered", action="store_true")
    parser.add_argument("--harmful-threshold", type=float)
    parser.add_argument("--quality-threshold", type=float)
    args = parser.parse_args()
    config = FilterConfig(
        None if args.english_prefiltered else args.language_threshold,
        args.harmful_threshold,
        args.quality_threshold,
    )
    print(
        json.dumps(
            filter_wet_files(args.sources, args.output_directory, config, args.workers),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
