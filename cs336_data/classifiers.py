"""Load and run FastText classifiers on one document at a time."""

import os
from functools import lru_cache
from pathlib import Path

import fasttext


def classifier_asset(*names: str) -> Path:
    """Locate a classifier by filename under the configured or course asset root."""
    configured = os.environ.get("CS336_ASSETS_DIR")
    if configured:
        roots = [Path(configured)]
    else:
        roots = [
            Path.cwd() / "local-shared-data",
            Path(__file__).resolve().parents[1] / "local-shared-data",
            Path("/shared-data"),
        ]

    for root in roots:
        for name in names:
            candidate = root / "classifiers" / name
            if candidate.is_file():
                return candidate.resolve()
    raise FileNotFoundError(
        f"Missing {' or '.join(names)}; set CS336_ASSETS_DIR to the parent of classifiers/"
    )


@lru_cache(maxsize=5)
def _load_model(path: Path):
    return fasttext.load_model(str(path))


def predict(text: str, model_path: Path) -> tuple[str, float]:
    """Return FastText's top label and confidence for a single line of text."""
    line = " ".join(text.split())
    if not line:
        return "", 0.0
    labels, probabilities = _load_model(model_path.resolve()).predict(line)
    if not labels:
        return "", 0.0
    return labels[0].removeprefix("__label__"), min(1.0, float(probabilities[0]))


def identify_language(text: str, model_path: Path | None = None) -> tuple[str, float]:
    """Return the top ISO language code from the Meta lid.176 classifier."""
    return predict(text, model_path or classifier_asset("lid.176.bin", "lid.176.ftz"))


def is_english(text: str, threshold: float = 0.7) -> bool:
    language, confidence = identify_language(text)
    return language == "en" and confidence >= threshold
