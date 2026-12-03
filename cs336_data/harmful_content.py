"""Classify web text using Dolma's two Jigsaw FastText models."""

from pathlib import Path

from .classifiers import classifier_asset, predict


NSFW_MODEL_NAME = "dolma_fasttext_nsfw_jigsaw_model.bin"
TOXIC_MODEL_NAME = "dolma_fasttext_hatespeech_jigsaw_model.bin"


def _classify(
    text: str, model_path: Path, positive: str, negative: str
) -> tuple[str, float]:
    label, confidence = predict(text, model_path)
    normalized_label = label.casefold().replace("_", "-")
    if (
        not normalized_label
        or normalized_label.startswith(("non", "not"))
        or normalized_label in ("0", "safe")
    ):
        return negative, confidence
    if normalized_label in (
        "1",
        "nsfw",
        "toxic",
        "hate",
        "hatespeech",
        "hate-speech",
        "obscene",
    ):
        return positive, confidence
    raise ValueError(f"Unrecognized FastText label {label!r} in {model_path}")


def classify_nsfw(text: str, model_path: Path | None = None) -> tuple[str, float]:
    return _classify(
        text, model_path or classifier_asset(NSFW_MODEL_NAME), "nsfw", "non-nsfw"
    )


def classify_toxic_speech(
    text: str, model_path: Path | None = None
) -> tuple[str, float]:
    return _classify(
        text, model_path or classifier_asset(TOXIC_MODEL_NAME), "toxic", "non-toxic"
    )
