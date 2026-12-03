"""Train a FastText quality classifier on reference pages and Common Crawl documents."""

import argparse
import json
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path
from tempfile import TemporaryDirectory

import fasttext

from .classifiers import classifier_asset, predict
from .extraction import extract_text_from_html_bytes, iter_archive_text


QUALITY_MODEL_NAME = "quality_fasttext.bin"


def _documents(paths: Iterable[Path]) -> Iterator[str]:
    for path in paths:
        if path.name.endswith((".warc", ".warc.gz", ".wet", ".wet.gz")):
            for _, text in iter_archive_text(path):
                yield text
        elif path.suffix in (".html", ".htm"):
            yield extract_text_from_html_bytes(path.read_bytes())
        elif path.suffix == ".jsonl":
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    yield json.loads(line)["text"]
        else:
            yield path.read_text(encoding="utf-8")


def train_quality_classifier(
    references: Iterable[Path],
    crawl: Iterable[Path],
    model_path: Path,
    *,
    chunk_words: int = 192,
) -> dict[str, int]:
    """Train on independent labeled inputs and save a model loadable by FastText."""
    if chunk_words < 16:
        raise ValueError("Use at least 16 words per training chunk")
    if model_path.exists() or model_path.is_symlink():
        raise FileExistsError(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    counts: Counter[str] = Counter()
    with TemporaryDirectory(dir=model_path.parent) as staging:
        staging_dir = Path(staging)
        samples = staging_dir / "training.txt"
        with samples.open("w", encoding="utf-8") as stream:
            for label, paths in (("wiki", references), ("cc", crawl)):
                for text in _documents(paths):
                    words = [
                        word
                        for word in text.split()
                        if not word.startswith("__label__")
                    ]
                    for start in range(0, len(words), chunk_words):
                        chunk = words[start : start + chunk_words]
                        if len(chunk) >= 16:
                            stream.write(f"__label__{label} {' '.join(chunk)}\n")
                            counts[label] += 1
        if not counts["wiki"] or not counts["cc"]:
            raise ValueError("Need at least one usable text chunk for each class")
        model = fasttext.train_supervised(
            input=str(samples),
            lr=0.4,
            epoch=35,
            dim=24,
            wordNgrams=2,
            bucket=32768,
            thread=1,
            verbose=0,
        )
        temporary_model = staging_dir / model_path.name
        model.save_model(str(temporary_model))
        temporary_model.replace(model_path)
    return dict(counts)


def classify_quality(text: str, model_path: Path | None = None) -> tuple[str, float]:
    """Return the model's top wiki/cc label and its confidence."""
    label, confidence = predict(
        text, model_path or classifier_asset(QUALITY_MODEL_NAME)
    )
    return label or "cc", confidence


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--wiki",
        type=Path,
        nargs="+",
        required=True,
        help="positive reference documents",
    )
    parser.add_argument(
        "--cc",
        type=Path,
        nargs="+",
        required=True,
        help="negative Common Crawl documents",
    )
    parser.add_argument("--chunk-words", type=int, default=192)
    args = parser.parse_args()
    counts = train_quality_classifier(
        args.wiki, args.cc, args.output, chunk_words=args.chunk_words
    )
    print(json.dumps({"model": str(args.output), "training_chunks": counts}, indent=2))


if __name__ == "__main__":
    main()
