"""Tokenize filtered documents with GPT-2 and write a raw uint16 stream."""

import argparse
import json
from collections.abc import Iterator
from itertools import batched
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
from transformers import AutoTokenizer


def _read_documents(paths: list[Path]) -> Iterator[str]:
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                yield (
                    json.loads(line)["text"]
                    if path.suffix == ".jsonl"
                    else line.rstrip("\r\n")
                )


def tokenize_data(
    input_paths: list[Path],
    output: Path,
    *,
    tokenizer_dir: str = "gpt2",
    batch_size: int = 64,
) -> dict:
    """Serialize document token IDs, appending a GPT-2 EOS ID to every document."""
    if not input_paths or batch_size < 1:
        raise ValueError("Need at least one input and a positive batch size")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
    eos = tokenizer.eos_token_id
    if eos is None or not 0 <= eos < 65536 or len(tokenizer) > 65536:
        raise ValueError(
            "Expected a tokenizer with an EOS and a uint16-compatible vocabulary"
        )
    output.parent.mkdir(parents=True, exist_ok=True)

    document_count = 0
    token_count = 0
    started = perf_counter()
    stage = NamedTemporaryFile(dir=output.parent, delete=False)
    stage_path = Path(stage.name)
    try:
        with stage:
            for documents in batched(_read_documents(input_paths), batch_size):
                encodings = tokenizer(
                    list(documents),
                    add_special_tokens=False,
                    truncation=False,
                    return_attention_mask=False,
                    verbose=False,
                )["input_ids"]
                for tokens in encodings:
                    values = np.asarray([*tokens, eos], dtype=np.uint16)
                    values.tofile(stage)
                    token_count += values.size
                    document_count += 1
        stage_path.replace(output)
    finally:
        stage_path.unlink(missing_ok=True)
    return {
        "documents": document_count,
        "tokens": token_count,
        "seconds": perf_counter() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("input_paths", nargs="+", type=Path)
    parser.add_argument(
        "--tokenizer-dir",
        default="gpt2",
        help="Hugging Face model identifier or local tokenizer folder",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    print(json.dumps(tokenize_data(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
