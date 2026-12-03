"""Remove every line whose content occurs more than once across the corpus."""

from collections import Counter
from collections.abc import Iterable
from hashlib import blake2b
from pathlib import Path
from tempfile import TemporaryDirectory

from xopen import xopen


def output_pairs(
    input_files: Iterable[Path], output_directory: Path
) -> list[tuple[Path, Path]]:
    paths = [Path(path) for path in input_files]
    if len({path.name for path in paths}) != len(paths):
        raise ValueError("Input files must have distinct basenames")
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    pairs = [(path, output_directory / path.name) for path in paths]
    for _, output in pairs:
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
    return pairs


def _line_fingerprint(line: bytes) -> bytes:
    content = line.removesuffix(b"\n").removesuffix(b"\r")
    return blake2b(content, digest_size=16).digest()


def exact_line_deduplication(
    input_files: Iterable[Path], output_directory: Path
) -> None:
    pairs = output_pairs(input_files, output_directory)
    counts: Counter[bytes] = Counter()
    for source, _ in pairs:
        with xopen(source, "rb") as lines:
            counts.update(_line_fingerprint(line) for line in lines)

    with TemporaryDirectory(dir=output_directory) as staging:
        temporary = Path(staging)
        for source, output in pairs:
            with (
                xopen(source, "rb") as lines,
                xopen(temporary / output.name, "wb") as destination,
            ):
                for line in lines:
                    if counts[_line_fingerprint(line)] == 1:
                        destination.write(line)
        for _, output in pairs:
            (temporary / output.name).replace(output)
