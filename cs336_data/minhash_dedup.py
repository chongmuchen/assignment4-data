"""Find near-duplicate documents with MinHash, LSH and exact Jaccard."""

import random
import shutil
import unicodedata
from collections import defaultdict
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import mmh3
import numpy as np
from xopen import xopen

from .exact_dedup import output_pairs


HASH_PRIME = 2**31 - 1
SHINGLE_BATCH_SIZE = 512


def _shingles(path: Path, ngrams: int) -> set[str]:
    with xopen(path, "rt", encoding="utf-8") as stream:
        normalized = unicodedata.normalize("NFD", stream.read().casefold())
    words = "".join(
        character
        for character in normalized
        if unicodedata.category(character)[0] not in "MP"
    ).split()
    if len(words) < ngrams:
        return {" ".join(words)}
    return {
        " ".join(words[index : index + ngrams])
        for index in range(len(words) - ngrams + 1)
    }


def _signature(
    shingles: set[str], multipliers: np.ndarray, offsets: np.ndarray
) -> np.ndarray:
    fingerprints = np.fromiter(
        (mmh3.hash(word, signed=False) % HASH_PRIME for word in shingles),
        dtype=np.uint64,
    )
    minimum = np.full(multipliers.shape, HASH_PRIME, dtype=np.uint64)
    for start in range(0, len(fingerprints), SHINGLE_BATCH_SIZE):
        block = fingerprints[start : start + SHINGLE_BATCH_SIZE, None]
        minimum = np.minimum(
            minimum, ((block * multipliers + offsets) % HASH_PRIME).min(axis=0)
        )
    return minimum


def minhash_deduplication(
    input_files: Iterable[Path],
    num_hashes: int,
    num_bands: int,
    ngrams: int,
    jaccard_threshold: float,
    output_directory: Path,
    *,
    seed: int = 336,
) -> None:
    """Copy one randomly selected representative per connected component."""
    if num_bands < 1 or num_hashes < num_bands or num_hashes % num_bands:
        raise ValueError(
            "Hash count must be a positive multiple of the positive band count"
        )
    if ngrams < 1 or not 0 <= jaccard_threshold <= 1:
        raise ValueError("Use positive ngrams and a Jaccard threshold in [0, 1]")
    pairs = output_pairs(input_files, output_directory)
    random_numbers = np.random.default_rng(seed)
    multipliers = random_numbers.integers(
        1, HASH_PRIME, size=num_hashes, dtype=np.uint64
    )
    offsets = random_numbers.integers(0, HASH_PRIME, size=num_hashes, dtype=np.uint64)
    buckets: dict[tuple[int, bytes], list[int]] = defaultdict(list)
    parents = list(range(len(pairs)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    @lru_cache(maxsize=64)
    def read_shingles(index: int) -> set[str]:
        return _shingles(pairs[index][0], ngrams)

    for index in range(len(pairs)):
        shingles = read_shingles(index)
        signature = _signature(shingles, multipliers, offsets)
        candidates: set[int] = set()
        for band, part in enumerate(signature.reshape(num_bands, -1)):
            bucket = buckets[(band, part.tobytes())]
            candidates.update(bucket)
            bucket.append(index)
        for candidate in sorted(candidates):
            left, right = find(index), find(candidate)
            if left == right:
                continue
            other = read_shingles(candidate)
            shared = len(shingles & other)
            union = len(shingles) + len(other) - shared
            if shared / union >= jaccard_threshold:
                parents[left] = right

    groups: dict[int, list[int]] = defaultdict(list)
    for index in range(len(pairs)):
        groups[find(index)].append(index)
    selector = random.Random(seed)
    with TemporaryDirectory(dir=output_directory) as staging:
        outputs = []
        for group in groups.values():
            source, output = pairs[selector.choice(group)]
            temporary = Path(staging) / output.name
            shutil.copyfile(source, temporary)
            outputs.append((temporary, output))
        for temporary, output in outputs:
            temporary.replace(output)
