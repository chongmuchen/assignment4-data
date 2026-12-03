"""Apply the assignment's four Gopher document-quality rules."""

import re


_WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*")


def passes_gopher_quality(text: str) -> bool:
    words = _WORD.findall(text)
    count = len(words)
    if not 50 <= count <= 100_000:
        return False
    if not 3 * count <= sum(map(len, words)) <= 10 * count:
        return False
    if (
        5 * sum(any(character.isalpha() for character in word) for word in words)
        < 4 * count
    ):
        return False

    lines = [line.rstrip() for line in text.splitlines() if line.strip()]
    ellipsis_lines = sum(line.endswith(("...", "…")) for line in lines)
    return 10 * ellipsis_lines <= 3 * len(lines)
