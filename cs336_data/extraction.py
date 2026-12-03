"""Extract visible text from raw HTML and stream Common Crawl records."""

import argparse
import json
from collections.abc import Iterator
from itertools import islice
from pathlib import Path

from resiliparse.extract.html2text import extract_plain_text
from resiliparse.parse.encoding import bytes_to_str, detect_encoding
from warcio.archiveiterator import ArchiveIterator


def extract_text_from_html_bytes(html_bytes: bytes) -> str:
    """Decode UTF-8 when possible or ask Resiliparse to identify the encoding."""
    try:
        html = html_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        html = bytes_to_str(html_bytes, detect_encoding(html_bytes))
    return extract_plain_text(html)


def iter_archive_text(
    path: str | Path, *, record_type: str | None = None
) -> Iterator[tuple[str, str]]:
    """Yield target URL and text from HTML WARC responses or WET conversions."""
    with Path(path).open("rb") as stream:
        for record in ArchiveIterator(stream):
            if record_type is not None and record.rec_type != record_type:
                continue
            if record.rec_type == "conversion":
                text = record.content_stream().read().decode("utf-8", errors="replace")
            elif record.rec_type == "response" and record.http_headers is not None:
                mime = (
                    record.http_headers.get_header("Content-Type", "")
                    .partition(";")[0]
                    .lower()
                    .strip()
                )
                if mime not in ("text/html", "application/xhtml+xml"):
                    continue
                text = extract_text_from_html_bytes(record.content_stream().read())
            else:
                continue
            yield record.rec_headers.get_header("WARC-Target-URI", ""), text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    for url, text in islice(iter_archive_text(args.archive), args.limit):
        print(json.dumps({"url": url, "text": text}, ensure_ascii=False))


if __name__ == "__main__":
    main()
