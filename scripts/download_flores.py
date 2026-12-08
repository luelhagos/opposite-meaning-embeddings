"""Download FLORES-200 and save aligned English, Arabic and Tigrinya sentences.

Usage:
    python scripts/download_flores.py

Writes data/flores/dev.jsonl (997 rows, used for training) and
data/flores/devtest.jsonl (1,012 rows, used for testing). Each row is
{"id": "devtest-0000", "eng_Latn": ..., "arb_Arab": ..., "tir_Ethi": ...}.
The number in the id is the zero-based line number in the FLORES file.
"""

import argparse
import hashlib
import json
import sys
import tarfile
import urllib.request
from pathlib import Path

from common import ENGLISH, FLORES_DIR, LANGS, ROOT

URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
SHA256 = "b8b0b76783024b85797e5cc75064eb83fc5288b41e9654dabc7be6ae944011f6"
EXPECTED_ROWS = {"dev": 997, "devtest": 1012}


def download(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(request, timeout=120) as response, open(path, "wb") as f:
        while chunk := response.read(1 << 20):
            f.write(chunk)


def read_lines(tar, split, lang):
    # Paths inside the archive start with "./".
    member = f"./flores200_dataset/{split}/{lang}.{split}"
    with tar.extractfile(member) as f:
        return f.read().decode("utf-8").splitlines()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default=URL)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--out-dir", type=Path, default=FLORES_DIR)
    args = parser.parse_args()

    archive = args.raw_dir / "flores200_dataset.tar.gz"
    if not archive.exists():
        download(args.url, archive)
    sha256 = hashlib.sha256(archive.read_bytes()).hexdigest()
    if args.url == URL and sha256 != SHA256:
        sys.exit(
            f"{archive} does not have the expected SHA-256 checksum.\n"
            f"  expected {SHA256}\n  found    {sha256}\n"
            "Delete the file and run the script again. If the checksum still differs, the archive has changed."
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    langs = [ENGLISH] + LANGS
    with tarfile.open(archive) as tar:
        for split, expected in EXPECTED_ROWS.items():
            columns = {lang: read_lines(tar, split, lang) for lang in langs}
            for lang, lines in columns.items():
                if len(lines) != expected:
                    sys.exit(f"{split}/{lang}: expected {expected} lines, found {len(lines)}")
                if any(not line.strip() for line in lines):
                    sys.exit(f"{split}/{lang}: contains an empty line")
            out_path = args.out_dir / f"{split}.jsonl"
            with open(out_path, "w", encoding="utf-8") as f:
                for i in range(expected):
                    row = {"id": f"{split}-{i:04d}"}
                    row.update({lang: columns[lang][i].strip() for lang in langs})
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"Saved {out_path} ({expected} rows)")

    source = {"url": args.url, "sha256": sha256, "languages": langs, "rows": EXPECTED_ROWS}
    with open(args.out_dir / "SOURCE.json", "w", encoding="utf-8") as f:
        json.dump(source, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
