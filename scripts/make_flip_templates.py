"""Create the spreadsheets in which the flipped test sentences are written by hand.

Usage:
    python scripts/make_flip_templates.py

Writes data/test/flips_tir_Ethi.csv and data/test/flips_arb_Arab.csv. Both
files list the same test sentences in the same order, so the Tigrinya and
Arabic test sets cover the same content. Fill in `flipped` and `edit_type`
from the top down. Rows left empty are ignored by the other scripts.

An existing file is never overwritten, so hand-written flips cannot be lost.
"""

import argparse
import csv
import random
import sys
from pathlib import Path

from common import EDIT_TYPES, ENGLISH, LANGS, TEST_DIR, load_flores

COLUMNS = ["id", "lang", "original", "english", "flipped", "edit_type", "notes"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=int, default=200, help="candidate sentences per language")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=TEST_DIR)
    args = parser.parse_args()

    paths = {lang: args.out_dir / f"flips_{lang}.csv" for lang in LANGS}
    existing = [str(p) for p in paths.values() if p.exists()]
    if existing:
        sys.exit("Refusing to overwrite: " + ", ".join(existing))

    # Test flips come from devtest only. The dev split is reserved for training.
    sentences = load_flores("devtest")
    chosen = random.Random(args.seed).sample(sentences, args.rows)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for lang, path in paths.items():
        # utf-8-sig lets Excel show Ge'ez and Arabic script correctly.
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS)
            writer.writeheader()
            for s in chosen:
                writer.writerow(
                    {"id": s["id"], "lang": lang, "original": s[lang], "english": s[ENGLISH]}
                )
        print(f"Saved {path} ({args.rows} rows)")
    print("edit_type must be one of: " + ", ".join(EDIT_TYPES))


if __name__ == "__main__":
    main()
