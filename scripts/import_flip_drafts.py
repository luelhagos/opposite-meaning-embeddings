"""Load drafted flips into a draft copy of the test files, ready for review.

Usage:
    python scripts/import_flip_drafts.py
    python scripts/import_flip_drafts.py --lang arb_Arab

Reads the model's answers from drafts/answers/. Each answer file holds the JSON
array returned for one prompt, and its name starts with the language code, for
example tir_Ethi_batch1.json. Text around the JSON array is ignored.

Writes drafts/flips_<lang>.csv: a copy of data/test/flips_<lang>.csv in which
the empty rows are filled with the drafts. Rows that already have a flip are
never changed, and neither are rows that were left empty on purpose (no flip,
but a note). Drafts are marked "draft" in the notes column. The draft file of
each selected language is written from scratch, so corrections made in an
earlier draft file are lost; use --lang to leave the other language alone.

Review the drafts before using them:
    python scripts/check_flips.py --flips-dir drafts --html-dir drafts/review

Correct or clear rows in drafts/flips_<lang>.csv, then move them into the test
set with scripts/promote_flip_drafts.py.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

from common import EDIT_TYPES, LANGS, ROOT, TEST_DIR

COLUMNS = ["id", "lang", "original", "english", "flipped", "edit_type", "notes"]


def read_answer(path):
    """Return the JSON array found in an answer file."""
    text = path.read_text(encoding="utf-8-sig")
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end <= start:
        sys.exit(f"{path}: no JSON array found")
    try:
        items = json.loads(text[start : end + 1])
    except json.JSONDecodeError as error:
        sys.exit(f"{path}: the JSON is not valid ({error}). The answer may have been cut off.")
    return items


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lang", nargs="+", default=LANGS, choices=LANGS)
    parser.add_argument("--answers-dir", type=Path, default=ROOT / "drafts" / "answers")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "drafts")
    args = parser.parse_args()

    if not args.answers_dir.exists():
        sys.exit(f"{args.answers_dir} not found. Save the model's answers there first.")

    done = []
    for lang in args.lang:
        files = sorted(p for p in args.answers_dir.iterdir() if p.name.startswith(lang) and p.is_file())
        if not files:
            print(f"{lang}: no answer files")
            continue
        with open(TEST_DIR / f"flips_{lang}.csv", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        by_id = {r["id"]: r for r in rows}

        imported, skipped = 0, []
        for path in files:
            for item in read_answer(path):
                row_id = str(item.get("id", "")).strip()
                flipped = str(item.get("flipped", "")).strip()
                edit_type = str(item.get("edit_type", "")).strip().lower()
                note = str(item.get("note", "")).strip()
                row = by_id.get(row_id)
                if row is None:
                    skipped.append(f"{path.name}: unknown id '{row_id}'")
                elif (row["flipped"] or "").strip():
                    skipped.append(f"{row_id}: already has a flip, left unchanged")
                elif (row["notes"] or "").strip():
                    skipped.append(f"{row_id}: left empty on purpose (it has a note), left unchanged")
                elif not flipped:
                    skipped.append(f"{row_id}: no flip returned ({note or 'no reason given'})")
                elif flipped == row["original"].strip():
                    skipped.append(f"{row_id}: the draft is identical to the original")
                elif edit_type not in EDIT_TYPES:
                    skipped.append(f"{row_id}: edit_type '{edit_type}' is not valid")
                else:
                    row["flipped"], row["edit_type"] = flipped, edit_type
                    row["notes"] = "draft" + (f": {note}" if note else "")
                    imported += 1

        args.out_dir.mkdir(parents=True, exist_ok=True)
        out_path = args.out_dir / f"flips_{lang}.csv"
        with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows({c: r.get(c, "") for c in COLUMNS} for r in rows)
        print(f"{lang}: {imported} drafts imported from {len(files)} files -> {out_path}")
        done.append(lang)
        for line in skipped:
            print("    skipped", line)

    if done:
        print(
            "Next: python scripts/check_flips.py --flips-dir drafts --html-dir drafts/review "
            f"--lang {' '.join(done)}"
        )


if __name__ == "__main__":
    main()
