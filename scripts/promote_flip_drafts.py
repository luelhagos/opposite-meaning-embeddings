"""Move reviewed drafts into the test set.

Usage:
    python scripts/promote_flip_drafts.py --lang tir_Ethi
    python scripts/promote_flip_drafts.py --lang arb_Arab --drafts-dir path/to/reviewed_drafts

Run this only after a native speaker has read every draft in
drafts/flips_<lang>.csv. The script:

  1. checks the draft file and stops if it finds a problem;
  2. stops if a flip that is already in the test set was changed;
  3. copies the file to data/test/flips_<lang>.csv, with the note "draft"
     replaced by "model draft, reviewed";
  4. moves the answer files that were used to <drafts dir>/answers/done/, so
     they are not imported again, and removes the draft file and its review
     page.
"""

import argparse
import csv
import sys
from pathlib import Path

from common import LANGS, ROOT, TEST_DIR, load_flores, read_flips

COLUMNS = ["id", "lang", "original", "english", "flipped", "edit_type", "notes"]


def read_rows(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lang", nargs="+", required=True, choices=LANGS)
    parser.add_argument("--drafts-dir", type=Path, default=ROOT / "drafts")
    args = parser.parse_args()

    flores = {row["id"]: row for row in load_flores("devtest")}
    for lang in args.lang:
        draft_path = args.drafts_dir / f"flips_{lang}.csv"
        test_path = TEST_DIR / f"flips_{lang}.csv"
        if not draft_path.exists():
            sys.exit(f"{draft_path} not found. Run: python scripts/import_flip_drafts.py")

        _, problems = read_flips(draft_path, lang, flores)
        if problems:
            sys.exit(f"Problems in {draft_path}:\n  " + "\n  ".join(problems))

        drafts, current = read_rows(draft_path), {r["id"]: r for r in read_rows(test_path)}
        changed = [
            d["id"]
            for d in drafts
            if (current[d["id"]]["flipped"] or "").strip()
            and (d["flipped"], d["edit_type"]) != (current[d["id"]]["flipped"], current[d["id"]]["edit_type"])
        ]
        if changed:
            sys.exit(f"{draft_path}: flips already in the test set were changed: {changed}")

        added = 0
        for d in drafts:
            if (d["notes"] or "").startswith("draft"):
                if (d["flipped"] or "").strip():
                    d["notes"] = "model draft, reviewed" + d["notes"][len("draft"):]
                    added += 1
                else:
                    d["notes"], d["edit_type"] = "", ""  # a draft that was dropped in review
        with open(test_path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows({c: d.get(c, "") for c in COLUMNS} for d in drafts)

        answers_dir = args.drafts_dir / "answers"
        used = []
        if answers_dir.exists():
            done_dir = answers_dir / "done"
            done_dir.mkdir(exist_ok=True)
            used = [p for p in answers_dir.iterdir() if p.is_file() and p.name.startswith(lang)]
            for path in used:
                path.rename(done_dir / path.name)
        draft_path.unlink()
        for page in (
            args.drafts_dir / f"review_{lang}.html",
            args.drafts_dir / "review" / f"review_{lang}.html",
        ):
            if page.exists():
                page.unlink()

        total = sum(bool((d["flipped"] or "").strip()) for d in drafts)
        print(f"{lang}: {added} reviewed drafts added, {total} flips in {test_path}")
        if used:
            print(f"    moved {len(used)} answer files to {answers_dir / 'done'}")


if __name__ == "__main__":
    main()
