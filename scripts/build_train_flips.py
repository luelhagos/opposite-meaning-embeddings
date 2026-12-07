"""Build the training files from the drafted training flips.

Usage:
    python scripts/build_train_flips.py
    python scripts/build_train_flips.py --sample 50

Reads the model's answers in drafts/train_answers/ and writes
data/train/flips_<lang>.jsonl, one flip per line: id, lang, edit_type,
original, english, flipped.

A flip is kept only if it passes these automatic checks:

  1. the id is a FLORES dev sentence, and its text does not occur in devtest;
  2. the edit type is valid and was requested for that sentence only once;
  3. the flipped sentence differs from the original in exactly one place, that
     is one unbroken span of at most three words on either side;
  4. no hidden characters and no extra spaces were added.

data/train/summary.json records how many flips were kept and dropped, and why.

With --sample N the script also writes drafts/review/train_sample_<lang>.html,
a page with N random kept flips per language for review by a native speaker.
"""

import argparse
import difflib
import json
import random
import sys
from collections import Counter
from pathlib import Path

from check_flips import HIDDEN, write_html
from common import EDIT_TYPES, ENGLISH, LANGS, ROOT, load_flores, repo_path, write_json

MAX_WORDS = 3


def changed_spans(original, flipped):
    """The (removed words, added words) of every place where two sentences differ."""
    a, b = original.split(), flipped.split()
    matcher = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    return [(a[i1:i2], b[j1:j2]) for tag, i1, i2, j1, j2 in matcher.get_opcodes() if tag != "equal"]


def check(item, dev, test_texts, lang, seen):
    """Return the reason a drafted flip is dropped, or None if it is kept."""
    row = dev.get(str(item.get("id", "")))
    edit_type = str(item.get("edit_type", "")).strip().lower()
    flipped_raw = str(item.get("flipped", ""))
    flipped = flipped_raw.strip()
    if row is None:
        return "id is not a dev sentence"
    if any(row[code] in test_texts for code in [ENGLISH] + LANGS):
        return "sentence occurs in devtest"
    if edit_type not in EDIT_TYPES:
        return "edit type not valid"
    if (row["id"], edit_type) in seen:
        return "duplicate"
    if not flipped:
        return "declined by the model"
    original = row[lang]
    if flipped == original.strip():
        return "identical to the original"
    if any(c in HIDDEN and c not in original for c in flipped_raw) or (
        "  " in flipped_raw and "  " not in original
    ):
        return "hidden character or extra space"
    spans = changed_spans(original, flipped)
    if len(spans) != 1:
        return "more than one place changed"
    if max(len(spans[0][0]), len(spans[0][1])) > MAX_WORDS:
        return f"more than {MAX_WORDS} words changed"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--answers-dir", type=Path, default=ROOT / "drafts" / "train_answers")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "train")
    parser.add_argument("--sample", type=int, default=0, help="flips per language on the review page")
    parser.add_argument("--sample-dir", type=Path, default=ROOT / "drafts" / "review")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if not args.answers_dir.exists():
        sys.exit(f"{args.answers_dir} not found. Run scripts/request_flip_drafts.py first.")
    dev = {row["id"]: row for row in load_flores("dev")}
    test_texts = {row[code] for row in load_flores("devtest") for code in [ENGLISH] + LANGS}

    summary = {"answers_dir": repo_path(args.answers_dir), "max_words_changed": MAX_WORDS, "languages": {}}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for lang in LANGS:
        files = sorted(p for p in args.answers_dir.glob(f"{lang}_batch*.json"))
        if not files:
            print(f"{lang}: no answer files")
            continue
        kept, dropped, seen = [], Counter(), set()
        for path in files:
            for item in json.loads(path.read_text(encoding="utf-8")):
                reason = check(item, dev, test_texts, lang, seen)
                if reason:
                    dropped[reason] += 1
                    continue
                row = dev[item["id"]]
                edit_type = item["edit_type"].strip().lower()
                seen.add((row["id"], edit_type))
                kept.append(
                    {
                        "id": row["id"],
                        "lang": lang,
                        "edit_type": edit_type,
                        "original": row[lang],
                        "english": row[ENGLISH],
                        "flipped": item["flipped"].strip(),
                    }
                )

        out_path = args.out_dir / f"flips_{lang}.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for flip in kept:
                f.write(json.dumps(flip, ensure_ascii=False) + "\n")
        by_type = dict(Counter(flip["edit_type"] for flip in kept))
        several_words = Counter(
            flip["edit_type"]
            for flip in kept
            if max(len(words) for words in changed_spans(flip["original"], flip["flipped"])[0]) > 1
        )
        summary["languages"][lang] = {
            "answer_files": len(files),
            "sentences": len({flip["id"] for flip in kept}),
            "kept": len(kept),
            "kept_by_edit_type": by_type,
            "kept_with_more_than_one_word_changed": sum(several_words.values()),
            "kept_with_more_than_one_word_changed_by_edit_type": dict(several_words),
            "dropped": dict(dropped),
        }
        print(f"{lang}: {len(kept)} flips kept from {len(files)} answer files {by_type}")
        print(f"    dropped: {dict(dropped) or 'none'}")
        print(f"    wrote {out_path}")

        if args.sample:
            chosen = random.Random(args.seed).sample(kept, min(args.sample, len(kept)))
            cards = [dict(flip, line=number, notes="") for number, flip in enumerate(chosen, start=1)]
            page = args.sample_dir / f"train_sample_{lang}.html"
            write_html(lang, cards, [], page)
            print(f"    review page with {len(cards)} flips: {page}")

    write_json(args.out_dir / "summary.json", summary)


if __name__ == "__main__":
    main()
