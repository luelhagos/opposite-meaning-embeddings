"""Build the prompts used to draft new test flips with a language model.

Usage:
    python scripts/make_flip_prompts.py

For every candidate row of data/test/flips_<lang>.csv that has no flip yet, the
script assigns an edit type and writes the rows into prompt files of about 43
sentences each: prompts/test_flips/<lang>_batch<N>.txt. Paste one file into the
model, save its JSON answer, and load the answers with
scripts/import_flip_drafts.py.

The edit type of a row depends only on its English sentence, so the same
sentence gets the same edit type in every language. Sentences that contain a
number are assigned `number`; the rest are split evenly between `negation`
and `antonym`.

The examples in each prompt are flips written by native speakers, taken from
the rows that are already filled in.
"""

import argparse
import csv
import json
import random
import re
import sys
from pathlib import Path

from common import ENGLISH, LANGS, ROOT, TEST_DIR, load_flores, read_flips

LANGUAGE_NAMES = {"tir_Ethi": "Tigrinya", "arb_Arab": "Modern Standard Arabic"}
NUMBER_WORDS = (
    r"\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|"
    r"fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|"
    r"eighty|ninety|hundred|thousand|million|billion|half|double|twice|first|second|third)\b"
)

INSTRUCTIONS = """You are helping to build a test set of minimal sentence pairs in {language}.

For each sentence in the input, write a second version that differs from the original by
ONE small edit and has a clearly different meaning.

Each input sentence states the kind of edit to make:
- negation: add a negation, or remove the negation if the sentence is already negative.
- antonym: replace one word with a word of opposite meaning.
- number: change one number, quantity or unit to a different one.

Rules
1. Copy the original sentence exactly and change one word or one number. Do not reword,
   reorder, correct or improve anything else, even if the original contains a mistake.
   Keep the punctuation and spacing of the original.
2. The result must be grammatical, natural {language}. A grammatical adjustment on the
   changed word itself (an attached particle, agreement) is allowed. Nothing else may change.
3. The meaning must really change. A paraphrase is not acceptable.
4. Vary the edits from sentence to sentence. Do not use the same negation form every time,
   and do not always change the word in the same position. Change the word that carries
   the main point of the sentence.
5. Do not change names of people, places or organisations.
6. If the requested kind of edit cannot be made naturally, return an empty string for
   "flipped" and give the reason in "note". Do not force an unnatural sentence.
7. The English translation is only there to help you understand the sentence. Edit the
   {language} sentence; do not translate the English.

Output
Return only a JSON array with one object per input sentence, in the same order. Each object
has exactly these keys:
  "id"            copied from the input
  "edit_type"     copied from the input
  "changed_from"  the word or number you replaced or removed (empty if you only added a word)
  "changed_to"    the word or number you wrote in its place (empty if you only removed a word)
  "flipped"       the full edited sentence
  "note"          empty, or a short remark in English

Examples written by native speakers
{examples}

Input
{sentences}
"""


def assign_edit_types(rows, seed):
    """Map row id -> edit type, using only the English sentence."""
    with_number, without = [], []
    for row in rows:
        english = row["english"]
        has_number = re.search(r"\d", english) or re.search(NUMBER_WORDS, english, re.I)
        (with_number if has_number else without).append(row["id"])
    shuffled = sorted(without)
    random.Random(seed).shuffle(shuffled)
    half = (len(shuffled) + 1) // 2
    types = {row_id: "number" for row_id in with_number}
    types.update({row_id: "negation" for row_id in shuffled[:half]})
    types.update({row_id: "antonym" for row_id in shuffled[half:]})
    return types


def pick_examples(flips, per_type=2):
    """Two human-written flips of each edit type."""
    chosen = []
    for edit_type in ("negation", "antonym", "number"):
        chosen += [f for f in flips if f["edit_type"] == edit_type][:per_type]
    return json.dumps(
        [
            {"original": f["original"], "edit_type": f["edit_type"], "flipped": f["flipped"]}
            for f in chosen
        ],
        ensure_ascii=False,
        indent=1,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--batch-size", type=int, default=43)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "prompts" / "test_flips")
    args = parser.parse_args()

    flores = {row["id"]: row for row in load_flores("devtest")}
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # The candidate ids and their order are identical in every language file.
    with open(TEST_DIR / f"flips_{LANGS[0]}.csv", encoding="utf-8-sig", newline="") as f:
        candidates = [{"id": r["id"], "english": flores[r["id"]][ENGLISH]} for r in csv.DictReader(f)]
    edit_types = assign_edit_types(candidates, args.seed)

    for lang in LANGS:
        flips, problems = read_flips(TEST_DIR / f"flips_{lang}.csv", lang, flores)
        if problems:
            sys.exit(f"Fix data/test/flips_{lang}.csv first:\n  " + "\n  ".join(problems))
        done = {f["id"] for f in flips}
        todo = [c for c in candidates if c["id"] not in done]
        examples = pick_examples(flips)

        for old in args.out_dir.glob(f"{lang}_batch*.txt"):
            old.unlink()
        batches = [todo[i : i + args.batch_size] for i in range(0, len(todo), args.batch_size)]
        for number, batch in enumerate(batches, start=1):
            sentences = json.dumps(
                [
                    {
                        "id": c["id"],
                        "edit_type": edit_types[c["id"]],
                        "original": flores[c["id"]][lang],
                        "english": c["english"],
                    }
                    for c in batch
                ],
                ensure_ascii=False,
                indent=1,
            )
            prompt = INSTRUCTIONS.format(
                language=LANGUAGE_NAMES[lang], examples=examples, sentences=sentences
            )
            (args.out_dir / f"{lang}_batch{number}.txt").write_text(prompt, encoding="utf-8")

        counts = {}
        for c in todo:
            counts[edit_types[c["id"]]] = counts.get(edit_types[c["id"]], 0) + 1
        print(f"{lang}: {len(todo)} sentences in {len(batches)} prompt files | requested {counts}")
    print(f"Prompts are in {args.out_dir}")


if __name__ == "__main__":
    main()
