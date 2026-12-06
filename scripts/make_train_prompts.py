"""Build the prompts used to draft training flips with a language model.

Usage:
    python scripts/make_train_prompts.py

Takes the FLORES-200 dev split and writes prompt files of 17 sentences each to
prompts/train_flips/<lang>_batch<NNN>.txt. Send them with

    python scripts/request_flip_drafts.py --prompts-dir prompts/train_flips --out-dir drafts/train_answers

and build the training files with scripts/build_train_flips.py.

For every sentence the prompt asks for one flip of each edit type: negation and
antonym for all sentences, number only where the English sentence contains a
number. The batches hold the same sentences in every language.

No test sentence is used: a dev sentence whose text also occurs in the devtest
split, in any of the three languages, is left out.
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

from common import ENGLISH, LANGS, ROOT, load_flores
from make_flip_prompts import LANGUAGE_NAMES, NUMBER_WORDS

INSTRUCTIONS = """You are helping to build training data of minimal sentence pairs in {language}.

Each sentence below lists one or more edit types. For EACH listed edit type, write one
edited version of the sentence that differs from the original by ONE small edit and has a
clearly different meaning. Make every edit on the original sentence, independently of the
other edits of that sentence.

Edit types
- negation: add a negation, or remove the negation if the sentence is already negative.
- antonym: replace one word with a word of opposite meaning. Do not use a negated form of
  the same word; that is a negation edit.
- number: change one number, quantity or unit to a different one.

Rules
1. Copy the original sentence exactly and change one word or one number. Do not reword,
   reorder, correct or improve anything else, even if the original contains a mistake.
   Keep the punctuation and spacing of the original.
2. The result must be grammatical, natural {language}. A grammatical adjustment on the
   changed word itself (an attached particle, agreement) is allowed. Nothing else may change.
3. The meaning must really change. A paraphrase is not acceptable.
4. Vary the edits from sentence to sentence. Do not use the same negation form every time,
   and do not always change the word in the same position. Change a word that carries
   the main point of the sentence.
5. Do not change names of people, places or organisations.
6. If a requested edit cannot be made naturally, return an empty string for "flipped" and
   give the reason in "note". Do not force an unnatural sentence.
7. The English translation is only there to help you understand the sentence. Edit the
   {language} sentence; do not translate the English.

Output
Return only a JSON array. It holds one object for every requested edit: the sentences in
the order given, and for each sentence one object per edit type listed for it. Each object
has exactly these keys:
  "id"            copied from the sentence
  "edit_type"     the edit type of this object
  "changed_from"  the word or number you replaced or removed (empty if you only added a word)
  "changed_to"    the word or number you wrote in its place (empty if you only removed a word)
  "flipped"       the full edited sentence
  "note"          empty, or a short remark in English

Input
{sentences}
"""


def edit_types_for(english):
    """The edit types requested for a sentence, decided from its English text."""
    types = ["negation", "antonym"]
    if re.search(r"\d", english) or re.search(NUMBER_WORDS, english, re.I):
        types.append("number")
    return types


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--batch-size", type=int, default=17, help="sentences per prompt")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "prompts" / "train_flips")
    args = parser.parse_args()

    dev, devtest = load_flores("dev"), load_flores("devtest")
    all_langs = [ENGLISH] + LANGS
    test_texts = {row[lang] for row in devtest for lang in all_langs}
    rows = [row for row in dev if not any(row[lang] in test_texts for lang in all_langs)]
    print(f"{len(dev)} dev sentences, {len(dev) - len(rows)} left out because they occur in devtest")

    batches = [rows[i : i + args.batch_size] for i in range(0, len(rows), args.batch_size)]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for lang in LANGS:
        existing = list(args.out_dir.glob(f"{lang}_batch*.txt"))
        if existing and len(existing) != len(batches):
            sys.exit(
                f"{args.out_dir} holds {len(existing)} prompt files for {lang}, but {len(batches)} "
                "would be written. Remove the old prompt files and their answers first."
            )
        requested = Counter()
        for number, batch in enumerate(batches, start=1):
            items = []
            for row in batch:
                types = edit_types_for(row[ENGLISH])
                requested.update(types)
                items.append(
                    {"id": row["id"], "edit_types": types, "original": row[lang], "english": row[ENGLISH]}
                )
            prompt = INSTRUCTIONS.format(
                language=LANGUAGE_NAMES[lang], sentences=json.dumps(items, ensure_ascii=False, indent=1)
            )
            (args.out_dir / f"{lang}_batch{number:03d}.txt").write_text(prompt, encoding="utf-8")
        print(
            f"{lang}: {len(rows)} sentences in {len(batches)} prompt files | "
            f"{sum(requested.values())} flips requested {dict(requested)}"
        )
    print(f"Prompts are in {args.out_dir}")


if __name__ == "__main__":
    main()
