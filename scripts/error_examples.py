"""List test triplets by the effect of fine-tuning, for the error analysis.

Usage:
    python scripts/error_examples.py

Reads results/baseline_per_question.csv and results/eval_<run>_seed<seed>_per_question.csv
and writes results/error_examples.md with:
    - counts of the errors of the baseline, of the triplets on which a condition trained
      with flipped negatives and its control disagree, and of the errors introduced by
      fine-tuning
    - persistent errors: answered incorrectly by the baseline and by every fine-tuned model
    - corrected errors: answered incorrectly by the baseline and correctly by every model
      trained with flipped negatives
    - triplets answered correctly by every seed of a condition trained with flipped
      negatives and incorrectly by every seed of its control
Each listed entry gives the sentence id, the language of the candidates, the query
languages concerned, the edit type, the words that differ between the original and the
flipped sentence, and the English sentence.
"""

import argparse
import csv
import difflib
import sys
from pathlib import Path

from common import EDIT_TYPES, ENGLISH, MODELS, RESULTS_DIR, load_flores
from summarize_runs import (
    BASELINE,
    CONTROL_OF,
    DIRECTIONS,
    LABELS,
    LANG_NAMES,
    RUN_ORDER,
    TRAINING_DATA,
    find_runs,
    read_questions,
    table,
)


def read_texts(path, model):
    """Map (query language, candidate language, sentence id) to (original, flipped)."""
    with open(path, encoding="utf-8", newline="") as f:
        return {
            (row["query_lang"], row["candidate_lang"], row["id"]): (row["positive"], row["negative"])
            for row in csv.DictReader(f)
            if row["model"] == model
        }


PUNCTUATION = ".,;:!?\"'()«»،؛؟።፣፤፥"


def changed_words(original, flipped):
    """The words that differ: (words of the original, words of the flipped sentence)."""
    a, b = original.split(), flipped.split()
    before, after = [], []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag != "equal":
            before.append(" ".join(a[i1:i2]).strip(PUNCTUATION) or "(none)")
            after.append(" ".join(b[j1:j2]).strip(PUNCTUATION) or "(none)")
    return "; ".join(before), "; ".join(after)


def by_sentence(keys):
    """Group triplets that share a sentence and a candidate language."""
    rows = {}
    for query_lang, candidate_lang, sentence in keys:
        rows.setdefault((candidate_lang, sentence), []).append(query_lang)
    return rows


def section(level, title, description, keys, edit_types, texts, english):
    """One group of triplets as a markdown table, one row per sentence and candidate language."""
    rows = by_sentence(keys)
    lines = [f"{'#' * level} {title}", "", f"{description} {len(keys)} triplets from {len(rows)} sentences.", ""]
    if not rows:
        return lines
    order = {lang: i for i, lang in enumerate(["tir_Ethi", "arb_Arab"])}
    body = []
    for (candidate_lang, sentence), queries in sorted(rows.items(), key=lambda r: (order[r[0][0]], r[0][1])):
        key = (queries[0], candidate_lang, sentence)
        before, after = changed_words(*texts[key])
        body.append(
            [
                sentence,
                LANG_NAMES[candidate_lang],
                ", ".join(LANG_NAMES[q] for q in sorted(queries)),
                edit_types[key],
                before.replace("|", "\\|"),
                after.replace("|", "\\|"),
                english[sentence].replace("|", "\\|"),
            ]
        )
    header = [
        "Sentence",
        "Candidate language",
        "Query language",
        "Edit type",
        "Words in the original",
        "Words in the flipped sentence",
        "English sentence",
    ]
    return lines + [table(header, body, numbers=False), ""]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--base", default="e5", choices=list(MODELS), help="model that was fine-tuned")
    args = parser.parse_args()

    base_name = MODELS[args.base]["name"]
    baseline_file = args.results_dir / "baseline_per_question.csv"
    if not baseline_file.exists():
        sys.exit(f"{baseline_file} not found. Run: python scripts/baseline_triplets.py")
    baseline = read_questions(baseline_file, base_name)
    texts = read_texts(baseline_file, base_name)
    found = find_runs(args.results_dir)
    if not found:
        sys.exit(f"No eval_<run>_seed<seed>_per_question.csv files in {args.results_dir}")
    names = [name for name in RUN_ORDER if name in found] + sorted(set(found) - set(RUN_ORDER))
    runs = {name: [read_questions(path) for _, path in sorted(found[name].items())] for name in names}
    english = {row["id"]: row[ENGLISH] for row in load_flores("devtest")}

    order = {direction: i for i, direction in enumerate(DIRECTIONS)}
    keys = sorted(baseline, key=lambda k: (order[(k[0], k[1])], k[2]))
    edit_types = {k: baseline[k][0] for k in keys}
    correct = {BASELINE: [{k: baseline[k][1] for k in keys}]}
    correct.update({name: [{k: seed[k][1] for k in keys} for seed in seeds] for name, seeds in runs.items()})
    with_flips = [name for name in names if name in CONTROL_OF]

    def always(conditions, k, value):
        return all(seed[k] == value for name in conditions for seed in correct[name])

    baseline_errors = [k for k in keys if not baseline[k][1]]
    persistent = [k for k in baseline_errors if always(names, k, False)]
    corrected = [k for k in baseline_errors if always(with_flips, k, True)]
    only_with_flips = {
        name: [k for k in keys if always([name], k, True) and always([CONTROL_OF[name]], k, False)]
        for name in with_flips
        if CONTROL_OF[name] in runs
    }
    only_with_control = {
        name: [k for k in keys if always([name], k, False) and always([CONTROL_OF[name]], k, True)]
        for name in only_with_flips
    }
    introduced = {name: [k for k in keys if baseline[k][1] and always([name], k, False)] for name in with_flips}

    def count_row(name, group):
        counts = [sum(edit_types[k] == edit_type for k in group) for edit_type in EDIT_TYPES]
        return [name, len(group), len(by_sentence(group))] + counts

    overview = [
        count_row("Errors of the baseline", baseline_errors),
        count_row("Persistent errors", persistent),
        count_row("Corrected errors", corrected),
    ]
    by_condition = [
        [
            TRAINING_DATA.get(name, name),
            len(only_with_flips[name]) if name in only_with_flips else "–",
            len(only_with_control[name]) if name in only_with_control else "–",
            len(introduced[name]),
        ]
        for name in with_flips
    ]
    lines = [
        "# Error analysis: example sentences",
        "",
        f"Base model: `{base_name}`. The test set has {len(keys)} triplets; the baseline answers "
        f"{len(baseline_errors)} of them incorrectly. A triplet is one query with an original sentence and its "
        "flipped version as candidates, so a sentence can occur with two query languages. In the counts below, "
        "a sentence is counted once per candidate language. Generated by `scripts/error_examples.py`.",
        "",
        "## Overview",
        "",
        "Persistent errors are answered incorrectly by the baseline and by every fine-tuned model. Corrected "
        "errors are answered incorrectly by the baseline and correctly by every model trained with flipped "
        "negatives.",
        "",
        table(["Group", "Triplets", "Sentences"] + [t.capitalize() for t in EDIT_TYPES], overview),
        "",
        "Number of triplets on which a condition trained with flipped negatives and its control disagree, and "
        "number of errors introduced by fine-tuning. A triplet is counted only when all seeds of a condition "
        "give the same answer. An introduced error is a triplet that the baseline answers correctly and the "
        "condition answers incorrectly.",
        "",
        table(
            [
                "Training data",
                "Correct with flipped negatives, incorrect in the control",
                "Incorrect with flipped negatives, correct in the control",
                "Errors introduced with flipped negatives",
            ],
            by_condition,
        ),
        "",
    ]
    lines += section(
        2, "Persistent errors",
        "Triplets answered incorrectly by the baseline and by every fine-tuned model, including the controls.",
        persistent, edit_types, texts, english,
    )
    lines += section(
        2, "Corrected errors",
        "Triplets answered incorrectly by the baseline and correctly by every model trained with flipped negatives.",
        corrected, edit_types, texts, english,
    )
    if only_with_flips:
        lines += [
            "## Triplets answered correctly with flipped negatives and incorrectly by the control",
            "",
            "Triplets answered correctly by every seed of a condition trained with flipped negatives and "
            "incorrectly by every seed of its control, whatever the answer of the baseline.",
            "",
        ]
    for name, group in only_with_flips.items():
        lines += section(
            3, LABELS.get(name, name),
            f"Compared with: {LABELS.get(CONTROL_OF[name], CONTROL_OF[name])}.",
            group, edit_types, texts, english,
        )
    out = args.results_dir / "error_examples.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved {out}")
    print(f"persistent errors: {len(persistent)} | corrected errors: {len(corrected)}")


if __name__ == "__main__":
    main()
