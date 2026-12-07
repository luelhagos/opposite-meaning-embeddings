"""List test sentences by what fine-tuning did to them, for the error analysis.

Usage:
    python scripts/error_examples.py

Reads results/baseline_per_question.csv and results/eval_<run>_seed<seed>_per_question.csv
and writes results/error_examples.md with three lists:
    - still wrong: wrong in the baseline and in every fine-tuned model
    - fixed: wrong in the baseline, right in every model trained with flips
    - fixed only with flips: right in every seed of a run trained with flips and wrong in
      every seed of its control
Each entry gives the sentence id, the edit type, the directions concerned, the English
sentence and the words that differ between the original and the flipped sentence.
"""

import argparse
import csv
import difflib
import sys
from pathlib import Path

from common import ENGLISH, MODELS, RESULTS_DIR, load_flores
from summarize_runs import BASELINE, CONTROL_OF, DIRECTIONS, LANG_NAMES, find_runs, read_questions


def read_texts(path, model):
    """Map (query language, candidate language, sentence id) to (original, flipped)."""
    with open(path, encoding="utf-8", newline="") as f:
        return {
            (row["query_lang"], row["candidate_lang"], row["id"]): (row["positive"], row["negative"])
            for row in csv.DictReader(f)
            if row["model"] == model
        }


def changed_words(original, flipped):
    """The words that differ, as 'before → after'."""
    a, b = original.split(), flipped.split()
    parts = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag != "equal":
            parts.append(f"{' '.join(a[i1:i2]) or '(nothing)'} → {' '.join(b[j1:j2]) or '(nothing)'}")
    return "; ".join(parts)


def section(title, note, keys, edit_types, texts, english):
    """One markdown table. Questions on the same sentence and candidate language share a row."""
    rows = {}
    for query_lang, candidate_lang, sentence in keys:
        rows.setdefault((candidate_lang, sentence), []).append(query_lang)
    lines = [f"## {title}", "", f"{note} {len(keys)} questions on {len(rows)} sentences.", ""]
    if rows:
        lines += ["| Sentence | Candidates | Query language | Edit type | Change | English |", "| --- | --- | --- | --- | --- | --- |"]
    order = {lang: i for i, lang in enumerate(["tir_Ethi", "arb_Arab"])}
    for (candidate_lang, sentence), queries in sorted(rows.items(), key=lambda r: (order[r[0][0]], r[0][1])):
        key = (queries[0], candidate_lang, sentence)
        change = changed_words(*texts[key]).replace("|", "\\|")
        lines.append(
            f"| {sentence} | {LANG_NAMES[candidate_lang]} | {', '.join(LANG_NAMES[q] for q in sorted(queries))} "
            f"| {edit_types[key]} | {change} | {english[sentence].replace('|', chr(92) + '|')} |"
        )
    return lines + [""]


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
    runs = {
        name: [read_questions(path) for _, path in sorted(seeds.items())]
        for name, seeds in find_runs(args.results_dir).items()
    }
    if not runs:
        sys.exit(f"No eval_<run>_seed<seed>_per_question.csv files in {args.results_dir}")
    english = {row["id"]: row[ENGLISH] for row in load_flores("devtest")}

    order = {direction: i for i, direction in enumerate(DIRECTIONS)}
    keys = sorted(baseline, key=lambda k: (order[(k[0], k[1])], k[2]))
    edit_types = {k: baseline[k][0] for k in keys}
    correct = {BASELINE: [{k: baseline[k][1] for k in keys}]}
    correct.update({name: [{k: seed[k][1] for k in keys} for seed in seeds] for name, seeds in runs.items()})
    with_flips = [name for name in runs if name in CONTROL_OF]
    models = with_flips + [name for name in runs if name not in CONTROL_OF]

    def always(names, k, value):
        return all(seed[k] == value for name in names for seed in correct[name])

    still_wrong = [k for k in keys if not baseline[k][1] and always(models, k, False)]
    fixed = [k for k in keys if not baseline[k][1] and always(with_flips, k, True)]
    lines = [
        "# Examples for the error analysis",
        "",
        f"Base model: `{base_name}`. {len(keys)} test questions, {sum(not baseline[k][1] for k in keys)} of them "
        f"wrong in the baseline. Fine-tuned models: {', '.join(f'`{m}`' for m in models)}.",
        "",
    ]
    lines += section(
        "Still wrong", "Wrong in the baseline and in every fine-tuned model.", still_wrong, edit_types, texts, english
    )
    lines += section(
        "Fixed", "Wrong in the baseline, right in every model trained with flips.", fixed, edit_types, texts, english
    )
    for name in with_flips:
        control = CONTROL_OF[name]
        if control not in runs:
            continue
        only = [k for k in keys if always([name], k, True) and always([control], k, False)]
        lines += section(
            f"Right with `{name}`, wrong with `{control}`",
            "Right in every seed of the run trained with flips, wrong in every seed of the control.",
            only, edit_types, texts, english,
        )
    out = args.results_dir / "error_examples.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved {out}")
    print(f"still wrong: {len(still_wrong)} | fixed: {len(fixed)}")


if __name__ == "__main__":
    main()
