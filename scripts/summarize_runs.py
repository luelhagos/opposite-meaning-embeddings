"""Summarize the fine-tuning runs: accuracy over seeds and paired comparisons.

Usage:
    python scripts/summarize_runs.py

Reads from results/:
    baseline_per_question.csv, sanity_retrieval.json      the unmodified model
    eval_<run>_seed<seed>.json, ..._per_question.csv      one pair per fine-tuned model
    train_<run>_seed<seed>.json                           validation scores of each run

Writes results/summary.json and results/summary.md:
    - triplet accuracy by direction and by edit type, as the mean over seeds with the
      lowest and the highest seed
    - translation retrieval accuracy and validation accuracy
    - paired differences: every run against the baseline, and every run trained on
      flips against its control

A paired difference compares two models on the same questions. For each question the
share of seeds that answer it correctly is taken per model; the difference is the mean
of these shares over the questions. The 95% interval comes from resampling the test
sentences 10,000 times (bootstrap). Sentences are resampled, not questions, so that the
questions of one sentence stay together. The interval covers the choice of test
sentences; the spread between seeds is shown separately in the accuracy tables.
"""

import argparse
import csv
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from common import EDIT_TYPES, ENGLISH, LANGS, MODELS, RESULTS_DIR, repo_path, write_json

BASELINE = "baseline"
RUN_ORDER = ["tigrinya", "arabic", "both", "negation", "control_tigrinya", "control_arabic", "control"]
# The control of a run uses the same sentences with random negatives. The negation run
# has no control of its own: `control` uses the same languages but more examples.
CONTROL_OF = {
    "tigrinya": "control_tigrinya",
    "arabic": "control_arabic",
    "both": "control",
    "negation": "control",
}
DIRECTIONS = [(ENGLISH, "tir_Ethi"), ("arb_Arab", "tir_Ethi"), (ENGLISH, "arb_Arab"), ("tir_Ethi", "arb_Arab")]
LANG_NAMES = {"eng_Latn": "English", "tir_Ethi": "Tigrinya", "arb_Arab": "Arabic"}
QUESTIONS_FILE = re.compile(r"^eval_(?P<run>.+)_seed(?P<seed>\d+)_per_question\.csv$")
ALL = "all"


def direction_name(direction):
    return f"{LANG_NAMES[direction[0]]} → {LANG_NAMES[direction[1]]}"


def read_questions(path, model=None):
    """Map (query language, candidate language, sentence id) to (edit type, correct)."""
    questions = {}
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if model and row["model"] != model:
                continue
            key = (row["query_lang"], row["candidate_lang"], row["id"])
            questions[key] = (row["edit_type"], row["correct"] == "True")
    return questions


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def find_runs(results_dir):
    """Map run name to {seed: path of the per-question file}."""
    runs = {}
    for path in sorted(results_dir.glob("eval_*_per_question.csv")):
        match = QUESTIONS_FILE.match(path.name)
        if match:
            runs.setdefault(match["run"], {})[int(match["seed"])] = path
    return runs


def seed_stats(matrix, mask):
    """Accuracy on the masked questions: mean, lowest and highest seed."""
    per_seed = matrix[:, mask].mean(axis=1)
    return {
        "n": int(mask.sum()),
        "seeds": int(matrix.shape[0]),
        "mean": float(per_seed.mean()),
        "min": float(per_seed.min()),
        "max": float(per_seed.max()),
        "per_seed": [float(a) for a in per_seed],
    }


def paired_difference(a, b, mask, ids, rng, resamples):
    """Accuracy of a minus accuracy of b on the masked questions, with a bootstrap 95% interval.

    a and b are seed-by-question matrices of 0 and 1.
    """
    difference = a[:, mask].mean(axis=0) - b[:, mask].mean(axis=0)
    sentences, index = np.unique(ids[mask], return_inverse=True)
    sums = np.bincount(index, weights=difference, minlength=len(sentences))
    counts = np.bincount(index, minlength=len(sentences))
    picks = rng.integers(0, len(sentences), size=(resamples, len(sentences)))
    estimates = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    low, high = np.percentile(estimates, [2.5, 97.5])
    return {
        "n": int(mask.sum()),
        "sentences": int(len(sentences)),
        "difference": float(difference.mean()),
        "ci95": [float(low), float(high)],
    }


def rounded(obj):
    """A copy with every float rounded to four decimals, for the result file."""
    if isinstance(obj, float):
        return round(obj, 4)
    if isinstance(obj, dict):
        return {key: rounded(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [rounded(value) for value in obj]
    return obj


def percent(value):
    return f"{100 * value:.1f}"


def accuracy_cell(stats):
    if stats["seeds"] == 1:
        return percent(stats["mean"])
    return f"{percent(stats['mean'])} ({percent(stats['min'])}–{percent(stats['max'])})"


def difference_cell(entry):
    low, high = entry["ci95"]
    text = f"{100 * entry['difference']:+.1f} [{100 * low:+.1f}, {100 * high:+.1f}]"
    return f"**{text}**" if low > 0 or high < 0 else text


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--base", default="e5", choices=list(MODELS), help="model that was fine-tuned")
    parser.add_argument("--resamples", type=int, default=10000, help="bootstrap resamples")
    parser.add_argument("--seed", type=int, default=0, help="seed of the bootstrap")
    args = parser.parse_args()

    base_name = MODELS[args.base]["name"]
    baseline_file = args.results_dir / "baseline_per_question.csv"
    if not baseline_file.exists():
        sys.exit(f"{baseline_file} not found. Run: python scripts/baseline_triplets.py")
    baseline = read_questions(baseline_file, base_name)
    if not baseline:
        sys.exit(f"{baseline_file} has no rows for {base_name}")
    runs = find_runs(args.results_dir)
    if not runs:
        sys.exit(f"No eval_<run>_seed<seed>_per_question.csv files in {args.results_dir}")

    order = {direction: i for i, direction in enumerate(DIRECTIONS)}
    keys = sorted(baseline, key=lambda k: (order[(k[0], k[1])], k[2]))
    directions = np.array([order[(k[0], k[1])] for k in keys])
    ids = np.array([k[2] for k in keys])
    edit_types = np.array([baseline[k][0] for k in keys])

    # One seed-by-question matrix of 0 and 1 per model.
    correct = {BASELINE: np.array([[baseline[k][1] for k in keys]], dtype=float)}
    seeds = {BASELINE: [0]}
    names = [name for name in RUN_ORDER if name in runs] + sorted(set(runs) - set(RUN_ORDER))
    for name in names:
        rows = []
        for seed, path in sorted(runs[name].items()):
            questions = read_questions(path)
            if {k: v[0] for k, v in questions.items()} != {k: v[0] for k, v in baseline.items()}:
                sys.exit(f"{path} was scored on a different test set than the baseline. Re-run both.")
            rows.append([questions[k][1] for k in keys])
        correct[name] = np.array(rows, dtype=float)
        seeds[name] = sorted(runs[name])
    models = [BASELINE] + names

    everything = np.ones(len(keys), dtype=bool)
    scopes = [(ALL, everything)] + [(d, directions == i) for i, d in enumerate(DIRECTIONS)]

    def scope_fields(scope):
        if scope == ALL:
            return {"query_lang": ALL, "candidate_lang": ALL}
        return {"query_lang": scope[0], "candidate_lang": scope[1]}

    accuracy = []
    for model in models:
        for scope, scope_mask in scopes:
            for edit_type in [ALL] + EDIT_TYPES:
                mask = scope_mask if edit_type == ALL else scope_mask & (edit_types == edit_type)
                accuracy.append(
                    {"model": model, **scope_fields(scope), "edit_type": edit_type, **seed_stats(correct[model], mask)}
                )

    rng = np.random.default_rng(args.seed)
    pairs = [(name, BASELINE) for name in names]
    pairs += [(name, CONTROL_OF[name]) for name in names if CONTROL_OF.get(name) in correct]
    comparisons = []
    for model, against in pairs:
        for scope, scope_mask in scopes:
            for edit_type in [ALL] + EDIT_TYPES:
                mask = scope_mask if edit_type == ALL else scope_mask & (edit_types == edit_type)
                comparisons.append(
                    {
                        "model": model,
                        "against": against,
                        **scope_fields(scope),
                        "edit_type": edit_type,
                        **paired_difference(correct[model], correct[against], mask, ids, rng, args.resamples),
                    }
                )

    # Translation retrieval and validation, from the JSON files of each run.
    retrieval, validation = [], []
    sanity_file = args.results_dir / "sanity_retrieval.json"
    if sanity_file.exists():
        for row in read_json(sanity_file)["results"]:
            if row["model"] == base_name and row["target"] == ENGLISH:
                retrieval.append({"model": BASELINE, "source": row["source"], "seeds": 1, "per_seed": [row["top1_accuracy"]]})
    for name in names:
        by_lang, before, after, seconds = {}, {}, {}, []
        for seed in seeds[name]:
            for row in read_json(args.results_dir / f"eval_{name}_seed{seed}.json")["retrieval"]:
                by_lang.setdefault(row["source"], []).append(row["top1_accuracy"])
            train_file = args.results_dir / f"train_{name}_seed{seed}.json"
            if train_file.exists():
                train = read_json(train_file)
                seconds.append(train["train_seconds"])
                for lang in LANGS:
                    before.setdefault(lang, []).append(train["validation_before"][lang]["accuracy"])
                    after.setdefault(lang, []).append(train["validation_after"][lang]["accuracy"])
        for lang, values in by_lang.items():
            retrieval.append({"model": name, "source": lang, "seeds": len(values), "per_seed": values})
        for lang in after:
            validation.append(
                {
                    "model": name,
                    "lang": lang,
                    "seeds": len(after[lang]),
                    "before": float(np.mean(before[lang])),
                    "after_mean": float(np.mean(after[lang])),
                    "after_per_seed": after[lang],
                    "mean_train_seconds": float(np.mean(seconds)),
                }
            )
    for row in retrieval:
        row.update(
            target=ENGLISH,
            mean=float(np.mean(row["per_seed"])),
            min=float(min(row["per_seed"])),
            max=float(max(row["per_seed"])),
        )

    settings = {
        "results_dir": repo_path(args.results_dir),
        "base_model": base_name,
        "bootstrap_resamples": args.resamples,
        "bootstrap_seed": args.seed,
        "questions": len(keys),
    }
    write_json(
        args.results_dir / "summary.json",
        {
            "run": {
                "script": "summarize_runs.py",
                "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "settings": settings,
            },
            "models": {model: {"seeds": seeds[model]} for model in models},
            "accuracy": rounded(accuracy),
            "retrieval": rounded(retrieval),
            "validation": rounded(validation),
            "comparisons": rounded(comparisons),
        },
    )

    # The same numbers as tables.
    def pick(rows, **fields):
        return next(row for row in rows if all(row[k] == v for k, v in fields.items()))

    def accuracy_of(model, scope, edit_type=ALL):
        return accuracy_cell(pick(accuracy, model=model, edit_type=edit_type, **scope_fields(scope)))

    def difference_of(model, against, scope, edit_type=ALL):
        return difference_cell(
            pick(comparisons, model=model, against=against, edit_type=edit_type, **scope_fields(scope))
        )

    scope_names = ["All questions"] + [direction_name(d) for d in DIRECTIONS]
    scope_keys = [scope for scope, _ in scopes]
    parts = ["# Fine-tuning results", ""]
    parts += [
        f"Base model: `{base_name}`. Accuracy in percent, as the mean over seeds with the lowest and the "
        "highest seed in brackets. Differences in percentage points with a 95% bootstrap interval over "
        "test sentences; bold where the interval excludes zero. Many comparisons are shown, so a single "
        "bold cell is weak evidence on its own.",
        "",
        "## Triplet accuracy by direction",
        "",
        table(
            ["Model", "Seeds"] + scope_names,
            [[model, len(seeds[model])] + [accuracy_of(model, s) for s in scope_keys] for model in models],
        ),
        "",
        "## Triplet accuracy by edit type",
    ]
    for scope, scope_name in zip(scope_keys, scope_names):
        parts += [
            "",
            f"### {scope_name}",
            "",
            table(
                ["Model"] + EDIT_TYPES,
                [[model] + [accuracy_of(model, scope, t) for t in EDIT_TYPES] for model in models],
            ),
        ]
    parts += [
        "",
        "## Paired differences by direction",
        "",
        table(
            ["Model", "Against"] + scope_names,
            [[model, against] + [difference_of(model, against, s) for s in scope_keys] for model, against in pairs],
        ),
        "",
        "## Paired differences by edit type, all questions",
        "",
        table(
            ["Model", "Against"] + EDIT_TYPES,
            [[model, against] + [difference_of(model, against, ALL, t) for t in EDIT_TYPES] for model, against in pairs],
        ),
    ]
    if retrieval:
        sources = [lang for lang in LANGS if any(row["source"] == lang for row in retrieval)]
        parts += [
            "",
            "## Translation retrieval, top-1 accuracy",
            "",
            table(
                ["Model"] + [f"{LANG_NAMES[lang]} → English" for lang in sources],
                [
                    [model] + [accuracy_cell(pick(retrieval, model=model, source=lang)) for lang in sources]
                    for model in models
                    if any(row["model"] == model for row in retrieval)
                ],
            ),
        ]
    if validation:
        parts += [
            "",
            "## Validation accuracy, English query",
            "",
            table(
                ["Model", "Language", "Before", "After (mean)", "Training seconds (mean)"],
                [
                    [row["model"], LANG_NAMES[row["lang"]], percent(row["before"]), percent(row["after_mean"]), f"{row['mean_train_seconds']:.0f}"]
                    for row in validation
                ],
            ),
        ]
    text = "\n".join(parts) + "\n"
    summary_file = args.results_dir / "summary.md"
    summary_file.write_text(text, encoding="utf-8")
    print(f"Saved {summary_file}\n")
    print(text)


if __name__ == "__main__":
    main()
