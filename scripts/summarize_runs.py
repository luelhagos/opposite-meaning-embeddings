"""Summarize the fine-tuning runs: accuracy over seeds and paired differences.

Usage:
    python scripts/summarize_runs.py

Reads from results/:
    baseline_per_question.csv, sanity_retrieval.json      the unmodified model
    eval_<run>_seed<seed>.json, ..._per_question.csv      one pair per fine-tuned model
    train_<run>_seed<seed>.json                           settings and validation scores of each run

Writes results/summary.json and results/summary.md:
    - the conditions and the number of training examples of each
    - triplet accuracy by direction and by edit type, as the mean over seeds with the
      lowest and the highest seed
    - paired differences: every condition against the baseline, and every condition
      trained with flipped negatives against its control
    - cross-lingual transfer: conditions trained on one language, scored on candidates
      in the other language
    - triplet accuracy by source of the test flip, translation retrieval accuracy and
      validation accuracy

A paired difference compares two conditions on the same test triplets. For each triplet
the share of seeds that answer it correctly is taken per condition; the difference is the
mean of these shares over the triplets. The 95% interval comes from resampling the test
sentences 10,000 times (bootstrap). Sentences are resampled, not triplets, so that the
triplets of one sentence stay together. The interval covers the choice of test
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

from common import EDIT_TYPES, ENGLISH, LANGS, MODELS, RESULTS_DIR, SOURCES, repo_path, write_json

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
# Names of the conditions in tables and charts.
LABELS = {
    BASELINE: "Baseline (no fine-tuning)",
    "tigrinya": "Flipped negatives, Tigrinya",
    "arabic": "Flipped negatives, Arabic",
    "both": "Flipped negatives, both languages",
    "negation": "Flipped negatives, both languages, negation only",
    "control_tigrinya": "Random negatives, Tigrinya (control)",
    "control_arabic": "Random negatives, Arabic (control)",
    "control": "Random negatives, both languages (control)",
}
TRAINING_DATA = {
    "tigrinya": "Tigrinya",
    "arabic": "Arabic",
    "both": "Both languages",
    "negation": "Both languages, negation only",
}
DIRECTIONS = [(ENGLISH, "tir_Ethi"), ("arb_Arab", "tir_Ethi"), (ENGLISH, "arb_Arab"), ("tir_Ethi", "arb_Arab")]
LANG_NAMES = {"eng_Latn": "English", "tir_Ethi": "Tigrinya", "arb_Arab": "Arabic"}
QUESTIONS_FILE = re.compile(r"^eval_(?P<run>.+)_seed(?P<seed>\d+)_per_question\.csv$")
ALL = "all"
SOURCE_NAMES = dict(zip(SOURCES, ["written by a native speaker", "drafted with a language model"]))
NEGATION_NOTE = (
    "The condition trained on negation flips only has no control of its own. It is compared with the "
    "control trained on both languages, which uses more training examples."
)


def label(model):
    return LABELS.get(model, f"`{model}`")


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


def read_sources(path, model):
    """Map (query language, candidate language, sentence id) to the source of the test flip."""
    with open(path, encoding="utf-8", newline="") as f:
        return {
            (row["query_lang"], row["candidate_lang"], row["id"]): row["source"]
            for row in csv.DictReader(f)
            if row["model"] == model
        }


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def find_runs(results_dir):
    """Map run name to {seed: path of the per-triplet file}."""
    runs = {}
    for path in sorted(results_dir.glob("eval_*_per_question.csv")):
        match = QUESTIONS_FILE.match(path.name)
        if match:
            runs.setdefault(match["run"], {})[int(match["seed"])] = path
    return runs


def seed_stats(matrix, mask):
    """Accuracy on the masked triplets: mean, lowest and highest seed."""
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
    """Accuracy of a minus accuracy of b on the masked triplets, with a bootstrap 95% interval.

    a and b are seed-by-triplet matrices of 0 and 1.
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
    """A copy with every float rounded to six decimals, for the result file."""
    if isinstance(obj, float):
        return round(obj, 6)
    if isinstance(obj, dict):
        return {key: rounded(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [rounded(value) for value in obj]
    return obj


def percent(value):
    return f"{100 * value:.1f}"


def signed(value):
    """A signed number with one decimal and a typographic minus sign; zero carries no sign."""
    text = f"{value:+.1f}"
    return "0.0" if text in ("+0.0", "-0.0") else text.replace("-", "−")


def accuracy_cell(stats):
    if stats["seeds"] == 1:
        return percent(stats["mean"])
    return f"{percent(stats['mean'])} ({percent(stats['min'])}–{percent(stats['max'])})"


def difference_cell(entry):
    """Difference and interval in percentage points; bold when the interval, as printed, excludes zero."""
    low, high = (round(100 * bound, 1) for bound in entry["ci95"])
    text = f"{signed(100 * entry['difference'])} [{signed(low)}, {signed(high)}]"
    return f"**{text}**" if low > 0 or high < 0 else text


def table(header, rows, numbers=True, text_columns=1):
    """A markdown table. With numbers, the columns after the first text_columns are right-aligned."""
    width = text_columns if numbers else len(header)
    rule = ["---"] * width + ["---:"] * (len(header) - width)
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(rule) + " |"]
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
    candidate_langs = np.array([k[1] for k in keys])
    sources_of = read_sources(baseline_file, base_name)
    sources = np.array([sources_of[k] for k in keys])
    ids = np.array([k[2] for k in keys])
    edit_types = np.array([baseline[k][0] for k in keys])

    # One seed-by-triplet matrix of 0 and 1 per condition.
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
    # Both query languages together, for the candidates of one language.
    candidate_scopes = [((ALL, lang), candidate_langs == lang) for lang in LANGS]

    def scope_fields(scope):
        if scope == ALL:
            return {"query_lang": ALL, "candidate_lang": ALL}
        return {"query_lang": scope[0], "candidate_lang": scope[1]}

    accuracy = []
    for group in (scopes, candidate_scopes):
        for model in models:
            for scope, scope_mask in group:
                for edit_type in [ALL] + EDIT_TYPES:
                    mask = scope_mask if edit_type == ALL else scope_mask & (edit_types == edit_type)
                    accuracy.append(
                        {
                            "model": model,
                            **scope_fields(scope),
                            "edit_type": edit_type,
                            **seed_stats(correct[model], mask),
                        }
                    )
    accuracy_by_source = [
        {
            "model": model,
            "candidate_lang": lang,
            "source": source,
            **seed_stats(correct[model], (candidate_langs == lang) & (sources == source)),
        }
        for model in models
        for lang in LANGS
        for source in SOURCES
    ]

    rng = np.random.default_rng(args.seed)
    against_baseline = [(name, BASELINE) for name in names]
    against_control = [(name, CONTROL_OF[name]) for name in names if CONTROL_OF.get(name) in correct]
    comparisons = []
    for group in (scopes, candidate_scopes):
        for model, against in against_baseline + against_control:
            for scope, scope_mask in group:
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

    # Conditions, translation retrieval and validation, from the JSON files of each run.
    conditions, retrieval, validation = [], [], []
    sanity_file = args.results_dir / "sanity_retrieval.json"
    if sanity_file.exists():
        for row in read_json(sanity_file)["results"]:
            if row["model"] == base_name and row["target"] == ENGLISH:
                retrieval.append({"model": BASELINE, "source": row["source"], "seeds": 1, "per_seed": [row["top1_accuracy"]]})
    for name in names:
        by_lang, before, after, seconds, losses, condition = {}, {}, {}, [], [], None
        for seed in seeds[name]:
            for row in read_json(args.results_dir / f"eval_{name}_seed{seed}.json")["retrieval"]:
                by_lang.setdefault(row["source"], []).append(row["top1_accuracy"])
            train_file = args.results_dir / f"train_{name}_seed{seed}.json"
            if train_file.exists():
                train = read_json(train_file)
                settings = train["run"]["settings"]
                condition = {
                    "model": name,
                    "langs": settings["langs"],
                    "negatives": settings["negatives"],
                    "edit_types": settings["edit_types"],
                    "train_examples": train["train_examples"],
                    "seeds": seeds[name],
                }
                seconds.append(train["train_seconds"])
                losses.append(train["mean_loss_last_10_steps"])
                for lang in LANGS:
                    before.setdefault(lang, []).append(train["validation_before"][lang]["accuracy"])
                    after.setdefault(lang, []).append(train["validation_after"][lang]["accuracy"])
        if condition:
            conditions.append(condition)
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
                    "mean_final_loss": float(np.mean(losses)),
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
        "triplets": len(keys),
        "sentences": len(set(ids.tolist())),
        "sentences_by_candidate_lang": {
            lang: len(set(ids[candidate_langs == lang].tolist())) for lang in LANGS
        },
    }
    write_json(
        args.results_dir / "summary.json",
        {
            "run": {
                "script": "summarize_runs.py",
                "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "settings": settings,
            },
            "models": {model: {"label": label(model), "seeds": seeds[model]} for model in models},
            "conditions": conditions,
            "accuracy": rounded(accuracy),
            "accuracy_by_source": rounded(accuracy_by_source),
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

    def difference_tables(pairs, row_name, row_label):
        return [
            "",
            "### By direction",
            "",
            table(
                [row_name] + scope_names,
                [[row_label(m)] + [difference_of(m, a, s) for s in scope_keys] for m, a in pairs],
            ),
            "",
            "### By edit type, all directions",
            "",
            table(
                [row_name] + type_names,
                [[row_label(m)] + [difference_of(m, a, ALL, t) for t in EDIT_TYPES] for m, a in pairs],
            ),
        ]

    scope_names = ["All directions"] + [direction_name(d) for d in DIRECTIONS]
    scope_keys = [scope for scope, _ in scopes]
    type_names = [edit_type.capitalize() for edit_type in EDIT_TYPES]
    seed_counts = sorted({len(seeds[name]) for name in names})
    parts = [
        "# Fine-tuning results",
        "",
        f"Base model: `{base_name}`. {len(names)} fine-tuning conditions, "
        f"{' or '.join(str(c) for c in seed_counts)} seeds each, evaluated on {len(keys)} test triplets: "
        + " and ".join(
            f"{count} {LANG_NAMES[lang]}" for lang, count in settings["sentences_by_candidate_lang"].items()
        )
        + f" sentences, each with two query languages, from {settings['sentences']} source sentences. "
        "Generated by `scripts/summarize_runs.py`.",
        "",
        "## Notation",
        "",
        "- **Triplet accuracy**: the share of test triplets in which the original sentence is more similar to "
        "the query than the flipped sentence, in percent.",
        "- **Mean (lowest–highest)**: the mean over the seeds, with the lowest and the highest value across "
        "seeds in parentheses. The baseline is a single model and has no range.",
        "- **Difference**: the accuracy of one condition minus that of another on the same triplets, in "
        f"percentage points, with a 95% bootstrap interval over test sentences ({args.resamples:,} resamples). "
        "Bold marks an interval that excludes zero. The intervals are not adjusted for the number of "
        "comparisons and do not include the variation between seeds, so a single bold cell is weak evidence "
        "on its own.",
        "",
        "## Conditions",
        "",
        table(
            ["Condition", "Run", "Training languages", "Negatives", "Edit types", "Training examples", "Seeds"],
            [[label(BASELINE)] + ["–"] * 6]
            + [
                [
                    label(c["model"]),
                    f"`{c['model']}`",
                    ", ".join(LANG_NAMES[lang] for lang in c["langs"]),
                    "flipped sentences" if c["negatives"] == "flipped" else "random sentences",
                    "all" if len(c["edit_types"]) == len(EDIT_TYPES) else ", ".join(c["edit_types"]),
                    f"{c['train_examples']:,}",
                    len(c["seeds"]),
                ]
                for c in conditions
            ],
            numbers=False,
        ),
        "",
        "## Triplet accuracy by direction",
        "",
        "Direction: language of the query → language of the two candidates.",
        "",
        table(["Condition"] + scope_names, [[label(m)] + [accuracy_of(m, s) for s in scope_keys] for m in models]),
        "",
        "## Triplet accuracy by edit type",
    ]
    for scope, scope_name in zip(scope_keys, scope_names):
        parts += [
            "",
            f"### {scope_name}",
            "",
            table(
                ["Condition"] + type_names,
                [[label(m)] + [accuracy_of(m, scope, t) for t in EDIT_TYPES] for m in models],
            ),
        ]
    parts += ["", "## Differences from the baseline"]
    parts += difference_tables(against_baseline, "Condition", label)
    if against_control:
        parts += [
            "",
            "## Differences between flipped and random negatives",
            "",
            "Each condition trained with flipped negatives minus its control, which is trained on the same "
            "sentences with random negatives.",
        ]
        if "negation" in dict(against_control):
            parts[-1] += " " + NEGATION_NOTE
        parts += difference_tables(against_control, "Training data", lambda m: TRAINING_DATA.get(m, f"`{m}`"))
    single = [c for c in conditions if len(c["langs"]) == 1 and c["model"] in correct]
    if single:
        rows = []
        for lang in LANGS:
            scope = (ALL, lang)
            trained_elsewhere = [c["model"] for c in single if c["langs"] != [lang]]
            if not trained_elsewhere:
                continue
            triplets = pick(accuracy, model=BASELINE, edit_type=ALL, **scope_fields(scope))["n"]
            rows.append([label(BASELINE), LANG_NAMES[lang], triplets, accuracy_of(BASELINE, scope), "–", "–"])
            for model in trained_elsewhere:
                control = CONTROL_OF.get(model)
                rows.append(
                    [
                        label(model),
                        LANG_NAMES[lang],
                        triplets,
                        accuracy_of(model, scope),
                        difference_of(model, BASELINE, scope),
                        difference_of(model, control, scope) if control in correct else "–",
                    ]
                )
        parts += [
            "",
            "## Cross-lingual transfer",
            "",
            "Conditions fine-tuned on one language, evaluated on candidates in the other language. Both query "
            "languages are pooled.",
            "",
            table(
                [
                    "Condition",
                    "Candidate language",
                    "Triplets",
                    "Triplet accuracy",
                    "Difference from the baseline",
                    "Difference from the control",
                ],
                rows,
                text_columns=2,
            ),
        ]
    parts += [
        "",
        "## Triplet accuracy by source of the test flip",
        "",
        "The first 30 test flips of each language were written by a native speaker. The others were drafted "
        "with a language model and checked by a native speaker. Both query languages are pooled; the number of "
        "triplets is given in the column headings.",
        "",
        table(
            ["Condition"]
            + [
                f"{LANG_NAMES[lang]}, {SOURCE_NAMES[source]} "
                f"({pick(accuracy_by_source, model=BASELINE, candidate_lang=lang, source=source)['n']})"
                for lang in LANGS
                for source in SOURCES
            ],
            [
                [label(model)]
                + [
                    accuracy_cell(pick(accuracy_by_source, model=model, candidate_lang=lang, source=source))
                    for lang in LANGS
                    for source in SOURCES
                ]
                for model in models
            ],
        ),
    ]
    if retrieval:
        retrieval_langs = [lang for lang in LANGS if any(row["source"] == lang for row in retrieval)]
        parts += [
            "",
            "## Translation retrieval",
            "",
            "Top-1 accuracy in retrieving the English translation among the 1,012 FLORES-200 devtest sentences, "
            "in percent.",
            "",
            table(
                ["Condition"] + [f"{LANG_NAMES[lang]} → English" for lang in retrieval_langs],
                [
                    [label(model)] + [accuracy_cell(pick(retrieval, model=model, source=lang)) for lang in retrieval_langs]
                    for model in models
                    if any(row["model"] == model for row in retrieval)
                ],
            ),
        ]
    if validation:
        parts += [
            "",
            "## Validation accuracy",
            "",
            "Triplet accuracy with an English query on the flips of the 100 training sentences held out of "
            "every run, before and after fine-tuning, the training loss averaged over the last 10 steps, and the "
            "training time. All values are means over the seeds.",
            "",
            table(
                ["Condition"]
                + [f"{LANG_NAMES[lang]}, {moment}" for lang in LANGS for moment in ("before", "after")]
                + ["Final training loss", "Training time (s)"],
                [
                    [label(name)]
                    + [
                        percent(pick(validation, model=name, lang=lang)[field])
                        for lang in LANGS
                        for field in ("before", "after_mean")
                    ]
                    + [
                        f"{pick(validation, model=name, lang=LANGS[0])['mean_final_loss']:.4f}",
                        f"{pick(validation, model=name, lang=LANGS[0])['mean_train_seconds']:.0f}",
                    ]
                    for name in names
                    if any(row["model"] == name for row in validation)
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
