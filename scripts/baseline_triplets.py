"""Step 1: do the pretrained models notice the flip?

Usage:
    python scripts/baseline_triplets.py
    python scripts/baseline_triplets.py --models labse

Reads data/test/flips_<lang>.csv and uses every row whose `flipped` cell is
filled in. Each test question is a triplet:

    query      the same sentence in another language
    positive   the original sentence
    negative   the flipped sentence (one word changed, same language as the positive)

The model passes when cos(query, positive) > cos(query, negative). Triplet
accuracy is the share of questions passed. Guessing gets 0.5.

Four directions are tested, named "query language -> candidate language":
English -> Tigrinya, Arabic -> Tigrinya, English -> Arabic, Tigrinya -> Arabic.

Outputs:
    results/baseline_triplets.json       accuracy per model and direction, with 95% intervals
    results/baseline_per_question.csv    one row per question; correct = False marks a fooled model

Accuracy is also reported by edit type and by source of the flip: written by
hand, or drafted by a language model and reviewed by a native speaker.

The JSON also has a `same_language` block with the project's first triplet
definition (anchor = original, positive = English, negative = flipped). The
flipped sentence is nearly identical to the original, so that score is close
to 0 and is kept only as a side note.
"""

import argparse
import csv
import gc
import math
import sys
from pathlib import Path

import numpy as np

from common import (
    EDIT_TYPES,
    ENGLISH,
    LANGS,
    MODELS,
    RESULTS_DIR,
    TEST_DIR,
    encode,
    load_flores,
    load_model,
    pick_device,
    read_flips,
    repo_path,
    run_info,
    set_seed,
    write_json,
)

SOURCES = ["hand-written", "model draft"]


def wilson_interval(successes, n, z=1.96):
    """95% confidence interval for a share. Matters because the test sets are small."""
    if n == 0:
        return [None, None]
    p = successes / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    denom = 1 + z * z / n
    low = max(0.0, (centre - margin) / denom)
    high = min(1.0, (centre + margin) / denom)
    return [round(low, 4), round(high, 4)]


def summarize(sim_true, sim_flipped):
    n = len(sim_true)
    correct = int((sim_true > sim_flipped).sum())
    return {
        "n": n,
        "accuracy": round(correct / n, 4),
        "accuracy_ci95": wilson_interval(correct, n),
        "mean_cos_query_original": round(float(sim_true.mean()), 4),
        "mean_cos_query_flipped": round(float(sim_flipped.mean()), 4),
    }


def summarize_groups(sim_true, sim_flipped, labels, groups):
    """`summarize` for each group that has at least one question."""
    return {
        group: summarize(sim_true[labels == group], sim_flipped[labels == group])
        for group in groups
        if (labels == group).any()
    }


def source_of(row):
    """Who wrote a flip: a person, or a language model whose draft a person reviewed."""
    return "model draft" if row["notes"].startswith("model draft") else "hand-written"


def load_test_flips(flips_dir, flores):
    """The filled-in test flips of every language. Stops if a file has a problem."""
    flips = {}
    for lang in LANGS:
        path = flips_dir / f"flips_{lang}.csv"
        if not path.exists():
            sys.exit(f"{path} not found. Run: python scripts/make_flip_templates.py")
        flips[lang], problems = read_flips(path, lang, flores)
        if problems:
            sys.exit(f"Problems in {path}:\n  " + "\n  ".join(problems))
        print(f"{lang}: {len(flips[lang])} flipped sentences")
    if not any(flips.values()):
        sys.exit("No flipped sentences yet. Fill in the `flipped` column first.")
    return flips


def score_triplets(model, key, name, flips, flores, batch_size):
    """Triplet accuracy of one model in every direction.

    `key` selects the input prefix and `name` labels the rows. Returns
    (results, same_language, questions): one result per direction, the side
    note on the first triplet definition, and one row per question.
    """
    results, same_language, questions = [], [], []
    for lang in LANGS:
        rows = flips[lang]
        if not rows:
            continue
        original = encode(model, key, [r["original"] for r in rows], batch_size)
        flipped = encode(model, key, [r["flipped"] for r in rows], batch_size)
        edit_types = np.array([r["edit_type"] for r in rows])
        sources = np.array([source_of(r) for r in rows])

        # The query is the same sentence in English, then in the other project language.
        other = [l for l in LANGS if l != lang]
        for query_lang in [ENGLISH] + other:
            query_texts = [flores[r["id"]][query_lang] for r in rows]
            query = encode(model, key, query_texts, batch_size)
            sim_true = (query * original).sum(axis=1)
            sim_flipped = (query * flipped).sum(axis=1)

            overall = summarize(sim_true, sim_flipped)
            results.append(
                {
                    "model": name,
                    "query_lang": query_lang,
                    "candidate_lang": lang,
                    **overall,
                    "by_edit_type": summarize_groups(sim_true, sim_flipped, edit_types, EDIT_TYPES),
                    "by_source": summarize_groups(sim_true, sim_flipped, sources, SOURCES),
                }
            )
            print(
                f"{name:38s} {query_lang} -> {lang} n={overall['n']:3d} | "
                f"accuracy {overall['accuracy']:.3f} {overall['accuracy_ci95']}"
            )
            for i, r in enumerate(rows):
                questions.append(
                    {
                        "model": name,
                        "query_lang": query_lang,
                        "candidate_lang": lang,
                        "id": r["id"],
                        "edit_type": r["edit_type"],
                        "source": sources[i],
                        "query": query_texts[i],
                        "positive": r["original"],
                        "negative": r["flipped"],
                        "sim_true": round(float(sim_true[i]), 4),
                        "sim_flipped": round(float(sim_flipped[i]), 4),
                        "correct": bool(sim_true[i] > sim_flipped[i]),
                    }
                )

        # First triplet definition of the project, kept as a side note.
        english = encode(model, key, [r["english"] for r in rows], batch_size)
        cos_original_flipped = (original * flipped).sum(axis=1)
        cos_original_english = (original * english).sum(axis=1)
        same_language.append(
            {
                "model": name,
                "lang": lang,
                "n": len(rows),
                "mean_cos_original_flipped": round(float(cos_original_flipped.mean()), 4),
                "mean_cos_original_english": round(float(cos_original_english.mean()), 4),
                "original_anchor_triplet_accuracy": round(
                    float((cos_original_english > cos_original_flipped).mean()), 4
                ),
            }
        )
    return results, same_language, questions


def write_questions(path, questions):
    """Save one row per question and report how many fooled the model."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(questions[0].keys()))
        writer.writeheader()
        writer.writerows(questions)
    fooled = sum(not q["correct"] for q in questions)
    print(f"Saved {path} ({fooled} fooled out of {len(questions)} questions)")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    parser.add_argument("--flips-dir", type=Path, default=TEST_DIR)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "baseline_triplets.json")
    parser.add_argument(
        "--per-question", type=Path, default=RESULTS_DIR / "baseline_per_question.csv"
    )
    args = parser.parse_args()

    set_seed(args.seed)
    device = pick_device()
    flores = {row["id"]: row for row in load_flores("devtest")}
    flips = load_test_flips(args.flips_dir, flores)

    results, same_language, questions = [], [], []
    for key in args.models:
        model = load_model(key, device)
        scored = score_triplets(model, key, MODELS[key]["name"], flips, flores, args.batch_size)
        for collected, new in zip((results, same_language, questions), scored):
            collected.extend(new)
        del model
        gc.collect()

    settings = {
        "flips_dir": repo_path(args.flips_dir),
        "batch_size": args.batch_size,
        "prefixes": {MODELS[k]["name"]: MODELS[k]["prefix"] for k in args.models},
    }
    info = run_info("baseline_triplets.py", args.seed, device, settings)
    write_json(args.out, {"run": info, "results": results, "same_language": same_language})
    write_questions(args.per_question, questions)


if __name__ == "__main__":
    main()
