"""Score a fine-tuned model on the test set.

Usage:
    python scripts/evaluate_run.py --model-dir models/both_seed0

Computes, on the FLORES devtest split:

  - triplet accuracy in the four directions, overall, by edit type and by
    source of the flip. The code is shared with baseline_triplets.py, so the
    numbers are comparable with the baseline.
  - top-1 translation retrieval, Tigrinya -> English and Arabic -> English, to
    check that fine-tuning did not weaken the general matching of translations.

Outputs, where <name> is the name of the model folder:
    results/eval_<name>.json
    results/eval_<name>_per_question.csv
"""

import argparse
import sys
from pathlib import Path

from baseline_triplets import load_test_flips, score_triplets, write_questions
from common import (
    ENGLISH,
    LANGS,
    MODELS,
    RESULTS_DIR,
    TEST_DIR,
    encode,
    load_flores,
    pick_device,
    repo_path,
    run_info,
    set_seed,
    write_json,
)
from sanity_retrieval import retrieval_scores


def main():
    default = "(default: %(default)s)"
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", required=True, help="folder of a fine-tuned model")
    parser.add_argument(
        "--base", default="e5", choices=list(MODELS), help=f"model it was fine-tuned from {default}"
    )
    parser.add_argument("--name", help="label for the result files (default: the name of the model folder)")
    parser.add_argument("--flips-dir", type=Path, default=TEST_DIR, help="folder with the test flips")
    parser.add_argument("--batch-size", type=int, default=32, help=f"sentences encoded at a time {default}")
    parser.add_argument("--seed", type=int, default=0, help=f"random seed {default}")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR, help="folder for the result files")
    args = parser.parse_args()
    if not Path(args.model_dir).is_dir():
        sys.exit(f"{args.model_dir} not found. Train the model first: python scripts/train.py --run <run> --seed <seed>")

    from sentence_transformers import SentenceTransformer

    set_seed(args.seed)
    device = pick_device()
    name = args.name or Path(args.model_dir).name
    devtest = load_flores("devtest")
    flores = {row["id"]: row for row in devtest}
    flips = load_test_flips(args.flips_dir, flores)

    model = SentenceTransformer(str(args.model_dir), device=device)
    triplets, same_language, questions = score_triplets(
        model, args.base, name, flips, flores, args.batch_size
    )

    retrieval = []
    english = encode(model, args.base, [row[ENGLISH] for row in devtest], args.batch_size)
    for lang in LANGS:
        source = encode(model, args.base, [row[lang] for row in devtest], args.batch_size)
        scores = retrieval_scores(source, english)
        retrieval.append({"model": name, "source": lang, "target": ENGLISH, **scores})
        print(f"{name:38s} {lang} -> {ENGLISH}: retrieval top-1 {scores['top1_accuracy']:.3f}")

    settings = {
        "model_dir": repo_path(args.model_dir),
        "base_model": MODELS[args.base]["name"],
        "prefix": MODELS[args.base]["prefix"],
        "flips_dir": repo_path(args.flips_dir),
        "batch_size": args.batch_size,
        "max_seq_length": model.max_seq_length,
        "train_results": f"results/train_{name}.json",
    }
    write_json(
        args.results_dir / f"eval_{name}.json",
        {
            "run": run_info("evaluate_run.py", args.seed, device, settings),
            "name": name,
            "triplets": triplets,
            "same_language": same_language,
            "retrieval": retrieval,
        },
    )
    write_questions(args.results_dir / f"eval_{name}_per_question.csv", questions)


if __name__ == "__main__":
    main()
