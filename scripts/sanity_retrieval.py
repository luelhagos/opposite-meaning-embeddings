"""Translation retrieval check: match each Tigrinya or Arabic sentence to its English translation.

Usage:
    python scripts/sanity_retrieval.py
    python scripts/sanity_retrieval.py --models labse --split devtest

For every source sentence the model retrieves the most similar English sentence
among all English sentences of the split. Top-1 accuracy is the share of source
sentences for which this is the reference translation. Chance level is
1 / (number of sentences). Writes results/sanity_retrieval.json.
"""

import argparse
import gc

import numpy as np

from common import (
    ENGLISH,
    LANGS,
    MODELS,
    RESULTS_DIR,
    encode,
    load_flores,
    load_model,
    pick_device,
    run_info,
    set_seed,
    write_json,
)


def retrieval_scores(source, english):
    """source and english are aligned, unit-length embedding matrices."""
    sims = source @ english.T
    n = len(sims)
    aligned = np.diag(sims)
    top1 = float((sims.argmax(axis=1) == np.arange(n)).mean())
    unaligned_mean = float((sims.sum() - aligned.sum()) / (n * n - n))
    return {
        "n": n,
        "top1_accuracy": round(top1, 4),
        "mean_cos_translation": round(float(aligned.mean()), 4),
        "mean_cos_other_sentences": round(unaligned_mean, 4),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    parser.add_argument("--split", default="devtest", choices=["dev", "devtest"])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=RESULTS_DIR / "sanity_retrieval.json")
    args = parser.parse_args()

    set_seed(args.seed)
    device = pick_device()
    rows = load_flores(args.split)

    results = []
    for key in args.models:
        model = load_model(key, device)
        english = encode(model, key, [r[ENGLISH] for r in rows], args.batch_size)
        for lang in LANGS:
            source = encode(model, key, [r[lang] for r in rows], args.batch_size)
            scores = retrieval_scores(source, english)
            result = {"model": MODELS[key]["name"], "source": lang, "target": ENGLISH, **scores}
            results.append(result)
            print(
                f"{result['model']:38s} {lang} -> {ENGLISH}: "
                f"top-1 {scores['top1_accuracy']:.3f} | "
                f"cos to translation {scores['mean_cos_translation']:.3f} | "
                f"cos to other sentences {scores['mean_cos_other_sentences']:.3f}"
            )
        del model
        gc.collect()

    settings = {
        "split": args.split,
        "batch_size": args.batch_size,
        "prefixes": {MODELS[k]["name"]: MODELS[k]["prefix"] for k in args.models},
    }
    info = run_info("sanity_retrieval.py", args.seed, device, settings)
    write_json(args.out, {"run": info, "results": results})


if __name__ == "__main__":
    main()
