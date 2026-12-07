"""Fine-tune an embedding model on the training flips.

Usage:
    python scripts/train.py --run both --seed 0
    python scripts/train.py --run control --seed 0

Each training example has three sentences:

    anchor     the English sentence
    positive   the same sentence in Tigrinya or Arabic
    negative   the flipped sentence, or in a control run another, randomly
               chosen sentence of the same language

The loss is a contrastive (InfoNCE) loss over cosine similarities. For every
anchor, the candidates are the positives and negatives of the whole batch, and
the loss moves the anchor towards its own positive and away from all others.
The training loop is written out below and needs no extra packages.

Runs:
    arabic            Arabic flips
    tigrinya          Tigrinya flips
    both              flips in both languages
    negation          negation flips only, both languages
    control           both languages, random negatives instead of flips
    control_arabic    Arabic, random negatives
    control_tigrinya  Tigrinya, random negatives

A control run uses the same sentences as the matching run with flips, so the
flips are the only difference between the two.

A fixed set of training sentences is held out of every run. Triplet accuracy on
their flips is reported before and after training, as a validation score. These
flips were drafted by a language model and have not been reviewed.

The test set (FLORES devtest) is never used here. The script stops if a test id
or a test sentence appears in the training or validation data.

Outputs:
    models/<run>_seed<seed>/              the fine-tuned model (not tracked by git)
    results/train_<run>_seed<seed>.json   settings, data counts, validation accuracy
"""

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from baseline_triplets import summarize, summarize_groups
from common import (
    EDIT_TYPES,
    ENGLISH,
    LANGS,
    MODELS,
    RESULTS_DIR,
    ROOT,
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

TRAIN_DIR = ROOT / "data" / "train"
MODELS_DIR = ROOT / "models"
MAX_GRAD_NORM = 1.0  # gradients are clipped to this norm

RUNS = {
    "arabic": {"langs": ["arb_Arab"], "negatives": "flipped", "edit_types": EDIT_TYPES},
    "tigrinya": {"langs": ["tir_Ethi"], "negatives": "flipped", "edit_types": EDIT_TYPES},
    "both": {"langs": LANGS, "negatives": "flipped", "edit_types": EDIT_TYPES},
    "negation": {"langs": LANGS, "negatives": "flipped", "edit_types": ["negation"]},
    "control": {"langs": LANGS, "negatives": "random", "edit_types": EDIT_TYPES},
    "control_arabic": {"langs": ["arb_Arab"], "negatives": "random", "edit_types": EDIT_TYPES},
    "control_tigrinya": {"langs": ["tir_Ethi"], "negatives": "random", "edit_types": EDIT_TYPES},
}


def run_name(run, seed, base):
    """Name of the model folder and of the result files of one run."""
    return f"{run}_seed{seed}" if base == "e5" else f"{base}_{run}_seed{seed}"


def read_train_flips(train_dir, lang):
    """The training flips of one language, or None if the file does not exist."""
    path = train_dir / f"flips_{lang}.jsonl"
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def stop_if_test_data(rows):
    """Stop if a row uses a test id or a test sentence. Guards against training on the test set."""
    devtest = load_flores("devtest")
    flores = {row["id"]: row for row in devtest}
    test_texts = {row[code] for row in devtest for code in [ENGLISH] + LANGS}
    for lang in LANGS:
        path = TEST_DIR / f"flips_{lang}.csv"
        if path.exists():
            flips, _ = read_flips(path, lang, flores)
            test_texts |= {flip["flipped"] for flip in flips}
    bad = [
        row["id"]
        for row in rows
        if row["id"] in flores
        or not row["id"].startswith("dev-")
        or any(row[field] in test_texts for field in ("original", "english", "flipped"))
    ]
    if bad:
        sys.exit(
            f"Test data found in the training data: {len(bad)} rows, for example {bad[:5]}. "
            "Training stopped."
        )


def make_batches(examples, batch_size, rng):
    """Shuffled batches of examples in which no sentence occurs twice.

    A sentence has up to three flips, so its anchor and positive appear in up to
    three examples. Keeping them in separate batches stops a sentence from being
    used as a negative for itself.
    """
    remaining = list(range(len(examples)))
    rng.shuffle(remaining)
    batches = []
    while remaining:
        batch, texts, rest = [], set(), []
        for index in remaining:
            example = examples[index]
            if len(batch) < batch_size and texts.isdisjoint(example):
                batch.append(example)
                texts.update(example)
            else:
                rest.append(index)
        batches.append(batch)
        remaining = rest
    return batches


def validate(model, key, rows, batch_size):
    """Triplet accuracy on held-out training sentences: English query, original against flipped."""
    scores = {}
    for lang in LANGS:
        subset = [row for row in rows if row["lang"] == lang]
        if not subset:
            continue
        query = encode(model, key, [row["english"] for row in subset], batch_size)
        original = encode(model, key, [row["original"] for row in subset], batch_size)
        flipped = encode(model, key, [row["flipped"] for row in subset], batch_size)
        sim_true = (query * original).sum(axis=1)
        sim_flipped = (query * flipped).sum(axis=1)
        edit_types = np.array([row["edit_type"] for row in subset])
        scores[lang] = {
            **summarize(sim_true, sim_flipped),
            "by_edit_type": summarize_groups(sim_true, sim_flipped, edit_types, EDIT_TYPES),
        }
    return scores


def print_validation(label, scores):
    for lang, score in scores.items():
        by_type = {t: s["accuracy"] for t, s in score["by_edit_type"].items()}
        print(f"  validation {label:6s} {lang}: {score['accuracy']:.3f} (n={score['n']}) {by_type}")


def main():
    default = "(default: %(default)s)"
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True, choices=list(RUNS), help="training condition")
    parser.add_argument("--seed", type=int, default=0, help=f"random seed {default}")
    parser.add_argument("--base", default="e5", choices=list(MODELS), help=f"model to fine-tune {default}")
    parser.add_argument("--epochs", type=int, default=3, help=f"passes over the training examples {default}")
    parser.add_argument("--batch-size", type=int, default=32, help=f"training examples per step {default}")
    parser.add_argument("--lr", type=float, default=2e-5, help=f"peak learning rate {default}")
    parser.add_argument("--scale", type=float, default=20.0, help=f"similarity scale of the loss {default}")
    parser.add_argument(
        "--max-seq-length", type=int, help="token limit per sentence (default: the limit of the base model)"
    )
    parser.add_argument(
        "--val-sentences", type=int, default=100, help=f"sentences held out of every run {default}"
    )
    parser.add_argument("--max-steps", type=int, default=-1, help="stop after this many steps, for a quick test")
    parser.add_argument("--no-save", action="store_true", help="do not save the model, for a quick test")
    parser.add_argument("--train-dir", type=Path, default=TRAIN_DIR, help="folder with the training flips")
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR, help="folder for the fine-tuned models")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR, help="folder for the result file")
    args = parser.parse_args()

    import torch
    import torch.nn.functional as F
    from sentence_transformers.util import batch_to_device
    from transformers import get_linear_schedule_with_warmup

    run = RUNS[args.run]
    name = run_name(args.run, args.seed, args.base)
    set_seed(args.seed)
    device = pick_device()
    if device != "cuda":
        print("No GPU found: training runs on the CPU, without mixed precision, and is slow.")

    # The held-out sentences are the same for every run and seed.
    dev_ids = sorted(row["id"] for row in load_flores("dev"))
    val_ids = set(random.Random(0).sample(dev_ids, args.val_sentences))

    train_rows, val_rows = [], []
    for lang in LANGS:
        rows = read_train_flips(args.train_dir, lang)
        if rows is None:
            if lang in run["langs"]:
                sys.exit(f"No training flips for {lang}. Run: python scripts/build_train_flips.py")
            continue
        val_rows += [row for row in rows if row["id"] in val_ids]
        if lang in run["langs"]:
            train_rows += [
                row
                for row in rows
                if row["id"] not in val_ids and row["edit_type"] in run["edit_types"]
            ]
    stop_if_test_data(train_rows + val_rows)
    if not train_rows:
        sys.exit("No training examples left after filtering.")

    rng = random.Random(args.seed)
    if run["negatives"] == "random":
        pool = {
            lang: sorted({(row["id"], row["original"]) for row in train_rows if row["lang"] == lang})
            for lang in run["langs"]
        }

        def negative(row):
            while True:
                other_id, text = rng.choice(pool[row["lang"]])
                if other_id != row["id"]:
                    return text

    else:

        def negative(row):
            return row["flipped"]

    prefix = MODELS[args.base]["prefix"]
    examples = [
        (prefix + row["english"], prefix + row["original"], prefix + negative(row))
        for row in train_rows
    ]
    counts = Counter((row["lang"], row["edit_type"]) for row in train_rows)
    print(f"Run {name}: {len(train_rows)} training examples, {len(val_rows)} validation flips")
    for (lang, edit_type), count in sorted(counts.items()):
        print(f"  {lang} {edit_type}: {count}")

    model = load_model(args.base, device)
    if args.max_seq_length:
        model.max_seq_length = args.max_seq_length
    validation_before = validate(model, args.base, val_rows, args.batch_size)
    print_validation("before", validation_before)

    batches = [batch for _ in range(args.epochs) for batch in make_batches(examples, args.batch_size, rng)]
    if args.max_steps > 0:
        batches = batches[: args.max_steps]
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * len(batches)), len(batches))
    use_fp16 = device == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_fp16)

    # Newer versions of sentence-transformers name the tokenizing step `preprocess`.
    tokenize = getattr(model, "preprocess", None) or model.tokenize
    model.train()
    step_losses = []
    started = time.time()
    for step, batch in enumerate(batches, start=1):
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_fp16):
            # One embedding matrix each for the anchors, positives and negatives of the batch.
            anchor, positive, hard_negative = (
                F.normalize(
                    model(batch_to_device(tokenize(list(texts)), device))["sentence_embedding"],
                    dim=-1,
                )
                for texts in zip(*batch)
            )
            scores = anchor @ torch.cat([positive, hard_negative]).T * args.scale
            loss = F.cross_entropy(scores.float(), torch.arange(len(batch), device=scores.device))
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        step_losses.append(loss.item())
        if step % 10 == 0 or step == len(batches):
            recent = step_losses[-10:]
            print(f"  step {step}/{len(batches)} | loss {sum(recent) / len(recent):.4f}")
    train_seconds = time.time() - started
    model.eval()

    validation_after = validate(model, args.base, val_rows, args.batch_size)
    print_validation("after", validation_after)

    model_dir = args.models_dir / name
    if not args.no_save:
        model.save(str(model_dir))
        print(f"Saved the model to {model_dir}")

    settings = {
        "run": args.run,
        "base_model": MODELS[args.base]["name"],
        "prefix": prefix,
        "langs": run["langs"],
        "negatives": run["negatives"],
        "edit_types": run["edit_types"],
        "epochs": args.epochs,
        "max_steps": args.max_steps,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "loss": "InfoNCE over cosine similarity; in-batch positives and negatives as candidates",
        "scale": args.scale,
        "warmup": "linear, 10% of the steps",
        "optimizer": "AdamW",
        "weight_decay": optimizer.defaults["weight_decay"],
        "max_grad_norm": MAX_GRAD_NORM,
        "mixed_precision": use_fp16,
        "max_seq_length": model.max_seq_length,
        "batching": "shuffled; no sentence occurs twice in a batch",
        "val_sentences": args.val_sentences,
        "train_dir": repo_path(args.train_dir),
        "model_dir": None if args.no_save else repo_path(model_dir),
    }
    write_json(
        args.results_dir / f"train_{name}.json",
        {
            "run": run_info("train.py", args.seed, device, settings),
            "name": name,
            "train_examples": len(train_rows),
            "train_examples_by_lang_and_edit_type": {
                f"{lang} {edit_type}": count for (lang, edit_type), count in sorted(counts.items())
            },
            "train_sentences": len({row["id"] for row in train_rows}),
            "steps": len(batches),
            "mean_loss_first_10_steps": round(sum(step_losses[:10]) / len(step_losses[:10]), 4),
            "mean_loss_last_10_steps": round(sum(step_losses[-10:]) / len(step_losses[-10:]), 4),
            "train_seconds": round(train_seconds, 1),
            "validation_before": validation_before,
            "validation_after": validation_after,
        },
    )


if __name__ == "__main__":
    main()
