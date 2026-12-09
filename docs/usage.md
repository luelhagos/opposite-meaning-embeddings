# Usage

[README](../README.md) · [Results](results.md) · [Method and data](method.md) ·
**Usage**

[Installation](#installation) · [Running the pipeline](#running-the-pipeline) ·
[Reproducibility](#reproducibility) · [Repository structure](#repository-structure)

This document lists the commands for every step of the project. Run all commands from the
repository root. Each result file records the model, the random seed, the settings and the
library versions.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The code was developed with Python 3.12. `requirements.txt` pins the library versions used
for the reported results: sentence-transformers 5.7.0, transformers 4.57.6 and torch 2.14.1.
The first run downloads both models from Hugging Face (about 3 GB in total).

## Running the pipeline

The repository contains every result file, so the tables and charts can be regenerated
without a GPU, as shown in [Quick start](../README.md#quick-start). The sections below run the whole
pipeline.

### Baseline

```bash
python scripts/download_flores.py      # download FLORES-200 into data/flores/ (run once)
python scripts/sanity_retrieval.py     # translation retrieval accuracy per model and language
python scripts/check_flips.py          # validate the flipped test sentences
python scripts/baseline_triplets.py    # triplet accuracy for both models
python scripts/plot_baseline.py        # chart of the baseline results
```

`download_flores.py` verifies the checksum of the downloaded archive. The baseline scripts
do not need a GPU.

### Training data

`data/train/` contains the training flips used for the reported results, so this step is
optional. The files can be rebuilt, without access to a language model, from the stored
answers of the language model in `drafts/train_answers/`:

```bash
python scripts/build_train_flips.py
```

`build_train_flips.py` keeps a drafted flip only if it differs from the original in one
unbroken span of at most three words. It writes `data/train/flips_<lang>.jsonl` and
`data/train/summary.json`. With `--sample 50` it also writes a page with a random sample of
the flips to `drafts/review/`, for review by a native speaker.

New training flips are drafted with:

```bash
python scripts/make_train_prompts.py
python scripts/request_flip_drafts.py --prompts-dir prompts/train_flips --out-dir drafts/train_answers
```

`request_flip_drafts.py` calls the Gemini API. It reads the key from the `GEMINI_API_KEY`
environment variable or from a `.env` file in the repository root, and skips prompts that
already have an answer. Drafting the published training flips took 118 requests and cost
about 56 US dollars. The answers of the language model are not deterministic, so new drafts
differ from the stored ones.

### Fine-tuning

Fine-tuning requires a GPU with CUDA. The reported results were produced on one NVIDIA GH200
(120 GB). One run trains one condition with one seed and takes 23 to 52 seconds of training
on this GPU; all 21 runs with their evaluation took about 25 minutes. Each saved model takes
about 1.1 GB of disk space. The fine-tuned models are not part of the repository.

```bash
python scripts/train.py --run both --seed 0
python scripts/evaluate_run.py --model-dir models/both_seed0
```

| `--run` | Condition | Training examples |
| --- | --- | ---: |
| `tigrinya` | Flipped negatives, Tigrinya | 1,999 |
| `arabic` | Flipped negatives, Arabic | 2,002 |
| `both` | Flipped negatives, both languages | 4,001 |
| `negation` | Flipped negatives, both languages, negation only | 1,761 |
| `control_tigrinya` | Random negatives, Tigrinya (control) | 1,999 |
| `control_arabic` | Random negatives, Arabic (control) | 2,002 |
| `control` | Random negatives, both languages (control) | 4,001 |

All runs use the default settings of `train.py`, which `python scripts/train.py --help`
lists:

| Setting | Value |
| --- | --- |
| Base model | `intfloat/multilingual-e5-base`, every input prefixed with `query: ` |
| Loss | InfoNCE over cosine similarity with scale 20; the candidates of an English sentence are the translations and the negatives of its batch |
| Optimizer | AdamW, learning rate 2e-5, weight decay 0.01, gradient clipping at norm 1.0 |
| Schedule | linear warm-up over the first 10% of the steps, then linear decay |
| Epochs and batch size | 3 epochs, batch size 32; no sentence occurs twice in a batch |
| Precision | mixed precision (16-bit floating point) on the GPU |
| Maximum input length | 512 tokens, the limit of the base model |
| Validation | the flips of 100 training sentences, held out of every run |
| Seeds | 0, 1 and 2 |

`train.py` reads only the dev split of FLORES-200 and stops if a test id or a test sentence
appears in its data. It reports triplet accuracy on the held-out training sentences before
and after training. `evaluate_run.py` scores a fine-tuned model on the test set with the
same code as the baseline, and reports translation retrieval accuracy.

To run every condition with three seeds:

```bash
for run in tigrinya arabic both negation control_tigrinya control_arabic control; do
  for seed in 0 1 2; do
    python scripts/train.py --run $run --seed $seed
    python scripts/evaluate_run.py --model-dir models/${run}_seed${seed}
  done
done
```

Models are saved to `models/`, which is not tracked, and can be deleted after their
evaluation. Results are written to `results/train_<run>_seed<seed>.json` and
`results/eval_<run>_seed<seed>.json`. These commands overwrite the published result files of
the same name; pass `--results-dir` to both scripts to write elsewhere.

### Analysis

```bash
python scripts/summarize_runs.py   # tables: results/summary.md and results/summary.json
python scripts/plot_runs.py        # charts of the summary
python scripts/error_examples.py   # test triplets grouped by the effect of fine-tuning
```

`summarize_runs.py` reports triplet accuracy by direction and edit type as the mean over
seeds, translation retrieval accuracy, and paired differences of every condition from the
baseline and of every condition with flipped negatives from its control. Each difference has
a 95% interval from resampling the test sentences.

## Reproducibility

- **Exactly reproducible.** The three analysis scripts regenerate `results/summary.md`,
  `results/error_examples.md` and the charts byte for byte from the result files in the
  repository; `results/summary.json` differs only in its time stamp. `build_train_flips.py`
  regenerates `data/train/` exactly from the stored answers.
- **Reproducible within the variation between seeds.** Fine-tuning fixes the random seeds,
  but training on a GPU with mixed precision is not bit-for-bit deterministic. A repeated
  run is expected to differ from the reported one by about as much as the seeds differ from
  each other. The models are loaded from Hugging Face without a pinned revision; the
  reported runs downloaded them in December 2026.
- **Robust to the environment.** All reported results were produced on one GPU server
  (NVIDIA GH200, 120 GB). The baseline was also scored on a CPU with older library versions
  (transformers 4.46.0, torch 2.10.0): no answer to a test triplet differed, and six of the
  1,516 pairs of similarities changed in the fourth decimal place.
- **Not reproducible.** The drafts of the language model (see [Training
  data](#training-data)) and the judgments of the native speakers.

## Repository structure

```
README.md
LICENSE                     MIT License, for the code
LICENSE-DATA                CC BY-SA 4.0, for the sentences
requirements.txt
assets/                     README banner image
docs/
  results.md                every result by research question, and the limitations
  method.md                 task, pipeline, data, and how to extend the test set
  usage.md                  installation, commands, reproducibility and this list
data/
  test/                     flipped test sentences, one CSV file per language
  train/                    training flips, one JSONL file per language, and summary.json
    review/                 samples of the training flips read by native speakers, with the verdicts
  flores/                   FLORES-200 sentences (downloaded, not tracked)
drafts/
  train_answers/            answers of the language model from which data/train/ was built
prompts/
  test_flips/               prompts used to draft test flips, and the log of the API calls
  train_flips/              log of the API calls for the training flips
scripts/
  common.py                 shared configuration and helpers
  download_flores.py        downloads FLORES-200
  make_flip_templates.py    generates the CSV templates in data/test/
  check_flips.py            validates the flipped test sentences
  make_flip_prompts.py      writes prompts for drafting new test flips
  request_flip_drafts.py    sends prompts to the Gemini API
  import_flip_drafts.py     loads drafted test flips for review
  promote_flip_drafts.py    moves reviewed drafts into the test set
  make_train_prompts.py     writes prompts for drafting training flips
  build_train_flips.py      checks drafted training flips and writes data/train/
  train.py                  fine-tunes a model on the training flips
  evaluate_run.py           scores a fine-tuned model on the test set
  summarize_runs.py         compares the conditions: means over seeds and paired differences
  plot_runs.py              plots the fine-tuning results
  error_examples.py         groups test triplets by the effect of fine-tuning
  sanity_retrieval.py       translation retrieval accuracy of the unmodified models
  baseline_triplets.py      triplet accuracy of the unmodified models
  plot_baseline.py          plots the baseline results
results/
  sanity_retrieval.json         translation retrieval accuracy of the unmodified models
  baseline_triplets.json        baseline accuracy per model and direction
  baseline_per_question.csv     similarities and outcome of every test triplet, for both models
  baseline_accuracy.png         chart of the baseline results
  train_<run>_seed<seed>.json   settings and validation accuracy of one fine-tuning run
  eval_<run>_seed<seed>.json    test accuracy of one fine-tuned model
  eval_<run>_seed<seed>_per_question.csv   similarities and outcome of every test triplet
  summary.md, summary.json      comparison of all conditions
  runs_*.png                    charts of the fine-tuning results
  error_examples.md             test triplets grouped by the effect of fine-tuning
```
