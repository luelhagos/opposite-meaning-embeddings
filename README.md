# Opposite Meaning: Testing and Fixing Sentence Embeddings in Tigrinya and Arabic

Multilingual embedding models often rate two sentences as nearly identical even when one
small change, such as adding "not", reverses the meaning. This project measures how often
that happens in Tigrinya and Arabic, fine-tunes a model to correct it, and tests whether a
correction learned in one language transfers to the other.

## Method

1. **Test set.** We take FLORES-200 sentences with their human Arabic and Tigrinya
   translations. For each sentence we write a flipped version that differs by one word or
   number and has a different meaning. Each flip is labelled as `negation`, `antonym` or
   `number`. The first 30 flips per language were written by native speakers; the others
   were drafted by a language model and checked by a native speaker.
2. **Evaluation.** The model receives a query and two candidates: the original sentence and
   its flipped version. It is correct when the original has the higher cosine similarity to
   the query. We report triplet accuracy, the share of correct decisions. Chance level is 50%.
3. **Models.** LaBSE and multilingual-E5 (base), evaluated without modification. Arabic is
   among their training languages; Tigrinya is not.
4. **Fine-tuning.** multilingual-E5 is fine-tuned with a contrastive objective that uses
   flipped sentences as hard negatives. The training conditions are Arabic only, Tigrinya
   only, both languages, and negation flips only. Each is compared with a control that is
   trained on the same sentences with a random sentence in place of the flipped one.
5. **Transfer.** We evaluate whether training on one language improves accuracy on the other.

## Baseline results

Triplet accuracy of the unmodified models on the full test set, by direction (query
language → candidate language). The 95% confidence intervals are between ±3 and ±7
percentage points.

| Direction | Sentences | LaBSE | multilingual-E5 |
| --- | --- | --- | --- |
| English → Tigrinya | 185 | 65% | 82% |
| Arabic → Tigrinya | 185 | 67% | 79% |
| English → Arabic | 194 | 96% | 93% |
| Tigrinya → Arabic | 194 | 66% | 81% |

![Triplet accuracy by direction](results/baseline_accuracy.png)

Accuracy by edit type, with an English query:

| Candidates | Model | negation | antonym | number |
| --- | --- | --- | --- | --- |
| Tigrinya | LaBSE | 63% | 63% | 71% |
| Tigrinya | multilingual-E5 | 95% | 67% | 86% |
| Arabic | LaBSE | 96% | 94% | 100% |
| Arabic | multilingual-E5 | 100% | 86% | 96% |

- With an English query, both models separate original and flipped sentences more reliably
  in Arabic than in Tigrinya.
- With a Tigrinya query, accuracy on Arabic candidates falls to 66% for LaBSE and 81% for
  multilingual-E5.
- multilingual-E5 detects negation in Tigrinya but often misses antonym substitutions.
  LaBSE is weak on all three edit types in Tigrinya.
- Both models represent Tigrinya to a useful degree despite not being trained on it. In
  translation retrieval over 1,012 FLORES sentences, top-1 accuracy for Tigrinya → English
  is 79% for LaBSE and 89% for multilingual-E5. Both reach 100% for Arabic → English.

## Fine-tuning results

multilingual-E5 was fine-tuned in seven conditions with three seeds each. Triplet accuracy
on the test set, as the mean over the seeds:

| Training data | All questions | English → Tigrinya | Arabic → Tigrinya | English → Arabic | Tigrinya → Arabic |
| --- | --- | --- | --- | --- | --- |
| Baseline, no fine-tuning | 83.8% | 81.6% | 78.9% | 93.3% | 80.9% |
| Tigrinya flips | 87.5% | 84.7% | 83.6% | 96.2% | 85.2% |
| Arabic flips | 88.8% | 86.5% | 84.3% | 96.7% | 87.3% |
| Flips in both languages | 88.4% | 86.5% | 85.2% | 95.7% | 85.9% |
| Negation flips only, both languages | 88.0% | 84.1% | 84.7% | 96.2% | 86.4% |
| Control, Tigrinya | 87.1% | 82.9% | 84.3% | 95.0% | 85.9% |
| Control, Arabic | 85.2% | 80.9% | 81.4% | 95.0% | 83.2% |
| Control, both languages | 86.5% | 81.1% | 82.3% | 95.2% | 86.9% |

![Triplet accuracy by direction for each run and its control](results/runs_by_direction.png)

Paired differences over all 758 test questions, in percentage points, with a 95% interval
from resampling the test sentences:

| Trained with flips on | Against the baseline | Against its control |
| --- | --- | --- |
| Tigrinya | +3.7 [+1.2, +6.3] | +0.4 [-1.5, +2.2] |
| Arabic | +5.0 [+2.5, +7.6] | +3.6 [+1.0, +6.2] |
| Both languages | +4.6 [+2.1, +7.2] | +1.9 [-0.1, +4.0] |
| Both languages, negation only | +4.2 [+1.7, +6.6] | +1.5 [-0.2, +3.1] |

![Paired differences against the baseline and against the control](results/runs_differences.png)

- Every model trained with flips is more accurate than the baseline, by 3.7 to 5.0
  percentage points over all questions.
- The controls, which see the same sentences with a random sentence in place of the flip,
  also improve, by 1.5 to 3.3 points. Part of the gain therefore comes from fine-tuning on
  translation pairs and not from the flips.
- The flips add a clear gain over the control for Arabic training sentences
  (+3.6 [+1.0, +6.2]). For both languages the gain is smaller and its interval includes
  zero (+1.9 [-0.1, +4.0]). For Tigrinya there is none (+0.4 [-1.5, +2.2]).
- Training on Arabic flips alone raises accuracy on Tigrinya candidates from
  81.6% to 86.5% with an English query, at least as much as training on Tigrinya flips
  (84.7%). The Arabic control does not (80.9%).
- Training on negation flips alone raises negation accuracy from 93.3% to 98.4%.
  Its accuracy on antonyms (76.1%) is the same as that of the control (75.8%).
- Antonym substitutions remain the hardest edit type: 69.7% in the baseline and at most
  78.0% after fine-tuning.
- Translation retrieval for Tigrinya → English rises from 88.7% to about 99% in the
  controls and to between 92.4% and 95.5% in the runs trained with Tigrinya flips. The
  run trained on Arabic flips alone falls slightly, to 87.1% for Tigrinya and 99.0% for
  Arabic.

All numbers, including accuracy by edit type, are in [`results/summary.md`](results/summary.md).
Sentences that stay wrong or are fixed by fine-tuning are listed in
[`results/error_examples.md`](results/error_examples.md).

## Project status

| Stage | Status |
| --- | --- |
| Proposal | Submitted |
| Test set | Complete: 185 Tigrinya and 194 Arabic sentences |
| Baseline evaluation of LaBSE and multilingual-E5 | Complete |
| Training data | Generated; Tigrinya sample reviewed, Arabic sample review in progress |
| Fine-tuning and transfer experiments | Complete: seven conditions, three seeds each |
| Slides, video, process document | Not started |

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The first run downloads both models from Hugging Face (about 3 GB in total).

## Usage

Run all commands from the repository root.

```bash
python scripts/download_flores.py      # download FLORES-200 into data/flores/ (run once)
python scripts/sanity_retrieval.py     # translation retrieval accuracy per model and language
python scripts/check_flips.py          # validate the flipped sentences
python scripts/baseline_triplets.py    # triplet accuracy for both models
python scripts/plot_baseline.py        # plot the triplet accuracy results
```

Each result file records the model, random seed, settings and library versions.

## Training data

The training flips are drafted from the FLORES-200 dev split, with one flip of each
applicable edit type per sentence:

```bash
python scripts/make_train_prompts.py
python scripts/request_flip_drafts.py --prompts-dir prompts/train_flips --out-dir drafts/train_answers
python scripts/build_train_flips.py --sample 50
```

`build_train_flips.py` keeps a flip only if it differs from the original in exactly one
place. It writes `data/train/flips_<lang>.jsonl` and `data/train/summary.json`, and with
`--sample` a page with a random sample for review by a native speaker.

## Fine-tuning

Fine-tuning requires a GPU. One run trains a model and a second command scores it:

```bash
python scripts/train.py --run both --seed 0
python scripts/evaluate_run.py --model-dir models/both_seed0
```

| Run | Training data |
| --- | --- |
| `arabic` | Arabic flips |
| `tigrinya` | Tigrinya flips |
| `both` | flips in both languages |
| `negation` | negation flips only, both languages |
| `control` | both languages, random negatives instead of flips |
| `control_arabic` | Arabic, random negatives |
| `control_tigrinya` | Tigrinya, random negatives |

Each training example consists of an English sentence, its Tigrinya or Arabic translation,
and a negative: the flipped sentence, or in a control run a random sentence of the same
language. 100 training sentences are held out of every run, and triplet accuracy on their
flips is reported before and after training as a validation score.

`train.py` reads only the FLORES dev split and stops if a test id or a test sentence appears
in its data. `evaluate_run.py` reports triplet accuracy on the test set with the same code
as the baseline, and translation retrieval accuracy as a check that fine-tuning did not
weaken general cross-lingual matching.

To run every condition with three seeds:

```bash
for run in arabic tigrinya both negation control control_arabic control_tigrinya; do
  for seed in 0 1 2; do
    python scripts/train.py --run $run --seed $seed
    python scripts/evaluate_run.py --model-dir models/${run}_seed${seed}
  done
done
```

Models are saved to `models/`, which is not tracked. Results are written to
`results/train_<run>_seed<seed>.json` and `results/eval_<run>_seed<seed>.json`.

To compare the runs:

```bash
python scripts/summarize_runs.py
```

This writes `results/summary.md` and `results/summary.json`: triplet accuracy by direction
and edit type as the mean over seeds, translation retrieval accuracy, and paired
differences of every run against the baseline and of every run trained on flips against
its control. Each difference has a 95% interval from resampling the test sentences.

```bash
python scripts/plot_runs.py        # charts of the summary
python scripts/error_examples.py   # sentences that stay wrong or are fixed by fine-tuning
```

## Extending the test set

`data/test/flips_tir_Ethi.csv` and `data/test/flips_arb_Arab.csv` contain the same 200
candidate sentences in the same order. To add a flip, complete two cells in a row:

- `flipped`: the full sentence with one word or number changed.
- `edit_type`: `negation`, `antonym` or `number`.

Rows with an empty `flipped` cell are ignored. The other columns must not be modified.

Validate the file after editing:

```bash
python scripts/check_flips.py --html-dir review
```

The script verifies that the original sentences are unchanged, that every flip differs from
its original and has a valid edit type, and lists rows in which more than one word differs.
With `--html-dir` it also writes a page that highlights each change for review by a native
speaker.

### Drafting flips with a language model

New flips can be drafted by a language model and then reviewed by a native speaker.

```bash
python scripts/make_flip_prompts.py      # write prompts for the rows without a flip
python scripts/import_flip_drafts.py     # load the model's answers into drafts/
python scripts/check_flips.py --flips-dir drafts --html-dir drafts/review --drafts-only
python scripts/promote_flip_drafts.py --lang tir_Ethi   # after review: move drafts into data/test/
```

1. `make_flip_prompts.py` assigns an edit type to each remaining sentence and writes the
   prompts to `prompts/test_flips/`. The edit type depends only on the English sentence, so
   a sentence receives the same edit type in both languages.
2. Submit each prompt to the model and save its JSON answer in `drafts/answers/`, in a file
   whose name starts with the language code, for example `tir_Ethi_batch1.json`. This can be
   done by hand or with `python scripts/request_flip_drafts.py`, which calls the Gemini API.
   The script reads the key from the `GEMINI_API_KEY` environment variable or from a `.env`
   file in the repository root, and records every call in `prompts/test_flips/api_log.jsonl`.
3. `import_flip_drafts.py` writes `drafts/flips_<lang>.csv`. Existing flips are not changed,
   and drafts are marked `draft` in the `notes` column.
4. A native speaker reads every draft on the review page and corrects or clears rows in
   `drafts/flips_<lang>.csv`.
5. `promote_flip_drafts.py` validates the reviewed file, writes it to `data/test/` and marks
   the new rows `model draft, reviewed` in the `notes` column.

Drafts and samples that are shared for review are kept in `pending_review/`, which has
its own instructions.

## Repository structure

```
README.md
requirements.txt
data/
  test/                     flipped test sentences, one CSV per language
  train/                    training flips, one JSONL file per language
  flores/                   FLORES-200 sentences (downloaded, not tracked)
pending_review/             samples of drafted flips awaiting review by a native speaker
prompts/
  test_flips/               prompts used to draft test flips
scripts/
  common.py                 shared configuration and helpers
  download_flores.py        downloads FLORES-200
  make_flip_templates.py    generates the CSV templates in data/test/
  check_flips.py            validates the flipped sentences
  make_flip_prompts.py      writes prompts for drafting new flips
  request_flip_drafts.py    sends the prompts to the Gemini API
  import_flip_drafts.py     loads drafted flips for review
  promote_flip_drafts.py    moves reviewed drafts into the test set
  make_train_prompts.py     writes prompts for drafting training flips
  build_train_flips.py      filters drafted training flips and writes data/train/
  train.py                  fine-tunes a model on the training flips
  evaluate_run.py           scores a fine-tuned model on the test set
  summarize_runs.py         compares the runs: means over seeds and paired differences
  plot_runs.py              plots the fine-tuning results
  error_examples.py         lists sentences that stay wrong or are fixed by fine-tuning
  sanity_retrieval.py       translation retrieval check
  baseline_triplets.py      baseline triplet accuracy
  plot_baseline.py          plots the baseline results
results/
  sanity_retrieval.json
  baseline_triplets.json        accuracy per model and direction
  baseline_per_question.csv     per-question similarities and outcomes
  baseline_accuracy.png
  train_<run>_seed<seed>.json   settings and validation accuracy of one fine-tuning run
  eval_<run>_seed<seed>.json    test accuracy of one fine-tuned model, with a per-question CSV
  summary.md, summary.json      all runs compared
  runs_*.png                    charts of the fine-tuning results
  error_examples.md             sentences that stay wrong or are fixed by fine-tuning
```

## Data

Both data folders contain sentences from FLORES-200, which is distributed under
CC BY-SA 4.0.

| Folder | FLORES split | Tigrinya flips | Arabic flips | Review |
| --- | --- | --- | --- | --- |
| `data/test/` | devtest | 185 | 194 | every flip written or checked by a native speaker |
| `data/train/` | dev | 2,212 | 2,213 | drafted by a language model and filtered automatically; a random sample is reviewed |

Test set by edit type: Tigrinya 63 negation, 73 antonym and 49 number; Arabic 72 negation,
77 antonym and 45 number. 183 sentences have a flip in both languages. One candidate
sentence, `devtest-0458`, is left out of both languages on purpose. The training files hold
up to three flips per sentence, one per edit type.

Sample review of the training flips, 50 random flips per language read by a native speaker:

| Language | Flips judged wrong |
| --- | --- |
| Tigrinya | 0 of 50 |
| Arabic | review in progress |

A flip may involve more than one word where the grammar requires it, most often when
negation adds a particle (Arabic) or replaces a two-word verb form (Tigrinya). This applies
to 0.6% of the Tigrinya and 16% of the Arabic training flips, almost all of them negations.

## References

- FLORES-200: https://github.com/facebookresearch/flores
- ALEE (EMNLP 2026), English minimal pairs for embedding evaluation: https://github.com/Andrian0s/any-lang-embed-eval
