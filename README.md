# Opposite Meaning: Testing and Fixing Sentence Embeddings in Tigrinya and Arabic

Multilingual embedding models often rate two sentences as nearly identical even when one
small change, such as adding "not", reverses the meaning. This project measures how often
that happens in Tigrinya and Arabic, fine-tunes a model to correct it, and tests whether a
correction learned in one language transfers to the other.

## Summary of results

- Without fine-tuning, multilingual-E5 prefers the original sentence to its flipped version
  in 83.8% of 758 test triplets. Accuracy is 93.3% for English → Arabic and between 78.9%
  and 81.6% in the three directions that involve Tigrinya. Antonym substitutions are the
  hardest edit type (69.7%).
- Fine-tuning with flipped sentences as negatives raises accuracy to between 87.5% and
  88.8%, depending on the training data.
- Controls trained with random negatives reach 85.2% to 87.1%. The gain that can be
  attributed to the flipped negatives is +3.6 percentage points (95% interval +1.0 to +6.2)
  for Arabic training data and +0.4 (−1.5 to +2.2) for Tigrinya training data.
- Flipped negatives in Arabic alone improve accuracy on Tigrinya candidates by about five
  percentage points, while the Arabic control gains at most 2.5 points. This indicates
  transfer from Arabic to Tigrinya. In the other direction, Tigrinya flipped negatives do
  not improve on their control.
- Training on negation flips alone raises negation accuracy to 98.4% but improves antonym
  accuracy no more than the control does. Antonym substitutions remain the hardest edit
  type after fine-tuning (at most 78.0%).

## Research questions

- **RQ1.** How often do pretrained multilingual embedding models rate a flipped sentence
  as closer to the query than the original sentence?
- **RQ2.** Does fine-tuning with flipped sentences as hard negatives reduce these errors,
  beyond what fine-tuning with random negatives achieves?
- **RQ3.** Does an improvement learned in Arabic transfer to Tigrinya, and the reverse?
- **RQ4.** Does the model learn the change in meaning, or only to detect negation words?
  This is tested by training on negation flips alone and evaluating on antonym and number
  flips.

## Method

- **Flipped sentences.** A flipped sentence, or flip, differs from the original sentence by
  one minimal edit, usually a single word or number, and has a different meaning. Each flip
  is labelled by edit type: `negation`, `antonym` or `number`.
- **Test set.** FLORES-200 devtest sentences with their human Tigrinya and Arabic
  translations, each paired with a flip in the same language: 185 Tigrinya and 194 Arabic
  sentences. The first 30 flips per language were written by native speakers; the others
  were drafted by a language model and checked by a native speaker.
- **Evaluation.** A test triplet consists of a query in one language and two candidates in
  another: the original sentence and its flip. The triplet is answered correctly when the
  original has the higher cosine similarity to the query. Triplet accuracy is the share of
  triplets answered correctly; chance level is 50%. Four directions are evaluated, written
  as query language → candidate language: English → Tigrinya, Arabic → Tigrinya,
  English → Arabic and Tigrinya → Arabic, 758 triplets in total.
- **Models.** LaBSE and multilingual-E5 (base). Arabic is among the languages that both
  models list as supported; Tigrinya is not.
- **Fine-tuning.** multilingual-E5 is fine-tuned with a contrastive (InfoNCE) objective on
  an English sentence, its translation and a negative. In four conditions the negative is
  the flip of the translation: Tigrinya only, Arabic only, both languages, and both
  languages with negation flips only. In three control conditions the negative is a random
  sentence of the same language. The training sentences come from the FLORES-200 dev
  split, which shares no sentence with the test set. Each condition is run with three seeds.
- **Statistics.** Baseline accuracy is reported with 95% Wilson confidence intervals.
  Fine-tuned conditions are reported as the mean over the seeds. Two conditions are
  compared on the same triplets, with a 95% bootstrap interval from resampling the test
  sentences.

## Results

### Baseline (RQ1)

Triplet accuracy of the unmodified models on the test set, in percent, with 95% Wilson
confidence intervals. A direction is the language of the query → the language of the two
candidates.

| Direction | Sentences | LaBSE | multilingual-E5 |
| --- | --- | --- | --- |
| English → Tigrinya | 185 | 65.4 [58.3, 71.9] | 81.6 [75.4, 86.5] |
| Arabic → Tigrinya | 185 | 67.0 [60.0, 73.4] | 78.9 [72.5, 84.2] |
| English → Arabic | 194 | 95.9 [92.1, 97.9] | 93.3 [88.9, 96.0] |
| Tigrinya → Arabic | 194 | 66.0 [59.1, 72.3] | 80.9 [74.8, 85.8] |

![Triplet accuracy of the unmodified models by direction](results/baseline_accuracy.png)

Triplet accuracy by edit type, with an English query:

| Candidates | Model | Negation | Antonym | Number |
| --- | --- | --- | --- | --- |
| Tigrinya | LaBSE | 63.5 | 63.0 | 71.4 |
| Tigrinya | multilingual-E5 | 95.2 | 67.1 | 85.7 |
| Arabic | LaBSE | 95.8 | 93.5 | 100.0 |
| Arabic | multilingual-E5 | 100.0 | 85.7 | 95.6 |

- With an English query, both models separate original and flipped sentences more reliably
  in Arabic than in Tigrinya.
- With a Tigrinya query, accuracy on Arabic candidates falls to 66.0% for LaBSE and 80.9%
  for multilingual-E5.
- multilingual-E5 detects negation in Tigrinya but often misses antonym substitutions.
  LaBSE is weak on all three edit types in Tigrinya.
- Both models represent Tigrinya to a useful degree although it is not among their listed
  languages. In translation retrieval over 1,012 FLORES-200 sentences, top-1 accuracy for
  Tigrinya → English is 78.6% for LaBSE and 88.7% for multilingual-E5. Both reach 100.0%
  for Arabic → English.

### Fine-tuned models

multilingual-E5 was fine-tuned in seven conditions with three seeds each. Four conditions
use flipped sentences as negatives; three controls use the same training sentences with
random negatives. The table gives triplet accuracy on the test set in percent, as the mean
over the three seeds.

| Condition | All directions | English → Tigrinya | Arabic → Tigrinya | English → Arabic | Tigrinya → Arabic |
| --- | --- | --- | --- | --- | --- |
| Baseline (no fine-tuning) | 83.8 | 81.6 | 78.9 | 93.3 | 80.9 |
| Flipped negatives, Tigrinya | 87.5 | 84.7 | 83.6 | 96.2 | 85.2 |
| Flipped negatives, Arabic | 88.8 | 86.5 | 84.3 | 96.7 | 87.3 |
| Flipped negatives, both languages | 88.4 | 86.5 | 85.2 | 95.7 | 85.9 |
| Flipped negatives, both languages, negation only | 88.0 | 84.1 | 84.7 | 96.2 | 86.4 |
| Random negatives, Tigrinya (control) | 87.1 | 82.9 | 84.3 | 95.0 | 85.9 |
| Random negatives, Arabic (control) | 85.2 | 80.9 | 81.4 | 95.0 | 83.2 |
| Random negatives, both languages (control) | 86.5 | 81.1 | 82.3 | 95.2 | 86.9 |

![Triplet accuracy after fine-tuning, by direction](results/runs_by_direction.png)

Every fine-tuned model is more accurate than the baseline over all directions. The
conditions with flipped negatives reach 87.5% to 88.8%, the controls 85.2% to 87.1%, and
the baseline 83.8%.

### Effect of the flipped negatives (RQ2)

Paired differences in triplet accuracy over all 758 test triplets, in percentage points,
with 95% bootstrap intervals over test sentences.

| Training data | Flipped negatives − baseline | Random negatives − baseline | Flipped − random negatives |
| --- | --- | --- | --- |
| Tigrinya | +3.7 [+1.2, +6.3] | +3.3 [+1.3, +5.5] | +0.4 [−1.5, +2.2] |
| Arabic | +5.0 [+2.5, +7.6] | +1.5 [−0.7, +3.7] | +3.6 [+1.0, +6.2] |
| Both languages | +4.6 [+2.1, +7.2] | +2.7 [+0.7, +4.9] | +1.9 [−0.1, +4.0] |
| Both languages, negation only | +4.2 [+1.7, +6.6] | +2.7 [+0.7, +4.9] | +1.5 [−0.2, +3.1] |

The negation-only condition has no control of its own and is compared with the control
trained on both languages.

![Paired differences in triplet accuracy](results/runs_differences.png)

- All four conditions with flipped negatives improve on the baseline, by +3.7 to +5.0
  percentage points, and all four intervals exclude zero.
- The controls improve on the baseline by +1.5 to +3.3 points; the interval of the Arabic
  control includes zero. Part of the improvement therefore comes from fine-tuning on
  translation pairs and not from the flipped negatives.
- The gain attributable to the flipped negatives depends on the training language. It is
  +3.6 [+1.0, +6.2] points for Arabic, +1.9 [−0.1, +4.0] for both languages, with an
  interval that includes zero, and +0.4 [−1.5, +2.2] for Tigrinya.

### Cross-lingual transfer (RQ3)

Triplet accuracy on candidates in the language that was not used in training, in percent.

| Condition (no Tigrinya in training) | English → Tigrinya | Arabic → Tigrinya |
| --- | --- | --- |
| Baseline (no fine-tuning) | 81.6 | 78.9 |
| Flipped negatives, Arabic | 86.5 | 84.3 |
| Random negatives, Arabic (control) | 80.9 | 81.4 |

| Condition (no Arabic in training) | English → Arabic | Tigrinya → Arabic |
| --- | --- | --- |
| Baseline (no fine-tuning) | 93.3 | 80.9 |
| Flipped negatives, Tigrinya | 96.2 | 85.2 |
| Random negatives, Tigrinya (control) | 95.0 | 85.9 |

- Flipped negatives in Arabic raise accuracy on Tigrinya candidates by +5.4 [+0.4, +10.6]
  points with an Arabic query and by +4.9 [−0.4, +10.1] points with an English query; the
  second interval narrowly includes zero. This condition uses no Tigrinya during
  fine-tuning, and its accuracy on Tigrinya candidates is at least as high as that of the
  condition trained with Tigrinya flipped negatives (84.7% and 83.6%).
- The Arabic control does not show this gain with an English query (80.9%). The difference
  between the two Arabic conditions on English → Tigrinya is +5.6 [+0.4, +11.0] points.
- Flipped negatives in Tigrinya raise accuracy on Arabic candidates by +2.9 [+0.3, +5.8]
  points with an English query and by +4.3 [0.0, +8.9] points with a Tigrinya query. The
  Tigrinya control reaches similar values (95.0% and 85.9%), so this gain cannot be
  attributed to the flipped negatives.

### Edit types (RQ4)

Triplet accuracy by edit type over all four directions, in percent.

| Condition | Negation | Antonym | Number |
| --- | --- | --- | --- |
| Baseline (no fine-tuning) | 93.3 | 69.7 | 92.6 |
| Flipped negatives, Tigrinya | 95.6 | 77.2 | 92.4 |
| Flipped negatives, Arabic | 96.7 | 78.0 | 94.7 |
| Flipped negatives, both languages | 97.7 | 76.8 | 93.6 |
| Flipped negatives, both languages, negation only | 98.4 | 76.1 | 91.8 |
| Random negatives, Tigrinya (control) | 96.2 | 75.8 | 92.2 |
| Random negatives, Arabic (control) | 93.3 | 74.2 | 91.1 |
| Random negatives, both languages (control) | 95.8 | 75.8 | 90.2 |

![Triplet accuracy after fine-tuning, by edit type](results/runs_by_edit_type.png)

- Antonym substitutions are the hardest edit type before and after fine-tuning: 69.7% in
  the baseline and at most 78.0% after fine-tuning.
- Training on negation flips alone raises negation accuracy from 93.3% to 98.4%, which is
  +2.6 [+0.5, +5.1] points above the control. Antonym accuracy also rises, to 76.1%, but
  the control reaches 75.8% (difference +0.3 [−2.8, +3.6]). The antonym gain therefore
  cannot be attributed to the negation flips, and there is no evidence that training on
  negation carries over to other edit types.
- Accuracy on number changes stays within 2.5 points of the baseline in every condition.

### Translation retrieval

Top-1 accuracy in retrieving the English translation among 1,012 FLORES-200 sentences, in
percent. This checks that fine-tuning does not weaken general cross-lingual matching.

| Condition | Tigrinya → English | Arabic → English |
| --- | --- | --- |
| Baseline (no fine-tuning) | 88.7 | 100.0 |
| Flipped negatives, Tigrinya | 94.7 | 100.0 |
| Flipped negatives, Arabic | 87.1 | 99.0 |
| Flipped negatives, both languages | 92.4 | 99.6 |
| Flipped negatives, both languages, negation only | 95.5 | 99.7 |
| Random negatives, Tigrinya (control) | 99.1 | 100.0 |
| Random negatives, Arabic (control) | 97.7 | 100.0 |
| Random negatives, both languages (control) | 99.0 | 100.0 |

The controls improve Tigrinya → English retrieval the most. The conditions that include
Tigrinya flipped negatives improve it less, and the condition trained on Arabic flipped
negatives alone is slightly below the baseline. Arabic → English retrieval stays at 99.0%
or above in every condition.

### Error analysis

The baseline answers 123 of the 758 test triplets incorrectly, 91 of them antonym
substitutions. 29 triplets are answered incorrectly by every fine-tuned model, 22 of them
antonym substitutions, and 22 are answered correctly by every model trained with flipped
negatives. Fine-tuning also introduces errors: in each condition with flipped negatives,
10 to 13 triplets that the baseline answers correctly are answered incorrectly in all
three seeds. No such triplet is shared by all four conditions. The persistent and the
corrected errors are listed sentence by sentence in
[`results/error_examples.md`](results/error_examples.md).

All tables, including accuracy by edit type for each direction and the spread between
seeds, are in [`results/summary.md`](results/summary.md).

### Limitations

- The test set has 185 Tigrinya and 194 Arabic sentences. For a single direction, the
  intervals reach ±7 percentage points for baseline accuracy and ±5 for paired differences,
  and several differences between conditions lie within this uncertainty.
- Each condition was run with three seeds. The bootstrap intervals reflect the choice of
  test sentences; the variation between seeds is reported separately in
  `results/summary.md`.
- Only multilingual-E5 (base) was fine-tuned. LaBSE serves as a second baseline.
- The training flips were drafted by a language model and filtered automatically. Only a
  random sample of 50 per language was read by a native speaker, who judged none of the
  Tigrinya and two of the Arabic flips wrong (see [Data](#data)).
- The condition trained on negation flips alone has no control of the same size. It is
  compared with the control trained on both languages.
- The edit type of a sentence can differ between the two languages (60 of the 183 sentences
  with a flip in both), so results by edit type do not compare identical items across
  languages.
- All training and test sentences come from FLORES-200. The results may not carry over to
  other domains.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The first run downloads both models from Hugging Face (about 3 GB in total).

## Usage

Run all commands from the repository root. Each result file records the model, random
seed, settings and library versions.

### Baseline

```bash
python scripts/download_flores.py      # download FLORES-200 into data/flores/ (run once)
python scripts/sanity_retrieval.py     # translation retrieval accuracy per model and language
python scripts/check_flips.py          # validate the flipped sentences
python scripts/baseline_triplets.py    # triplet accuracy for both models
python scripts/plot_baseline.py        # chart of the baseline results
```

### Training data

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

### Fine-tuning

Fine-tuning requires a GPU. One run trains a model and a second command scores it:

```bash
python scripts/train.py --run both --seed 0
python scripts/evaluate_run.py --model-dir models/both_seed0
```

| Run | Training languages | Negatives |
| --- | --- | --- |
| `tigrinya` | Tigrinya | flipped sentences |
| `arabic` | Arabic | flipped sentences |
| `both` | Tigrinya and Arabic | flipped sentences |
| `negation` | Tigrinya and Arabic | flipped sentences, negation flips only |
| `control_tigrinya` | Tigrinya | random sentences |
| `control_arabic` | Arabic | random sentences |
| `control` | Tigrinya and Arabic | random sentences |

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
for run in tigrinya arabic both negation control_tigrinya control_arabic control; do
  for seed in 0 1 2; do
    python scripts/train.py --run $run --seed $seed
    python scripts/evaluate_run.py --model-dir models/${run}_seed${seed}
  done
done
```

Models are saved to `models/`, which is not tracked. Results are written to
`results/train_<run>_seed<seed>.json` and `results/eval_<run>_seed<seed>.json`.

### Analysis

To compare the conditions:

```bash
python scripts/summarize_runs.py
```

This writes `results/summary.md` and `results/summary.json`: triplet accuracy by direction
and edit type as the mean over seeds, translation retrieval accuracy, and paired
differences of every condition from the baseline and of every condition with flipped
negatives from its control. Each difference has a 95% interval from resampling the test
sentences.

```bash
python scripts/plot_runs.py        # charts of the summary
python scripts/error_examples.py   # test triplets grouped by the effect of fine-tuning
```

## Data

Both data folders contain sentences from FLORES-200, which is distributed under
CC BY-SA 4.0.

| Folder | FLORES split | Tigrinya flips | Arabic flips | Review |
| --- | --- | --- | --- | --- |
| `data/test/` | devtest | 185 | 194 | every flip written or checked by a native speaker |
| `data/train/` | dev | 2,212 | 2,213 | drafted by a language model and filtered automatically; a random sample of 50 per language read by a native speaker |

Test set by edit type: Tigrinya 63 negation, 73 antonym and 49 number; Arabic 72 negation,
77 antonym and 45 number. 183 sentences have a flip in both languages. One candidate
sentence, `devtest-0458`, is deliberately excluded from both languages. The training files
hold up to three flips per sentence, one per edit type.

The training flips were not read one by one. To estimate their error rate, a native speaker
read a random sample of 50 flips per language. A flip was judged wrong if the flipped
sentence was unnatural, if more than the marked part had changed, or if the meaning had not
changed.

| Language | Flips judged wrong | Estimated error rate | 95% Wilson interval |
| --- | --- | --- | --- |
| Tigrinya | 0 of 50 | 0% | 0.0% to 7.1% |
| Arabic | 2 of 50 | 4% | 1.1% to 13.5% |

The two Arabic flips judged wrong are an antonym substitution (`dev-0591`) and a number
change (`dev-0577`); both were judged unnatural Arabic. The training files were not
corrected after the review, so they remain the data on which the reported models were
trained. The reviewed sample pages are kept in `data/train/review/`.

A flip may involve more than one word where the grammar requires it, most often when
negation adds a particle (Arabic) or replaces a two-word verb form (Tigrinya). This applies
to 0.6% of the Tigrinya and 16% of the Arabic training flips, almost all of them negations.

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

## Repository structure

```
README.md
requirements.txt
data/
  test/                     flipped test sentences, one CSV per language
  train/                    training flips, one JSONL file per language
    review/                 samples of the training flips that were read by native speakers
  flores/                   FLORES-200 sentences (downloaded, not tracked)
prompts/
  test_flips/               prompts used to draft test flips
  train_flips/              prompts used to draft training flips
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
  summarize_runs.py         compares the conditions: means over seeds and paired differences
  plot_runs.py              plots the fine-tuning results
  error_examples.py         groups test triplets by the effect of fine-tuning
  sanity_retrieval.py       translation retrieval check
  baseline_triplets.py      baseline triplet accuracy
  plot_baseline.py          plots the baseline results
results/
  sanity_retrieval.json
  baseline_triplets.json        accuracy per model and direction
  baseline_per_question.csv     similarities and outcome of every test triplet
  baseline_accuracy.png
  train_<run>_seed<seed>.json   settings and validation accuracy of one fine-tuning run
  eval_<run>_seed<seed>.json    test accuracy of one fine-tuned model, with a CSV of every triplet
  summary.md, summary.json      comparison of all conditions
  runs_*.png                    charts of the fine-tuning results
  error_examples.md             test triplets grouped by the effect of fine-tuning
```

## Project status

| Stage | Status |
| --- | --- |
| Proposal | Submitted |
| Test set | Complete: 185 Tigrinya and 194 Arabic sentences |
| Baseline evaluation of LaBSE and multilingual-E5 | Complete |
| Training data | Complete: 2,212 Tigrinya and 2,213 Arabic flips, with a sample of 50 per language reviewed |
| Fine-tuning and transfer experiments | Complete: seven conditions, three seeds each |
| Report, slides, video and process document | Not started |

## References

- FLORES-200: https://github.com/facebookresearch/flores
- ALEE (EMNLP 2026), English minimal pairs for embedding evaluation: https://github.com/Andrian0s/any-lang-embed-eval
