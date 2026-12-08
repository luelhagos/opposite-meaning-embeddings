![Opposite Meaning Embeddings: testing meaning sensitivity in multilingual sentence embeddings in Arabic, Tigrinya and English](assets/banner.jpg)

# Opposite Meaning: Testing and Fixing Sentence Embeddings in Tigrinya and Arabic

**Luel Hagos and Shahad Baalkhashir** · IDS 703, Duke University, Fall 2026

[Quick start](#quick-start) · [Research questions](#research-questions) ·
[Summary of results](#summary-of-results) · [Method](#method) · [Results](#results) ·
[Limitations](#limitations) · [Installation](#installation) · [Usage](#usage) ·
[Data](#data) · [Extending the test set](#extending-the-test-set) ·
[Repository structure](#repository-structure) · [License](#license) ·
[References](#references)

Multilingual embedding models often rate two sentences as nearly identical even when one
small change, such as adding "not", reverses the meaning. This project measures how often
that happens in Tigrinya and Arabic, fine-tunes a model to reduce it, and tests whether an
improvement learned in one language transfers to the other.

On the test set, the unmodified multilingual-E5 gives a sentence and its altered version a
mean cosine similarity of 0.99. That is higher than the similarity between the sentence and
its own English translation: 0.82 for Tigrinya and 0.90 for Arabic (see
`results/baseline_triplets.json`).

Main result: fine-tuning multilingual-E5 to tell original sentences from such altered
sentences raises its accuracy on the test set from 83.8% to between 87.5% and 88.8%. Control
models, which are fine-tuned on the same sentences without the altered ones, gain part of
this improvement, and the gain clearly exceeds the control only when the training data is
Arabic.

A *flipped sentence*, or *flip*, is a copy of a sentence with one small edit that changes
its meaning. Three edit types are used. The examples are taken from the test set:

| Edit type | English sentence | Edit in the Tigrinya sentence | Edit in the Arabic sentence |
| --- | --- | --- | --- |
| negation | Rolando Mendoza fired his M16 rifle at the tourists. | ተኲሱሎም replaced by ኣይተኰሰሎምን ("fired at them", "did not fire at them") | ما added before the verb ("did not fire") |
| antonym | In the warm climate of the Middle East, the house was not so important. | ምዉቕ replaced by ዝሑል ("warm", "cold") | الدافئ replaced by البارد ("warm", "cold") |
| number | The 802.11n standard operates on both the 2.4Ghz and 5.0Ghz frequencies. | 2.4 replaced by 1.4 | 2.4 replaced by 1.4 |

A model is tested with *triplets*. It receives a query, which is the same sentence in
another language (in the examples above, the English sentence), and two candidates: the
original sentence and its flip. The answer is correct when the model rates the original as
more similar to the query than the flip.

```mermaid
flowchart LR
    Q["Query in English<br/>In the <b>warm</b> climate<br/>of the Middle East,<br/>the house was not<br/>so important."]
    Q -- "cosine 0.814" --> O["Original in Tigrinya<br/>ምዉቕ (warm)"]
    Q -- "cosine 0.819" --> F["Flip in Tigrinya<br/>ዝሑል (cold)"]
    classDef orig fill:#E6F2F0,stroke:#138577,color:#14243B
    classDef flip fill:#FCEFE3,stroke:#D97706,color:#14243B
    class O orig
    class F flip
```

*A triplet from the test set (`devtest-0394`), scored by the unmodified multilingual-E5. The
flip is rated as more similar to the query than the original, so the answer is incorrect.*

## Quick start

The repository contains every result file, so all tables and charts can be regenerated
without a GPU:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_flores.py    # FLORES-200 sentences, into data/flores/
python scripts/summarize_runs.py     # results/summary.md and results/summary.json
python scripts/plot_runs.py          # results/runs_*.png
python scripts/plot_baseline.py      # results/baseline_accuracy.png
python scripts/error_examples.py     # results/error_examples.md
```

These five scripts need only `numpy` and `matplotlib`; the other packages in
`requirements.txt` are used for scoring and fine-tuning. Afterwards, `git status` should
list only `results/summary.json` as modified, because it records the time of the run.

Scoring the models and fine-tuning are described in [Usage](#usage). Fine-tuning requires a
GPU with CUDA.

## Research questions

- **RQ1.** How often do pretrained multilingual embedding models rate a flipped sentence as
  closer to the query than the original sentence?
- **RQ2.** Does fine-tuning with flipped sentences as negatives reduce these errors, beyond
  what fine-tuning with random negatives achieves?
- **RQ3.** Does an improvement learned in Arabic transfer to Tigrinya, and the reverse?
- **RQ4.** Does the model learn the change in meaning, or only to detect negation words?
  This is tested by training on negation flips alone and evaluating on antonym and number
  flips.

## Summary of results

Triplet accuracy is the share of test triplets answered correctly; chance level is 50%.
Differences are in percentage points, with 95% intervals in square brackets.

- **RQ1.** Without fine-tuning, multilingual-E5 answers 83.8% of the 758 test triplets
  correctly and LaBSE 73.7%. multilingual-E5 reaches 93.3% with an English query and Arabic
  candidates, and 78.9% to 81.6% in the three directions that involve Tigrinya. Antonym
  flips are the hardest edit type (69.7%).
- **RQ2.** Fine-tuning with flipped sentences as negatives raises accuracy to between 87.5%
  and 88.8%. Control models, trained on the same sentences with random negatives, reach
  between 85.2% and 87.1%. Flipped negatives exceed their control by +3.6 [+1.0, +6.2] with
  Arabic training data, by +1.9 [−0.1, +4.0] with both languages and by +0.4 [−1.5, +2.2]
  with Tigrinya training data.
- **RQ3.** The results are consistent with transfer from Arabic to Tigrinya but do not
  establish it. Arabic flipped negatives raise accuracy on Tigrinya candidates by
  +5.1 [+0.6, +9.5] over the baseline and by +4.2 [−0.5, +9.1] over the Arabic control.
  Conversely, Tigrinya flipped negatives raise accuracy on Arabic candidates by
  +3.6 [+0.7, +6.7], which is no more than the Tigrinya control achieves.
- **RQ4.** Not resolved. Training on negation flips alone raises accuracy on negation flips
  to 98.4%. Accuracy on antonym flips rises in every fine-tuned model, and no condition with
  flipped negatives exceeds its control there by a margin that excludes zero, including the
  conditions trained on antonym flips. The test therefore cannot show whether the models
  learned more than negation.
- **Side effect.** Models trained with flipped negatives are worse at translation retrieval
  than their controls: Tigrinya → English top-1 accuracy is between 87.1% and 95.5% with
  flipped negatives and between 97.7% and 99.1% in the controls (baseline 88.7%).

## Method

The diagram shows the pipeline. Training and test sentences come from different splits of
FLORES-200, so no test sentence is used in training.

```mermaid
flowchart LR
    subgraph train["Training data: FLORES-200 dev split"]
        A["Dev sentences<br/>English, Tigrinya, Arabic"] --> B["Flips drafted by Gemini<br/>4,425, automatic checks<br/>50 per language reviewed"]
    end
    subgraph test["Test data: FLORES-200 devtest split"]
        D["200 devtest sentences"] --> E["Test flips<br/>185 Tigrinya, 194 Arabic<br/>native-speaker checked"]
    end
    B --> C["Fine-tune multilingual-E5<br/>flipped vs random negatives<br/>7 conditions × 3 seeds"]
    M["LaBSE and multilingual-E5<br/>without fine-tuning"] --> F
    C --> F["Evaluation<br/>758 test triplets<br/>and translation retrieval"]
    E --> F
```

- **Languages.** Tigrinya is a Semitic language written in the Ge'ez script and spoken
  mainly in Eritrea and northern Ethiopia. It is a low-resource language that neither of the
  two models lists as supported. Arabic is supported by both. English and the other of the
  two languages serve as query languages.
- **Flipped sentences.** A flip differs from the original sentence by one minimal edit,
  usually a single word or number, and has a different meaning. Each flip is labeled with
  its edit type: `negation`, `antonym` or `number`.
- **Test set.** 200 sentences from the devtest split of FLORES-200, a benchmark of sentences
  with human translations into 200 languages. 185 of them have a Tigrinya flip and 194 an
  Arabic flip. The first 30 flips per language were written by a native speaker; the others
  were drafted with a language model and checked by a native speaker (see [Data](#data)).
- **Evaluation.** A test triplet consists of a query and two candidates. The candidates are
  the original sentence and its flip; the query is the translation of the original sentence
  into another language. The triplet is answered correctly when the original has the higher
  cosine similarity to the query. Triplet accuracy is the share of triplets answered
  correctly; chance level is 50%. Four directions are evaluated, written as query language →
  candidate language: English → Tigrinya, Arabic → Tigrinya, English → Arabic and Tigrinya →
  Arabic. This gives 2 × 185 + 2 × 194 = 758 triplets.
- **Models.** `sentence-transformers/LaBSE` and `intfloat/multilingual-e5-base`, called
  LaBSE and multilingual-E5 below. Both are evaluated without modification; only
  multilingual-E5 is fine-tuned.
- **Fine-tuning.** multilingual-E5 is fine-tuned with a contrastive objective (InfoNCE).
  Each training example consists of an English sentence, its translation and a negative, and
  the model learns to rate the translation as more similar to the English sentence than the
  negative and the other sentences of the batch. In four conditions the negative is a flip
  of the translation: Tigrinya only, Arabic only, both languages, and both languages with
  negation flips only. In three control conditions the negative is a random sentence of the
  same language. The training sentences come from the dev split of FLORES-200, which shares
  no sentence with the test set, and their flips were drafted by a language model (Gemini).
  There are about 2,000 training examples per language. Every condition is trained three
  times with different random seeds, for three epochs with batch size 32 and learning rate
  2e-5. These settings were checked on held-out training sentences; the test set was not
  used to choose them.
- **Translation retrieval.** As a check on general cross-lingual quality, each model
  retrieves, for every Tigrinya or Arabic sentence of the devtest split, the most similar of
  its 1,012 English sentences. Top-1 accuracy is the share of sentences for which this is
  the reference translation.
- **Statistics.** Baseline accuracy is reported with 95% Wilson confidence intervals.
  Fine-tuned conditions are reported as the mean over the three seeds. Two conditions are
  compared on the same triplets, with a 95% bootstrap interval obtained by resampling the
  test sentences. The intervals are not adjusted for the number of comparisons.

## Results

All tables for the fine-tuned models, including accuracy by edit type for each direction and
the range across seeds, are in [`results/summary.md`](results/summary.md).

### Baseline (RQ1)

Triplet accuracy of the unmodified models on the test set, in percent, with 95% Wilson
confidence intervals. A direction is the language of the query → the language of the two
candidates.

| Direction | Sentences | LaBSE | multilingual-E5 |
| --- | ---: | ---: | ---: |
| English → Tigrinya | 185 | 65.4 [58.3, 71.9] | 81.6 [75.4, 86.5] |
| Arabic → Tigrinya | 185 | 67.0 [60.0, 73.4] | 78.9 [72.5, 84.2] |
| English → Arabic | 194 | 95.9 [92.1, 97.9] | 93.3 [88.9, 96.0] |
| Tigrinya → Arabic | 194 | 66.0 [59.1, 72.3] | 80.9 [74.8, 85.8] |

Over all 758 triplets, LaBSE reaches 73.7% and multilingual-E5 83.8%.

![Triplet accuracy of the unmodified models by direction](results/baseline_accuracy.png)

Triplet accuracy by edit type with an English query, in percent. The Tigrinya test set has
63 negation, 73 antonym and 49 number flips; the Arabic test set has 72, 77 and 45.

| Candidate language | Model | Negation | Antonym | Number |
| --- | ---: | ---: | ---: | ---: |
| Tigrinya | LaBSE | 63.5 | 63.0 | 71.4 |
| Tigrinya | multilingual-E5 | 95.2 | 67.1 | 85.7 |
| Arabic | LaBSE | 95.8 | 93.5 | 100.0 |
| Arabic | multilingual-E5 | 100.0 | 85.7 | 95.6 |

- With an English query, both models separate original and flipped sentences more reliably
  in Arabic than in Tigrinya.
- With a Tigrinya query, accuracy on Arabic candidates falls to 66.0% for LaBSE and 80.9%
  for multilingual-E5.
- In Tigrinya, multilingual-E5 detects negation (95.2%) but often misses antonym flips
  (67.1%). LaBSE reaches only 63.0% to 71.4% on the three edit types.
- Both models nevertheless represent Tigrinya to a useful degree. In translation retrieval,
  top-1 accuracy for Tigrinya → English is 78.6% for LaBSE and 88.7% for multilingual-E5.
  Both reach 100.0% for Arabic → English.

### Fine-tuned models

Triplet accuracy on the test set in percent, as the mean over three seeds. The baseline is
the unmodified multilingual-E5.

| Condition | All directions | English → Tigrinya | Arabic → Tigrinya | English → Arabic | Tigrinya → Arabic |
| --- | ---: | ---: | ---: | ---: | ---: |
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
conditions with flipped negatives reach 87.5% to 88.8%, the controls 85.2% to 87.1%, and the
baseline 83.8%.

### Effect of the flipped negatives (RQ2)

Paired differences in triplet accuracy over all 758 test triplets, in percentage points,
with 95% bootstrap intervals. The negation-only condition has no control of its own and is
compared with the control trained on both languages.

| Training data | Flipped negatives − baseline | Random negatives − baseline | Flipped − random negatives |
| --- | ---: | ---: | ---: |
| Tigrinya | +3.7 [+1.2, +6.3] | +3.3 [+1.3, +5.5] | +0.4 [−1.5, +2.2] |
| Arabic | +5.0 [+2.5, +7.6] | +1.5 [−0.7, +3.7] | +3.6 [+1.0, +6.2] |
| Both languages | +4.6 [+2.1, +7.2] | +2.7 [+0.7, +4.9] | +1.9 [−0.1, +4.0] |
| Both languages, negation only | +4.2 [+1.7, +6.6] | +2.7 [+0.7, +4.9] | +1.5 [−0.2, +3.1] |

![Paired differences in triplet accuracy](results/runs_differences.png)

- All four conditions with flipped negatives improve on the baseline, by +3.7 to +5.0
  percentage points, and all four intervals exclude zero.
- The controls improve on the baseline by +1.5 to +3.3 points; the interval of the Arabic
  control includes zero. Part of the improvement therefore comes from fine-tuning on
  translation pairs and not from the flipped negatives.
- Flipped negatives exceed their control by +3.6 [+1.0, +6.2] points with Arabic training
  data. With both languages (+1.9 [−0.1, +4.0]) and with Tigrinya training data
  (+0.4 [−1.5, +2.2]) the interval includes zero.
- This difference between the languages arises mainly from the controls. The conditions with
  flipped negatives reach similar accuracy whatever the training language, whereas the
  Tigrinya control gains +3.3 points over the baseline and the Arabic control +1.5.
- The controls face an easy task. Their training loss falls to 0.02 or less by the end of
  training, against 0.04 to 0.26 with flipped negatives, so they receive little training
  signal late in training. The comparison is thus between hard negatives and negatives that
  are almost uninformative.

### Cross-lingual transfer (RQ3)

Conditions fine-tuned on one language, evaluated on candidates in the other language. Both
query languages are pooled. Accuracy is in percent and differences are in percentage points.

| Condition | Candidate language | Triplets | Triplet accuracy | Difference from the baseline | Difference from the control |
| --- | --- | ---: | ---: | ---: | ---: |
| Baseline (no fine-tuning) | Tigrinya | 370 | 80.3 | – | – |
| Flipped negatives, Arabic | Tigrinya | 370 | 85.4 | +5.1 [+0.6, +9.5] | +4.2 [−0.5, +9.1] |
| Random negatives, Arabic (control) | Tigrinya | 370 | 81.2 | +0.9 [−2.6, +4.4] | – |
| Baseline (no fine-tuning) | Arabic | 388 | 87.1 | – | – |
| Flipped negatives, Tigrinya | Arabic | 388 | 90.7 | +3.6 [+0.7, +6.7] | +0.3 [−1.5, +2.0] |
| Random negatives, Tigrinya (control) | Arabic | 388 | 90.5 | +3.4 [+0.8, +6.1] | – |

- **Arabic to Tigrinya.** Arabic flipped negatives raise accuracy on Tigrinya candidates by
  +5.1 [+0.6, +9.5] points over the baseline, although this condition uses no Tigrinya
  during fine-tuning. Its accuracy on Tigrinya candidates (86.5% with an English query and
  84.3% with an Arabic query) is at least as high as that of the condition trained with
  Tigrinya flipped negatives (84.7% and 83.6%).
- The Arabic control gains +0.9 [−2.6, +4.4] points on Tigrinya candidates. The difference
  between Arabic flipped negatives and the Arabic control is +4.2 [−0.5, +9.1] points, with
  an interval that includes zero. By direction it is +5.6 [+0.4, +11.0] for English →
  Tigrinya and +2.9 [−2.0, +7.7] for Arabic → Tigrinya. The data are therefore consistent
  with a transfer of the effect of the flipped negatives, but do not establish it.
- **Tigrinya to Arabic.** Tigrinya flipped negatives raise accuracy on Arabic candidates by
  +3.6 [+0.7, +6.7] points over the baseline. The Tigrinya control gains +3.4 [+0.8, +6.1]
  points, and the difference between the two is +0.3 [−1.5, +2.0]. This gain cannot be
  attributed to the flipped negatives.

### Edit types (RQ4)

Triplet accuracy by edit type over all four directions, in percent.

| Condition | Negation | Antonym | Number |
| --- | ---: | ---: | ---: |
| Baseline (no fine-tuning) | 93.3 | 69.7 | 92.6 |
| Flipped negatives, Tigrinya | 95.6 | 77.2 | 92.4 |
| Flipped negatives, Arabic | 96.7 | 78.0 | 94.7 |
| Flipped negatives, both languages | 97.7 | 76.8 | 93.6 |
| Flipped negatives, both languages, negation only | 98.4 | 76.1 | 91.8 |
| Random negatives, Tigrinya (control) | 96.2 | 75.8 | 92.2 |
| Random negatives, Arabic (control) | 93.3 | 74.2 | 91.1 |
| Random negatives, both languages (control) | 95.8 | 75.8 | 90.2 |

![Triplet accuracy after fine-tuning, by edit type](results/runs_by_edit_type.png)

Differences between each condition with flipped negatives and its control, by edit type, in
percentage points:

| Training data | Negation | Antonym | Number |
| --- | ---: | ---: | ---: |
| Tigrinya | −0.6 [−3.2, +1.8] | +1.4 [−1.9, +4.6] | +0.2 [−3.2, +3.5] |
| Arabic | +3.3 [+0.1, +6.6] | +3.8 [−1.6, +9.0] | +3.5 [0.0, +7.6] |
| Both languages | +1.9 [−0.1, +3.9] | +1.0 [−3.4, +5.4] | +3.4 [+0.2, +7.2] |
| Both languages, negation only | +2.6 [+0.5, +5.1] | +0.3 [−2.8, +3.6] | +1.6 [−0.5, +4.0] |

- Antonym flips are the hardest edit type before and after fine-tuning: 69.7% in the
  baseline and 74.2% to 78.0% after fine-tuning.
- Training on negation flips alone raises accuracy on negation flips from 93.3% to 98.4%,
  which is +2.6 [+0.5, +5.1] points above the control.
- On antonym flips, no condition with flipped negatives exceeds its control with an interval
  that excludes zero. This holds for the negation-only condition and also for the three
  conditions whose training data contain antonym flips. The test therefore cannot
  distinguish a model that has learned only negation from one that has learned more, and RQ4
  remains open.
- Accuracy on number flips stays within 2.5 points of the baseline in every condition. The
  control trained on both languages changes it by −2.3 [−4.6, −0.5] points.

### Translation retrieval

Top-1 accuracy in retrieving the English translation among the 1,012 English sentences of
the devtest split, in percent, as the mean over three seeds.

| Condition | Tigrinya → English | Arabic → English |
| --- | ---: | ---: |
| Baseline (no fine-tuning) | 88.7 | 100.0 |
| Flipped negatives, Tigrinya | 94.7 | 100.0 |
| Flipped negatives, Arabic | 87.1 | 99.0 |
| Flipped negatives, both languages | 92.4 | 99.6 |
| Flipped negatives, both languages, negation only | 95.5 | 99.7 |
| Random negatives, Tigrinya (control) | 99.1 | 100.0 |
| Random negatives, Arabic (control) | 97.7 | 100.0 |
| Random negatives, both languages (control) | 99.0 | 100.0 |

Fine-tuning on translation pairs with random negatives raises Tigrinya → English retrieval
from 88.7% to between 97.7% and 99.1%. With flipped negatives the result is lower in every
case: 94.7% against 99.1% for Tigrinya training data, 87.1% against 97.7% for Arabic, 92.4%
against 99.0% for both languages, and 95.5% for the negation-only condition. The condition
with Arabic flipped negatives is below the baseline in all three seeds (86.7% to 87.6%).
Arabic → English retrieval stays at 99.0% or above in every condition.

### Error analysis

The baseline answers 123 of the 758 test triplets incorrectly, 91 of them on antonym flips.
Of these errors, 29 persist in every fine-tuned model (22 of them on antonym flips), and 22
are corrected by every model trained with flipped negatives. Fine-tuning also introduces
errors: in each condition with flipped negatives, 10 to 13 triplets that the baseline
answers correctly are answered incorrectly in all three seeds. A condition with flipped
negatives and its control disagree in both directions. With Arabic training data, for
example, 30 triplets are answered correctly only with flipped negatives and 16 only by the
control. The counts for all conditions and the sentences concerned are listed in
[`results/error_examples.md`](results/error_examples.md).

## Limitations

- **Test set size.** The test set has 185 Tigrinya and 194 Arabic sentences. For a single
  direction, the intervals reach ±7 percentage points for baseline accuracy and ±5 for
  paired differences, and several differences between conditions lie within this
  uncertainty.
- **Multiple comparisons.** `results/summary.md` reports 94 differences, and the intervals
  are not adjusted for this number. An isolated interval that excludes zero is weak
  evidence.
- **Seeds.** Each condition was trained with three seeds. The bootstrap intervals reflect
  the choice of test sentences and not the variation between seeds, which is reported
  separately in `results/summary.md`. The control trained on both languages, for example,
  ranges from 84.6% to 87.9% across seeds.
- **Origin of the test flips.** 155 of the 185 Tigrinya and 45 of the 194 Arabic test flips
  were drafted by the same language model as the training flips, with similar instructions.
  A fine-tuned model may partly learn the style of these drafts. On the 30 Tigrinya flips
  written by a native speaker, accuracy is lower in every condition (baseline 68.3%, with
  flipped negatives 70.6% to 77.8%) than on the drafted flips (baseline 82.6%); see
  `results/summary.md`.
- **Training flips.** The training flips were drafted by a language model. The automatic
  checks rejected none of the drafts, and only a random sample of 50 per language was read
  by a native speaker, who judged none of the Tigrinya and two of the Arabic flips wrong
  (see [Data](#data)).
- **One fine-tuned model.** Only multilingual-E5 (base) was fine-tuned. LaBSE was evaluated
  without modification only.
- **Negation-only condition.** It has no control of the same size and is compared with the
  control trained on both languages, which uses more training examples.
- **Edit types across languages.** The edit type of a sentence differs between the two
  languages for 60 of the 183 sentences that have a flip in both, so results by edit type do
  not compare identical items across languages.
- **Domain.** All training and test sentences come from FLORES-200. The results may not
  carry over to other domains.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The code was developed with Python 3.12. `requirements.txt` pins the library versions used
for the reported results: sentence-transformers 5.7.0, transformers 4.57.6 and torch 2.14.1.
The first run downloads both models from Hugging Face (about 3 GB in total).

## Usage

Run all commands from the repository root. Each result file records the model, the random
seed, the settings and the library versions.

The repository contains every result file, so the tables and charts can be regenerated
without a GPU, as shown in [Quick start](#quick-start). The sections below run the whole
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

### Reproducibility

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

## Data

All sentences come from FLORES-200. The flipped sentences were created for this project.

| Folder | FLORES-200 split | Tigrinya flips | Arabic flips |
| --- | --- | ---: | ---: |
| `data/test/` | devtest | 185 | 194 |
| `data/train/` | dev | 2,212 | 2,213 |

### Test set

`data/test/flips_tir_Ethi.csv` and `data/test/flips_arb_Arab.csv` hold the same 200 source
sentences in the same order. One sentence, `devtest-0458`, is excluded from both languages
because of its religious content. Of the other 199, 185 have a Tigrinya flip and 194 an
Arabic flip; for the rest, the language model declined to draft a flip or the reviewer
rejected it. 183 sentences have a flip in both languages and 196 in at least one.

| Source of the test flips | Tigrinya | Arabic |
| --- | ---: | ---: |
| Written by a native speaker (rows 1 to 30) | 30 | 30 |
| Drafted with a language model and checked by a native speaker | 155 | 164 |
| Total | 185 | 194 |

- **Tigrinya.** The drafts were made by Gemini with the prompts in `prompts/test_flips/`:
  the first batch in the Gemini chat application, the later batches through the API
  (`gemini-4-neon`).
- **Arabic.** 119 flips (rows 31 to 150) were drafted with Claude, reviewed with ChatGPT and
  checked by the native speaker, outside the scripts of this repository. The other 45 (rows
  151 to 200) were drafted by Gemini through the API, in the same way as the Tigrinya flips.
- **Edit types.** Tigrinya: 63 negation, 73 antonym and 49 number flips. Arabic: 72
  negation, 77 antonym and 45 number flips. For 60 of the 183 shared sentences the edit type
  differs between the languages, mainly because the Arabic flips of rows 1 to 150 were given
  their edit types independently of the Tigrinya flips.

### Training set

The training files hold up to three flips per sentence, one per edit type: 2,212 Tigrinya
flips from 995 sentences and 2,213 Arabic flips from 996 sentences. All were drafted by
Gemini (`gemini-4-neon`). The language model declined to draft 131 Tigrinya and 130 Arabic
flips; the automatic checks rejected none of the others.

The training flips were not read one by one. To estimate their error rate, a native speaker
read a random sample of 50 flips per language. A flip was judged wrong if the flipped
sentence was unnatural, if more than the marked part had changed, or if the meaning had not
changed.

| Language | Flips judged wrong | Estimated error rate | 95% Wilson interval |
| --- | ---: | ---: | ---: |
| Tigrinya | 0 of 50 | 0% | 0.0% to 7.1% |
| Arabic | 2 of 50 | 4% | 1.1% to 13.5% |

The two Arabic flips judged wrong are an antonym flip (`dev-0591`) and a number flip
(`dev-0577`); both were judged unnatural Arabic. The training files were not corrected after
the review, so they remain the data on which the reported models were trained. The reviewed
samples and the verdicts are kept in [`data/train/review/`](data/train/review/).

A flip may involve more than one word where the grammar requires it, most often when
negation adds a particle (Arabic) or replaces a two-word verb form (Tigrinya). This applies
to 0.6% of the Tigrinya and 16% of the Arabic training flips, almost all of them negation
flips.

## Extending the test set

To add a flip, complete two cells in a row of `data/test/flips_<lang>.csv`:

- `flipped`: the full sentence with one word or number changed.
- `edit_type`: `negation`, `antonym` or `number`.

Rows with an empty `flipped` cell are ignored. The other columns must not be modified.
Validate the file after editing:

```bash
python scripts/check_flips.py --html-dir review
```

The script verifies that the original sentences are unchanged and that every flip differs
from its original and has a valid edit type. It lists the rows in which more than one word
differs and reports how many sentences have a flip in both languages. With `--html-dir` it
also writes a page that highlights each change, for review by a native speaker.

### Drafting flips with a language model

New flips can be drafted by a language model and then reviewed by a native speaker.

```bash
python scripts/make_flip_prompts.py      # write prompts for the rows without a flip
python scripts/import_flip_drafts.py     # load the answers of the language model into drafts/
python scripts/check_flips.py --lang tir_Ethi --flips-dir drafts --html-dir drafts/review --drafts-only
python scripts/promote_flip_drafts.py --lang tir_Ethi   # after review: move the drafts into data/test/
```

1. `make_flip_prompts.py` assigns an edit type to each remaining sentence and writes the
   prompts to `prompts/test_flips/`. It replaces the prompt files stored there, which record
   the prompts used for the published test set; pass `--out-dir` to write elsewhere. The
   edit type depends only on the English sentence, so a sentence drafted in this way
   receives the same edit type in both languages.
2. Submit each prompt to the language model and save its JSON answer in `drafts/answers/`,
   in a file whose name starts with the language code, for example `tir_Ethi_batch1.json`.
   This can be done by hand or with `python scripts/request_flip_drafts.py`, which calls the
   Gemini API (see [Training data](#training-data) for the key) and records every call in
   `prompts/test_flips/api_log.jsonl`.
3. `import_flip_drafts.py` writes `drafts/flips_<lang>.csv`. Existing flips are not changed,
   and drafts are marked `draft` in the `notes` column.
4. A native speaker reads every draft on the review page and corrects or clears rows in
   `drafts/flips_<lang>.csv`.
5. `promote_flip_drafts.py` validates the reviewed file, writes it to `data/test/` and marks
   the new rows `model draft, reviewed` in the `notes` column.

## Repository structure

```
README.md
LICENSE                     MIT License, for the code
LICENSE-DATA                CC BY-SA 4.0, for the sentences
requirements.txt
assets/                     README banner image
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

## License

- **Code.** The code is released under the MIT License; see [`LICENSE`](LICENSE).
- **Sentences.** The original and flipped sentences in `data/`, `drafts/` and `prompts/` and
  in the per-triplet files in `results/` come from FLORES-200 or are derived from it. They
  are released under the license of FLORES-200, Creative Commons Attribution-ShareAlike 4.0
  International ([CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)); see
  [`LICENSE-DATA`](LICENSE-DATA).

## References

- NLLB Team (2022). No Language Left Behind: Scaling Human-Centered Machine Translation.
  arXiv:2207.04672. Source of FLORES-200: https://github.com/facebookresearch/flores
- Feng, F., Yang, Y., Cer, D., Arivazhagan, N., and Wang, W. (2022). Language-agnostic BERT
  Sentence Embedding. Proceedings of ACL 2022. arXiv:2007.01852. (LaBSE)
- Wang, L., Yang, N., Huang, X., Yang, L., Majumder, R., and Wei, F. (2024). Multilingual E5
  Text Embeddings: A Technical Report. arXiv:2402.05672. (multilingual-E5)
- van den Oord, A., Li, Y., and Vinyals, O. (2018). Representation Learning with Contrastive
  Predictive Coding. arXiv:1807.03748. (InfoNCE)
- ALEE (EMNLP 2026), English minimal pairs for embedding evaluation:
  https://github.com/Andrian0s/any-lang-embed-eval
