# Results

[README](../README.md) · **Results** · [Method and data](method.md) ·
[Usage](usage.md)

[Research questions](#research-questions) · [Summary](#summary) ·
[Baseline (RQ1)](#baseline-rq1) · [Fine-tuned models](#fine-tuned-models) ·
[Effect of the flipped negatives (RQ2)](#effect-of-the-flipped-negatives-rq2) ·
[Cross-lingual transfer (RQ3)](#cross-lingual-transfer-rq3) ·
[Edit types (RQ4)](#edit-types-rq4) · [Translation retrieval](#translation-retrieval) ·
[Error analysis](#error-analysis) · [Limitations](#limitations)

This document reports every result of the project. Triplet accuracy is the share of test
triplets answered correctly; chance level is 50%. Differences are in percentage points, with
95% intervals in square brackets. The tables for the fine-tuned models, including accuracy
by edit type for each direction and the range across seeds, are in
[`results/summary.md`](../results/summary.md). The method is described in [Method and
data](method.md).

## Research questions

- **RQ1.** How often do pretrained multilingual embedding models rate a flipped sentence as
  closer to the query than the original sentence?
- **RQ2.** Does fine-tuning with flipped sentences as negatives reduce these errors, beyond
  what fine-tuning with random negatives achieves?
- **RQ3.** Does an improvement learned in Arabic transfer to Tigrinya, and the reverse?
- **RQ4.** Does the model learn the change in meaning, or only to detect negation words?
  This is tested by training on negation flips alone and evaluating on antonym and number
  flips.

## Summary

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

## Baseline (RQ1)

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

The two candidates of a triplet are almost identical to the models. The unmodified
multilingual-E5 gives a sentence and its flip a mean cosine similarity of 0.99 in both
languages, which is higher than the similarity between the sentence and its own English
translation: 0.82 for Tigrinya and 0.90 for Arabic (see `results/baseline_triplets.json`).

![Triplet accuracy of the unmodified models by direction](../results/baseline_accuracy.png)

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

## Fine-tuned models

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

![Triplet accuracy after fine-tuning, by direction](../results/runs_by_direction.png)

Every fine-tuned model is more accurate than the baseline over all directions. The
conditions with flipped negatives reach 87.5% to 88.8%, the controls 85.2% to 87.1%, and the
baseline 83.8%.

## Effect of the flipped negatives (RQ2)

Paired differences in triplet accuracy over all 758 test triplets, in percentage points,
with 95% bootstrap intervals. The negation-only condition has no control of its own and is
compared with the control trained on both languages.

| Training data | Flipped negatives − baseline | Random negatives − baseline | Flipped − random negatives |
| --- | ---: | ---: | ---: |
| Tigrinya | +3.7 [+1.2, +6.3] | +3.3 [+1.3, +5.5] | +0.4 [−1.5, +2.2] |
| Arabic | +5.0 [+2.5, +7.6] | +1.5 [−0.7, +3.7] | +3.6 [+1.0, +6.2] |
| Both languages | +4.6 [+2.1, +7.2] | +2.7 [+0.7, +4.9] | +1.9 [−0.1, +4.0] |
| Both languages, negation only | +4.2 [+1.7, +6.6] | +2.7 [+0.7, +4.9] | +1.5 [−0.2, +3.1] |

![Paired differences in triplet accuracy](../results/runs_differences.png)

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

## Cross-lingual transfer (RQ3)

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

## Edit types (RQ4)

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

![Triplet accuracy after fine-tuning, by edit type](../results/runs_by_edit_type.png)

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

## Translation retrieval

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

## Error analysis

The baseline answers 123 of the 758 test triplets incorrectly, 91 of them on antonym flips.
Of these errors, 29 persist in every fine-tuned model (22 of them on antonym flips), and 22
are corrected by every model trained with flipped negatives. Fine-tuning also introduces
errors: in each condition with flipped negatives, 10 to 13 triplets that the baseline
answers correctly are answered incorrectly in all three seeds. A condition with flipped
negatives and its control disagree in both directions. With Arabic training data, for
example, 30 triplets are answered correctly only with flipped negatives and 16 only by the
control. The counts for all conditions and the sentences concerned are listed in
[`results/error_examples.md`](../results/error_examples.md).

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
  (see [Data](method.md#data)).
- **One fine-tuned model.** Only multilingual-E5 (base) was fine-tuned. LaBSE was evaluated
  without modification only.
- **Negation-only condition.** It has no control of the same size and is compared with the
  control trained on both languages, which uses more training examples.
- **Edit types across languages.** The edit type of a sentence differs between the two
  languages for 60 of the 183 sentences that have a flip in both, so results by edit type do
  not compare identical items across languages.
- **Domain.** All training and test sentences come from FLORES-200. The results may not
  carry over to other domains.
