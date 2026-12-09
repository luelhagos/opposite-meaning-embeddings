![Opposite Meaning Embeddings: testing meaning sensitivity in multilingual sentence embeddings in Arabic, Tigrinya and English](assets/banner.jpg)

# Opposite Meaning: Testing and Fixing Sentence Embeddings in Tigrinya and Arabic

**Luel Hagos and Shahad Baalkhashir** · IDS 703, Duke University, Fall 2026

[Method](#method) · [Results](#results) · [Quick start](#quick-start) ·
[Documentation](#documentation) · [Repository structure](#repository-structure) ·
[Limitations](#limitations) · [License](#license) · [References](#references)

Multilingual embedding models often rate two sentences as nearly identical even when one
small change, such as adding "not", reverses the meaning. This project measures how often
that happens in Tigrinya and Arabic, fine-tunes a model to reduce it, and tests whether an
improvement learned in one language transfers to the other.

On the test set, the unmodified multilingual-E5 gives a sentence and its altered version a
mean cosine similarity of 0.99. That is higher than the similarity between the sentence and
its own English translation: 0.82 for Tigrinya and 0.90 for Arabic.

Main result: fine-tuning multilingual-E5 to tell original sentences from such altered
sentences raises its accuracy on the test set from 83.8% to between 87.5% and 88.8%. Control
models, which are fine-tuned on the same sentences without the altered ones, gain part of
this improvement, and the gain clearly exceeds the control only when the training data is
Arabic.

## Method

A *flipped sentence*, or *flip*, is a copy of a sentence with one small edit that changes
its meaning: a negation, an antonym or a different number. The test set has 185 Tigrinya and
194 Arabic flips of sentences from FLORES-200, each written or checked by a native speaker.

A model is tested with *triplets*. It receives a query, which is the same sentence in
another language, and two candidates: the original sentence and its flip. The answer is
correct when the model rates the original as more similar to the query than the flip. Chance
level is 50%.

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

multilingual-E5 is then fine-tuned with a contrastive objective. In four conditions, the
negative for each training sentence is its flip. In three control conditions, it is a random
sentence of the same language. Every condition is trained with three seeds, on sentences
that do not occur in the test set. The details are in [Method and data](docs/method.md).

## Results

Triplet accuracy over all 758 test triplets. Fine-tuned conditions are means over three
seeds.

| Model | Triplet accuracy |
| --- | ---: |
| LaBSE, not fine-tuned | 73.7% |
| multilingual-E5, not fine-tuned (baseline) | 83.8% |
| multilingual-E5, fine-tuned with random negatives (three control conditions) | 85.2% to 87.1% |
| multilingual-E5, fine-tuned with flipped negatives (four conditions) | 87.5% to 88.8% |

<img src="results/runs_differences.png" width="680" alt="Paired differences in triplet accuracy over all test triplets, with 95% intervals">

Differences are in percentage points, with 95% intervals in square brackets.

- **RQ1. How often do pretrained models rate the flip as closer to the query than the
  original?** multilingual-E5 answers 83.8% of the triplets correctly and LaBSE 73.7%.
  multilingual-E5 reaches 93.3% with an English query and Arabic candidates, and 78.9% to
  81.6% in the three directions that involve Tigrinya. Antonym flips are the hardest edit
  type (69.7%).
- **RQ2. Do flipped negatives help beyond fine-tuning with random negatives?** Clearly only
  with Arabic training data, where they exceed their control by +3.6 [+1.0, +6.2]. With both
  languages (+1.9 [−0.1, +4.0]) and with Tigrinya training data (+0.4 [−1.5, +2.2]), the
  interval includes zero.
- **RQ3. Does the improvement transfer between the two languages?** The results are
  consistent with transfer from Arabic to Tigrinya but do not establish it. Arabic flipped
  negatives raise accuracy on Tigrinya candidates by +5.1 [+0.6, +9.5] over the baseline and
  by +4.2 [−0.5, +9.1] over the Arabic control. In the other direction, Tigrinya flipped
  negatives gain about as much as their control (+0.3 [−1.5, +2.0]).
- **RQ4. Does the model learn the change in meaning, or only negation words?** Not resolved.
  Training on negation flips alone raises accuracy on negation flips to 98.4%, but on
  antonym flips no condition with flipped negatives exceeds its control by a margin that
  excludes zero.
- **Side effect.** Models trained with flipped negatives are worse at translation retrieval
  than their controls: Tigrinya → English top-1 accuracy is between 87.1% and 95.5% with
  flipped negatives and between 97.7% and 99.1% in the controls (baseline 88.7%).

All tables, charts and the error analysis are in [Results](docs/results.md).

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

Scoring the models and fine-tuning are described in [Usage](docs/usage.md). Fine-tuning
requires a GPU with CUDA.

## Documentation

| Document | Contents |
| --- | --- |
| [Results](docs/results.md) | Every result by research question, with tables, charts, the error analysis and all limitations |
| [Method and data](docs/method.md) | Task, test set, training data, models, fine-tuning and statistics; how to extend the test set |
| [Usage](docs/usage.md) | Installation, the commands for every step, reproducibility and the list of files |
| [`results/summary.md`](results/summary.md) | Generated tables for every condition, direction and edit type |
| [`results/error_examples.md`](results/error_examples.md) | Test triplets grouped by the effect of fine-tuning |

## Repository structure

```
assets/     README banner image
data/       flipped test sentences (test/) and training flips (train/)
docs/       results, method and data, usage
drafts/     answers of the language model from which the training flips were built
prompts/    prompts used to draft flips, and logs of the API calls
results/    result files of every run, summary tables and charts
scripts/    data preparation, fine-tuning, evaluation and analysis
```

Every file is listed in [Usage](docs/usage.md#repository-structure).

## Limitations

- The test set is small (185 Tigrinya and 194 Arabic flips). The intervals are wide and are
  not adjusted for the number of comparisons.
- 155 of the 185 Tigrinya and 45 of the 194 Arabic test flips were drafted by the same
  language model as the training flips, and then checked by a native speaker.
- The control models are trained with random negatives, which are much easier than flipped
  negatives, and each condition has three seeds.
- Only multilingual-E5 (base) was fine-tuned, and all sentences come from FLORES-200.

The full list is in [Results](docs/results.md#limitations).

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
- Michail, A., Psychias, S., Wastl, M., Clematide, S., Sennrich, R., and Opitz, J. (2026).
  ALEE: Any-Language Evaluation of Embeddings via English-Centric Minimal Pairs. Proceedings
  of EMNLP 2026. https://github.com/Andrian0s/any-lang-embed-eval (English minimal pairs for
  embedding evaluation)
