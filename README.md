# Opposite Meaning: Testing and Fixing Sentence Embeddings in Tigrinya and Arabic

## The project in one paragraph

Multilingual embedding models often rate two sentences as nearly identical even when one
small change, such as adding "not", reverses the meaning. We measure how often this
happens in Tigrinya and Arabic, fine-tune a model to correct it, and test whether a
correction learned in one language transfers to the other.

## How it works

1. **Test set.** FLORES-200 sentences with their human Arabic and Tigrinya translations.
   For each one we write a "flipped" version that changes one word or number
   (negation, antonym or number), so it looks almost the same but means something different.
2. **Test.** A model sees a query and two candidates: the true sentence and the flipped one.
   It passes if it scores the true sentence as closer to the query (cosine similarity).
   The score is triplet accuracy: the share of questions passed. Guessing gets 50%.
3. **Models.** LaBSE and multilingual-E5, as they are. Arabic is one of their training
   languages. Tigrinya is not.
4. **Fix.** Fine-tune one model with contrastive learning, using flipped sentences as hard
   negatives. Four versions: Arabic only, Tigrinya only, both, and a control without flipped sentences.
5. **Transfer.** Does training on Arabic also improve the Tigrinya score, and the reverse?

## First results

These come from the first 30 test sentences per language, so they are rough: each number
could move by about 15 points in either direction.

Triplet accuracy, by query language → language of the two candidates:

| Direction | LaBSE | multilingual-E5 |
| --- | --- | --- |
| English → Tigrinya | 70% | 70% |
| Arabic → Tigrinya | 67% | 67% |
| English → Arabic | 87% | 93% |
| Tigrinya → Arabic | 67% | 77% |

![Triplet accuracy by direction](results/baseline_accuracy.png)

- The models notice a flip in Arabic far more often than in Tigrinya.
- Antonyms cause most of the mistakes in both languages. Negation is easier.
- Both models can read Tigrinya to some degree. Asked to find the English translation of a
  Tigrinya sentence among 1,012 candidates, LaBSE is right 79% of the time and
  multilingual-E5 89%. For Arabic both are right every time.

## Status

| Step | Status |
| --- | --- |
| Proposal | Submitted |
| Test set, first 30 sentences | Done: Tigrinya, Arabic |
| Test set, up to 150 sentences per language | To do |
| Step 1: test LaBSE and multilingual-E5 | Done on the first 30 sentences |
| Training flips | Not started |
| Fine-tuning and transfer | Not started |
| Slides, video, process document | Not started |

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The first run downloads the two models from Hugging Face (about 3 GB in total).

## How to run

Run every command from the project folder.

```bash
python scripts/download_flores.py      # once: downloads FLORES-200 into data/flores/
python scripts/sanity_retrieval.py     # can each model read each language at all?
python scripts/check_flips.py          # checks the hand-written flips
python scripts/baseline_triplets.py    # Step 1: triplet accuracy for both models
python scripts/plot_baseline.py        # chart for the slides
```

Every result file records the model, seed, settings and library versions.

## Adding flipped sentences

`data/test/flips_tir_Ethi.csv` and `data/test/flips_arb_Arab.csv` list the same 200 test
sentences in the same order. To add a flip, fill in two cells of a row:

- `flipped`: the whole sentence with one word or number changed.
- `edit_type`: `negation`, `antonym` or `number`.

Rows with an empty `flipped` cell are ignored. Do not change the other columns.

Then check the file:

```bash
python scripts/check_flips.py --html-dir review
```

It confirms that the original sentences are unchanged, every flip has an allowed edit type
and differs from the original, and lists rows where more than one word differs. The HTML
page in `review/` highlights each change for a native speaker to read.

## Folder layout

```
README.md
requirements.txt
data/
  test/                 the flipped sentences we wrote, one CSV per language
  flores/               FLORES-200 sentences (downloaded, not in git)
scripts/
  common.py             shared settings and helpers
  download_flores.py    downloads FLORES-200
  make_flip_templates.py  created the two CSVs in data/test/
  check_flips.py        checks the flips and writes a review page
  sanity_retrieval.py   translation matching test
  baseline_triplets.py  Step 1: triplet accuracy
  plot_baseline.py      chart of the Step 1 results
results/
  sanity_retrieval.json
  baseline_triplets.json       accuracy per model and direction
  baseline_per_question.csv    one row per question; correct = False marks a fooled model
  baseline_accuracy.png
```

## Data note

The files in `data/test/` contain FLORES-200 sentences (licence: CC BY-SA 4.0). This
repository is private, which keeps the test sentences away from web crawlers. Keep it
private, or remove `data/test/` before making it public.

## References

- FLORES-200: https://github.com/facebookresearch/flores
- ALEE (EMNLP 2026), English minimal pairs for embedding evaluation: https://github.com/Andrian0s/any-lang-embed-eval
