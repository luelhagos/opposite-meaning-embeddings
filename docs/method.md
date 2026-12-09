# Method and data

[README](../README.md) · [Results](results.md) · **Method and data** ·
[Usage](usage.md)

[Task](#task) · [Pipeline](#pipeline) · [Data](#data) ·
[Extending the test set](#extending-the-test-set)

This document describes the task, the pipeline and the data, and explains how to add
sentences to the test set. The results are in [Results](results.md) and the commands in
[Usage](usage.md).

## Task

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

## Pipeline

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
samples and the verdicts are kept in [`data/train/review/`](../data/train/review).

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
   Gemini API (see [Training data](usage.md#training-data) for the key) and records every call in
   `prompts/test_flips/api_log.jsonl`.
3. `import_flip_drafts.py` writes `drafts/flips_<lang>.csv`. Existing flips are not changed,
   and drafts are marked `draft` in the `notes` column.
4. A native speaker reads every draft on the review page and corrects or clears rows in
   `drafts/flips_<lang>.csv`.
5. `promote_flip_drafts.py` validates the reviewed file, writes it to `data/test/` and marks
   the new rows `model draft, reviewed` in the `notes` column.
