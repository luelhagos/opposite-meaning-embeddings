# Training flips: sample review

`data/train/` holds about 2,200 training flips per language. They were drafted by a
language model (`gemini-4-neon`) and filtered automatically, but they have not been read
one by one. To estimate how many are wrong, a native speaker reads a random sample of 50
per language.

| File | Content |
| --- | --- |
| `train_sample_tir_Ethi.html` | 50 random Tigrinya training flips |
| `train_sample_arb_Arab.html` | 50 random Arabic training flips |

## Review

1. Open the page for your language in a browser. Each card is numbered ("line 1" to
   "line 50").
2. A flip counts as wrong if any of these holds:
   - the flipped sentence is not natural;
   - more than the highlighted part changed;
   - the meaning did not change.
3. Report the numbers of the wrong cards, with a few words on what is wrong. An empty list
   is a valid result.

The share of wrong flips in the sample is recorded as the estimated error rate of the
training data. The training files themselves are not corrected sentence by sentence.

The samples can be drawn again with:

```bash
python scripts/build_train_flips.py --sample 50
```
