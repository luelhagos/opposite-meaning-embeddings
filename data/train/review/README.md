# Review of the training flips

The training flips in `data/train/` were not read one by one. To estimate their error rate, a
native speaker of each language read a random sample of 50 flips, drawn with seed 0 by
`python scripts/build_train_flips.py --sample 50`. A flip was judged wrong if the flipped
sentence was unnatural, if more than the marked part had changed, or if the meaning had not
changed.

| File | Flips judged wrong | Details |
| --- | --- | --- |
| `train_sample_tir_Ethi.html` | 0 of 50 | A few flips replace a two-word expression as one unit; these were accepted. |
| `train_sample_arb_Arab.html` | 2 of 50 | Line 40 (`dev-0591`, antonym) and line 42 (`dev-0577`, number) are unnatural Arabic. Lines 14, 30, 46 and 49 are slightly awkward but were accepted, because the meaning changes. |

The training files were not changed after the review.
