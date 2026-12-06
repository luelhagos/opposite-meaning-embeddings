# Drafts awaiting review

This folder holds flipped sentences that were drafted by a language model
(`gemini-4-neon`) and have not yet been reviewed by a native speaker. They are not part of
the test set, and the evaluation scripts do not read this folder.

| File | Content |
| --- | --- |
| `flips_arb_Arab.csv` | 159 Arabic drafts, marked `draft` in the `notes` column, together with the 30 reviewed flips |
| `review_arb_Arab.html` | the 159 drafts, with each change highlighted |

## Review

1. Open `review_arb_Arab.html` in a browser. Each card shows the line number of its row in
   the CSV file.
2. For each draft, check three things:
   - the flipped sentence is natural Arabic;
   - only the highlighted part changed;
   - the meaning differs from the original.
3. Where a draft fails, edit its row in `flips_arb_Arab.csv`:
   - correct the sentence in the `flipped` cell, or
   - clear the `flipped` cell to drop the sentence.

   If only the label is wrong, correct `edit_type`. Leave the other columns and the 30
   reviewed rows unchanged, and save the file as CSV (UTF-8).
4. Commit and push the corrected file.

## Edit types

- `negation`: a negative word was added or removed (لا، لم، لن، ليس، غير، عدم، ما).
- `antonym`: a word was replaced by its opposite. Swaps of quantity words, such as
  "many" to "few", belong here.
- `number`: a number or a unit was changed.

## Notes on the Arabic drafts

- Negation with لم also changes the form of the verb, for example أكد to لم يؤكد. This is
  expected.
- Rows with an unusual change, worth reading first:
  - 158: the model changed the gender of the new adjective.
  - 44 and 120: the number is changed through the dual form.
  - 45 and 88: "one" was changed to "second".
  - 164 and 193: "most" was changed to "half", and "one" to "most".
  - 106: "there" was changed to "here".
- Rows 49, 125 and 188 were relabelled from `number` to `antonym` because a quantity word
  was swapped, not a number.
- The model declined 11 sentences. Their `flipped` cell is empty and can stay empty.

## After the review

The page can be rebuilt and the file validated at any time. This needs the FLORES data,
which `python scripts/download_flores.py` downloads once.

```bash
python scripts/check_flips.py --flips-dir pending_review --html-dir pending_review --lang arb_Arab --drafts-only
```

When the review is complete, the drafts are moved into the test set and this folder is
removed:

```bash
python scripts/promote_flip_drafts.py --lang arb_Arab --drafts-dir pending_review
```
