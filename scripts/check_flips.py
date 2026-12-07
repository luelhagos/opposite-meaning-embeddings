"""Validate the flipped test sentences.

Usage:
    python scripts/check_flips.py
    python scripts/check_flips.py --lang arb_Arab --html-dir review

Reads data/test/flips_<lang>.csv and checks every filled-in row:

  1. The id is a FLORES devtest sentence and `original` is unchanged.
  2. `flipped` differs from `original`.
  3. `edit_type` is one of: negation, antonym, number.
  4. No hidden characters (direction marks, zero-width spaces) and no stray spaces.
  5. Rows where more than one word differs are listed for a human to check.

With --html-dir it also writes review_<lang>.html, a page that highlights each
change so a native speaker can read through the flips quickly. Add --drafts-only
to show only the rows marked "draft" in the notes column.
"""

import argparse
import difflib
import html
import sys
from collections import Counter
from pathlib import Path

from common import LANGS, TEST_DIR, load_flores, read_flips

HIDDEN = set("‎‏‪‫‬‭‮﻿ ​‌‍")
RTL_LANGS = {"arb_Arab"}


def word_diff(a, b):
    """Return (removed words, added words, original as HTML, flipped as HTML)."""
    ta, tb = a.split(), b.split()
    removed, added, a_html, b_html = [], [], [], []
    matcher = difflib.SequenceMatcher(a=ta, b=tb, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            a_html += [html.escape(t) for t in ta[i1:i2]]
            b_html += [html.escape(t) for t in tb[j1:j2]]
        else:
            removed += ta[i1:i2]
            added += tb[j1:j2]
            a_html += [f"<mark class='old'>{html.escape(t)}</mark>" for t in ta[i1:i2]]
            b_html += [f"<mark class='new'>{html.escape(t)}</mark>" for t in tb[j1:j2]]
    return removed, added, " ".join(a_html), " ".join(b_html)


def extra_checks(flips):
    """Checks beyond the basic ones in read_flips. Returns (problems, rows to review by eye)."""
    problems, to_review = [], []
    for f in flips:
        where = f"line {f['line']} ({f['id']})"
        raw, original = f["flipped_raw"], f["original"]
        if any(c in HIDDEN and c not in original for c in raw):
            problems.append(f"{where}: flipped contains a hidden character")
        if raw != raw.strip() or ("  " in raw and "  " not in original):
            problems.append(f"{where}: flipped has extra spaces")
        removed, added, _, _ = word_diff(original, f["flipped"])
        if max(len(removed), len(added)) > 1:
            to_review.append(
                f"{where}: {' '.join(removed) or '(nothing)'} -> {' '.join(added) or '(nothing)'}"
            )
    return problems, to_review


def write_html(lang, flips, problems, path):
    direction = "rtl" if lang in RTL_LANGS else "ltr"
    cards = []
    for f in flips:
        _, _, o_html, f_html = word_diff(f["original"], f["flipped"])
        note = f"<p class='small'>Note: {html.escape(f['notes'])}</p>" if f["notes"] else ""
        cards.append(f"""<section class="card">
  <div class="top"><span>{html.escape(f['id'])} · line {f['line']}</span><span class="type">{html.escape(f['edit_type'])}</span></div>
  <p class="small">{html.escape(f['english'])}</p>
  <p class="label">Original</p><p class="text" dir="{direction}">{o_html}</p>
  <p class="label">Flipped</p><p class="text" dir="{direction}">{f_html}</p>
  {note}
  <p class="small q">Natural? · Only the highlighted part changed? · Meaning really different?</p>
</section>""")
    status = "All automatic checks passed." if not problems else "<br>".join(map(html.escape, problems))
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Flips review: {lang}</title>
<style>
:root {{ --bg:#F6F3EC; --card:#FDFCF9; --ink:#17202E; --body:#4A5263; --line:#DCD5C7; --old:#F6D5C3; --new:#CFE0F3; --accent:#2F6FB2; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#14181F; --card:#1E2430; --ink:#EEF1F5; --body:#B9C2CF; --line:#34415A; --old:#6B3A22; --new:#24426B; --accent:#8DB8E8; }} }}
body {{ margin:0; background:var(--bg); color:var(--body); font:16px/1.5 system-ui, sans-serif; }}
main {{ max-width:760px; margin:0 auto; padding:20px 16px 48px; }}
h1 {{ color:var(--ink); font-size:24px; }}
.status, .card {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:14px; margin:12px 0; color:var(--ink); }}
.top {{ display:flex; justify-content:space-between; font-weight:600; }}
.type {{ color:var(--accent); }}
.small, .label {{ font-size:14px; margin:6px 0; color:var(--body); }}
.label {{ font-weight:600; color:var(--ink); margin-bottom:0; }}
.text {{ font-size:20px; line-height:1.9; margin:2px 0 8px; color:var(--ink); }}
mark {{ color:var(--ink); padding:1px 3px; border-radius:4px; }}
mark.old {{ background:var(--old); }} mark.new {{ background:var(--new); }}
.q {{ border-top:1px solid var(--line); padding-top:8px; }}
</style></head><body><main>
<h1>Flips review: {lang}, {len(flips)} rows</h1>
<p class="status">{status}</p>
<p class="small"><mark class="old">orange</mark> = removed from the original · <mark class="new">blue</mark> = added</p>
{''.join(cards)}
</main></body></html>"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lang", nargs="+", default=LANGS, choices=LANGS)
    parser.add_argument("--flips-dir", type=Path, default=TEST_DIR)
    parser.add_argument("--html-dir", type=Path, help="write review_<lang>.html into this folder")
    parser.add_argument(
        "--drafts-only", action="store_true", help="show only rows marked draft on the review page"
    )
    args = parser.parse_args()

    flores = {row["id"]: row for row in load_flores("devtest")}
    failed = False
    edit_types = {}
    for lang in args.lang:
        path = args.flips_dir / f"flips_{lang}.csv"
        if not path.exists():
            sys.exit(f"{path} not found. Run: python scripts/make_flip_templates.py")
        flips, problems = read_flips(path, lang, flores)
        more_problems, to_review = extra_checks(flips)
        problems += more_problems

        counts = dict(Counter(f["edit_type"] for f in flips))
        print(f"{lang}: {len(flips)} flipped sentences | edit types: {counts}")
        print("  Problems:" if problems else "  All automatic checks passed.")
        for p in problems:
            print("    -", p)
        if to_review:
            print("  More than one word differs (check by eye; often a negation word split off):")
            for r in to_review:
                print("    -", r)
        if args.html_dir:
            out = args.html_dir / f"review_{lang}.html"
            shown = [f for f in flips if f["notes"].startswith("draft")] if args.drafts_only else flips
            write_html(lang, shown, problems, out)
            print("  Review page:", out)
        failed = failed or bool(problems)
        edit_types[lang] = {f["id"]: f["edit_type"] for f in flips}
    if len(edit_types) == 2:
        first, second = edit_types.values()
        shared = sorted(set(first) & set(second))
        different = sum(first[i] != second[i] for i in shared)
        print(
            f"Both languages: {len(set(first) | set(second))} sentences have a flip in at least one language, "
            f"{len(shared)} in both; {different} of these have a different edit type in the two languages."
        )
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
