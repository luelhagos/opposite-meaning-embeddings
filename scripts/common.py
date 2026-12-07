"""Shared helpers: paths, model list, data loading, encoding, result files."""

import csv
import json
import platform
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FLORES_DIR = ROOT / "data" / "flores"
TEST_DIR = ROOT / "data" / "test"
RESULTS_DIR = ROOT / "results"

ENGLISH = "eng_Latn"
LANGS = ["tir_Ethi", "arb_Arab"]
EDIT_TYPES = ["negation", "antonym", "number"]

# The first 30 rows of each test file were written by a native speaker. All later
# flips were drafted with a language model and checked by a native speaker.
HAND_WRITTEN_ROWS = 30
SOURCES = ["hand-written", "model draft"]

# multilingual-e5 expects a "query: " prefix on every input.
MODELS = {
    "labse": {"name": "sentence-transformers/LaBSE", "prefix": ""},
    "e5": {"name": "intfloat/multilingual-e5-base", "prefix": "query: "},
}


def set_seed(seed):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device():
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def load_flores(split, flores_dir=FLORES_DIR):
    """Return the rows of one split: dicts with id, eng_Latn, arb_Arab, tir_Ethi."""
    path = Path(flores_dir) / f"{split}.jsonl"
    if not path.exists():
        sys.exit(f"{path} not found. Run: python scripts/download_flores.py")
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def read_flips(path, lang, flores):
    """Read one flips file. Returns (filled-in rows, list of problems found).

    Rows whose `flipped` cell is empty are skipped. `flores` maps a devtest id
    to its FLORES row, and is the reference for the original sentence.
    """
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    flips, problems = [], []
    for line, row in enumerate(rows, start=2):
        flipped = (row.get("flipped") or "").strip()
        if not flipped:
            continue
        row_id = (row.get("id") or "").strip()
        original = (row.get("original") or "").strip()
        edit_type = (row.get("edit_type") or "").strip().lower()
        source = flores.get(row_id)
        if source is None:
            problems.append(f"line {line}: id '{row_id}' is not a devtest sentence")
            continue
        if original != source[lang]:
            problems.append(f"line {line} ({row_id}): the original column was changed")
        if flipped == source[lang]:
            problems.append(f"line {line} ({row_id}): flipped is identical to original")
        if edit_type not in EDIT_TYPES:
            problems.append(
                f"line {line} ({row_id}): edit_type '{edit_type}' is not one of {EDIT_TYPES}"
            )
        flips.append(
            {
                "id": row_id,
                "line": line,
                "original": source[lang],
                "english": source[ENGLISH],
                "flipped": flipped,
                "flipped_raw": row.get("flipped") or "",
                "edit_type": edit_type,
                "notes": (row.get("notes") or "").strip(),
                "source": SOURCES[0] if line <= HAND_WRITTEN_ROWS + 1 else SOURCES[1],
            }
        )
    return flips, problems


def load_model(key, device):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODELS[key]["name"], device=device)


def encode(model, key, texts, batch_size):
    """Embed texts with the model's prefix. Rows are unit length, so a dot product is cosine similarity."""
    prefix = MODELS[key]["prefix"]
    return model.encode(
        [prefix + t for t in texts],
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )


def repo_path(path):
    """A path as text, relative to the project folder when it is inside it."""
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def run_info(script, seed, device, settings):
    """Settings logged at the top of every result file."""
    import sentence_transformers
    import torch
    import transformers

    return {
        "script": script,
        "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": seed,
        "device": device,
        "settings": settings,
        "versions": {
            "python": platform.python_version(),
            "sentence_transformers": sentence_transformers.__version__,
            "transformers": transformers.__version__,
            "torch": torch.__version__,
        },
    }


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"Saved {path}")
