"""Send the flip-drafting prompts to the Gemini API and save the answers.

Usage:
    python scripts/request_flip_drafts.py --dry-run
    python scripts/request_flip_drafts.py --lang tir_Ethi --limit 1
    python scripts/request_flip_drafts.py
    python scripts/request_flip_drafts.py --prompts-dir prompts/train_flips --out-dir drafts/train_answers --shard 1/4

Sends each prompt file in prompts/test_flips/ to the model and saves the answer
as drafts/answers/<prompt name>.json, ready for scripts/import_flip_drafts.py.
A prompt whose answer already exists, in drafts/answers/ or drafts/answers/done/,
is skipped, so the script can be run again after a failure.

An answer is saved only if it is complete: valid JSON with one item for every
edit requested in the prompt.

With --shard K/N the script handles only every N-th prompt file, starting at the
K-th. Running N copies with K = 1..N sends the prompts in parallel.

The API key is read from the environment variable GEMINI_API_KEY, or from a
.env file in the repository root. It is never printed or written to a file.

Every call is recorded in <prompts dir>/api_log.jsonl: time, model, settings,
prompt file, outcome and token counts.
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from common import LANGS, ROOT, repo_path

API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
DEFAULT_MODEL = "gemini-4-neon"
RETRY_STATUS = {429, 500, 503}
RETRY_WAITS = [20, 60, 120]


def read_api_key():
    """Return GEMINI_API_KEY from the environment or from .env, or None."""
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    env_file = ROOT / ".env"
    if not key and env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            name, _, value = line.strip().partition("=")
            if name.strip() == "GEMINI_API_KEY":
                key = value.strip().strip("'\"")
    return key or None


def requested_edits(prompt):
    """The (sentence id, edit type) pairs requested in the Input section of a prompt."""
    items = json.loads(prompt[prompt.index("Input\n") + len("Input\n") :])
    return [(item["id"], t) for item in items for t in item.get("edit_types") or [item["edit_type"]]]


def parse_answer(text, expected):
    """Return (items, problem). `problem` is None when the answer is complete."""
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end <= start:
        return None, "no JSON array in the answer"
    try:
        items = json.loads(text[start : end + 1])
    except json.JSONDecodeError as error:
        return None, f"the JSON is not valid ({error})"
    got = [
        (str(item.get("id", "")), str(item.get("edit_type", "")).strip().lower())
        for item in items
        if isinstance(item, dict)
    ]
    if sorted(got) != sorted(expected):
        return None, f"{len(got)} items returned for {len(expected)} requested edits, or they differ"
    return items, None


def call_model(model, prompt, key, temperature, timeout):
    """One generateContent call. Returns the decoded JSON response."""
    body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}]}
    if temperature is not None:
        body["generationConfig"] = {"temperature": temperature}
    request = urllib.request.Request(
        API_URL.format(model=model),
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": key},
        method="POST",
    )
    for wait in RETRY_WAITS + [None]:
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            try:
                detail = json.loads(detail)["error"]["message"]
            except (ValueError, KeyError, TypeError):
                detail = detail[:300]
            if error.code in RETRY_STATUS and wait is not None:
                print(f"    HTTP {error.code}, retrying in {wait} s")
                time.sleep(wait)
                continue
            sys.exit(f"The API returned HTTP {error.code}: {detail}")
        except (urllib.error.URLError, TimeoutError) as error:
            if wait is not None:
                print(f"    connection problem ({error}), retrying in {wait} s")
                time.sleep(wait)
                continue
            sys.exit(f"Could not reach the API: {error}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--lang", nargs="+", default=LANGS, choices=LANGS)
    parser.add_argument("--limit", type=int, help="send at most this many prompts")
    parser.add_argument("--shard", default="1/1", help="K/N: handle every N-th prompt, starting at the K-th")
    parser.add_argument("--temperature", type=float, help="default: the model's own default")
    parser.add_argument("--timeout", type=int, default=900, help="seconds to wait for one answer")
    parser.add_argument("--prompts-dir", type=Path, default=ROOT / "prompts" / "test_flips")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "drafts" / "answers")
    parser.add_argument("--dry-run", action="store_true", help="list what would be sent; no calls")
    args = parser.parse_args()

    prompts = sorted(
        p for p in args.prompts_dir.glob("*.txt") if any(p.name.startswith(lang) for lang in args.lang)
    )
    shard, shards = (int(part) for part in args.shard.split("/"))
    if not 1 <= shard <= shards:
        sys.exit("--shard must be K/N with 1 <= K <= N")
    prompts = [p for index, p in enumerate(prompts) if index % shards == shard - 1]
    pending = [
        p
        for p in prompts
        if not (args.out_dir / f"{p.stem}.json").exists()
        and not (args.out_dir / "done" / f"{p.stem}.json").exists()
    ]
    print(f"{len(prompts)} prompt files, {len(prompts) - len(pending)} already answered")
    if args.limit is not None:
        pending = pending[: args.limit]

    key = read_api_key()
    if args.dry_run:
        print(f"model: {args.model} | API key found: {'yes' if key else 'no'}")
        for p in pending:
            text = p.read_text(encoding="utf-8")
            print(f"  would send {p.name}: {len(requested_edits(text))} edits, {len(text)} characters")
        return
    if not pending:
        return
    if not key:
        sys.exit("GEMINI_API_KEY is not set. Put GEMINI_API_KEY=... in a .env file in the repository root.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.prompts_dir / "api_log.jsonl"
    failed = 0
    for p in pending:
        prompt = p.read_text(encoding="utf-8")
        expected = requested_edits(prompt)
        print(f"{p.name}: requesting {len(expected)} edits from {args.model}")
        started = time.time()
        response = call_model(args.model, prompt, key, args.temperature, args.timeout)

        candidate = (response.get("candidates") or [{}])[0]
        parts = candidate.get("content", {}).get("parts", [])
        text = "".join(part.get("text", "") for part in parts if not part.get("thought"))
        finish = candidate.get("finishReason", "unknown")
        items, problem = parse_answer(text, expected)
        if finish != "STOP" and problem is None:
            problem = f"the answer stopped early (finish reason {finish})"

        usage = response.get("usageMetadata", {})
        record = {
            "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model": args.model,
            "model_version": response.get("modelVersion"),
            "temperature": args.temperature if args.temperature is not None else "model default",
            "prompt_file": repo_path(p),
            "sentences": len({sentence_id for sentence_id, _ in expected}),
            "edits": len(expected),
            "seconds": round(time.time() - started, 1),
            "finish_reason": finish,
            "saved": problem is None,
            "problem": problem,
            "tokens": {
                "prompt": usage.get("promptTokenCount"),
                "answer": usage.get("candidatesTokenCount"),
                "thinking": usage.get("thoughtsTokenCount"),
                "total": usage.get("totalTokenCount"),
            },
        }
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        if problem:
            failed += 1
            print(f"    not saved: {problem}")
        else:
            out_path = args.out_dir / f"{p.stem}.json"
            out_path.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
            declined = sum(1 for item in items if not str(item.get("flipped", "")).strip())
            print(f"    saved {out_path.name}: {len(items) - declined} drafts, {declined} declined")
        print(f"    tokens: {record['tokens']} | {record['seconds']} s")

    print(f"Log: {log_path}")
    if failed:
        sys.exit(f"{failed} prompts were not answered completely. Run the script again to retry them.")
    print("Next: python scripts/import_flip_drafts.py")


if __name__ == "__main__":
    main()
