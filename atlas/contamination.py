"""Check each MMLU question against OLMo-2's actual training text.

Uses the public infini-gram API (exact n-gram counts over a suffix array of
the corpus). Index: v4_olmo-2-1124-13b-instruct_llama, which covers the
pretraining mix, the Dolmino mid-training mix and post-training data. The
1B base model saw a subset of that, so this over-flags rather than
under-flags: a question counts as "seen" if any check window appears even
once.

Windows: up to two runs of WINDOW words (start and end of the question
stem). Stems shorter than MIN_WORDS are too generic to test ("Which of the
following is true?") and are marked uncheckable, not clean.

    python -m atlas.contamination      # resumable; writes data/contamination.jsonl
"""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from .data import load_mmlu

API = "https://api.infini-gram.io/"
INDEX = "v4_olmo-2-1124-13b-instruct_llama"
WINDOW = 20
MIN_WORDS = 12
# 8 workers got throttled; 2 workers at 0.25 s got this machine blocked
# ('Forbidden') for over a day after ~5k questions. Default is now one
# worker at 2 s, and the run stops at the first 'Forbidden' instead of
# retrying into the limiter. Resumable: rerun to continue.
WORKERS = int(os.environ.get("IG_WORKERS", 1))
PAUSE = float(os.environ.get("IG_PAUSE", 2.0))
OUT = Path("data/contamination.jsonl")


class Blocked(Exception):
    pass


def windows(stem: str) -> list[str]:
    w = stem.split()
    if len(w) < MIN_WORDS:
        return []
    if len(w) <= WINDOW:
        return [" ".join(w)]
    return [" ".join(w[:WINDOW]), " ".join(w[-WINDOW:])]


def count(text: str) -> int:
    for attempt in range(8):
        try:
            r = requests.post(API, json={"index": INDEX, "query_type": "count", "query": text}, timeout=60)
            j = r.json()
            if "count" in j:
                time.sleep(PAUSE)
                return int(j["count"])
            if j.get("message") == "Forbidden":  # API's rate limiter: stop the run
                raise Blocked()
            raise RuntimeError(j)
        except Blocked:
            raise
        except Exception:
            time.sleep(min(2**attempt, 30))
    raise RuntimeError(f"infini-gram failed for: {text[:80]}")


def check(q) -> dict:
    ws = windows(q.question)
    try:
        counts = [count(w) for w in ws]
    except RuntimeError:
        return {"qid": q.qid, "status": "error", "counts": []}
    status = "uncheckable" if not ws else ("seen" if any(c > 0 for c in counts) else "clean")
    return {"qid": q.qid, "status": status, "counts": counts}


def load_status() -> dict[int, str]:
    if not OUT.exists():
        return {}
    # last record wins; errors are dropped so the next run retries them
    st = {r["qid"]: r["status"] for r in map(json.loads, OUT.open())}
    return {k: v for k, v in st.items() if v != "error"}


def main():
    OUT.parent.mkdir(exist_ok=True)
    done = set(load_status())
    todo = [q for q in load_mmlu() if q.qid not in done]
    print(f"{len(done)} done, {len(todo)} to check")
    with OUT.open("a") as f, ThreadPoolExecutor(WORKERS) as pool:
        try:
            for i, rec in enumerate(pool.map(check, todo)):
                f.write(json.dumps(rec) + "\n")
                if i % 100 == 0:
                    f.flush()
                    print(i, time.strftime("%H:%M"), flush=True)
        except Blocked:
            print("blocked by the API ('Forbidden'): stopped; rerun later to resume", flush=True)
    st = load_status()
    from collections import Counter
    print(Counter(st.values()))


if __name__ == "__main__":
    main()
