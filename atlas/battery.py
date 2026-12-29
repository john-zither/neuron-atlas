"""A battery of genuinely different tasks, for the claim the MMLU run could
not test well: do different *kinds of work* use different neurons?

MMLU is one task (read a question, pick a letter) with different topics.
Most of what the model does there is the same for every question, and the
neuron sets of different question clusters overlapped 87-99%. Here each
task is a different activity, scored zero-shot as the log-probability of
a real continuation, so there is no shared few-shot prefix and no letter
choice:

  code       HumanEval / MBPP: signature + docstring -> start of the reference solution
  poetry     three lines of a poem -> the next line
  arithmetic "347 + 589 =" -> " 936" (also - and x)
  english    Wikipedia paragraph -> next words
  german     German Wikipedia paragraph -> next words
  facts      Natural Questions: "Q: ...? A:" -> short answer
  mmlu       MMLU question -> text of the correct option (no letters)

The task label is known by construction. It is used as the yardstick
here on purpose: the tasks are defined by what the model has to *do*, not
by a topic label someone put on a question.

Every model gets the same items (data/battery.jsonl). Items are split
70/30 build/held-out by a hash of their text.

    python -m atlas.battery items            # build data/battery.jsonl (once, model-independent)
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

from datasets import load_dataset

ITEMS = Path("data/battery.jsonl")
PER_TASK = 300
MAX_CONTEXT = 700   # characters
MAX_TARGET = 120    # characters
TASKS = ["code", "poetry", "arithmetic", "english", "german", "facts", "mmlu"]


@dataclass
class Item:
    id: int
    task: str
    context: str
    target: str  # starts with the separator (usually a space or newline)

    @property
    def split(self) -> str:
        h = int(hashlib.sha1((self.task + self.context).encode()).hexdigest()[:8], 16)
        return "heldout" if h % 10 < 3 else "build"


def _cut(text: str, n: int) -> str:
    """At most n characters, ending at a word boundary."""
    if len(text) <= n:
        return text
    t = text[:n]
    return t[: t.rfind(" ")] if " " in t[1:] else t


def code():
    out = []
    for r in load_dataset("openai/openai_humaneval", split="test"):
        out.append((r["prompt"], r["canonical_solution"]))
    for r in load_dataset("google-research-datasets/mbpp", "full", split="test"):
        lines = r["code"].replace("\r\n", "\n").split("\n")
        head = next((i for i, l in enumerate(lines) if l.startswith("def ")), None)
        if head is None or head + 1 >= len(lines):
            continue
        ctx = "\n".join(lines[: head + 1]) + f'\n    """{r["text"].strip()}"""\n'
        out.append((ctx, "\n".join(lines[head + 1 :])))
    return [(c[-MAX_CONTEXT:], _cut(t.rstrip(), MAX_TARGET)) for c, t in out if t.strip()]


def poetry():
    out = []
    for r in load_dataset("merve/poetry", split="train"):
        lines = [l.strip() for l in (r["content"] or "").replace("\r", "").split("\n") if l.strip()]
        lines = [l for l in lines if 15 <= len(l) <= 90]
        for i in range(0, len(lines) - 3, 8):  # a few windows per poem, not overlapping
            out.append(("\n".join(lines[i : i + 3]) + "\n", lines[i + 3]))
    return out


def arithmetic():
    rng = random.Random(0)
    out = []
    for _ in range(PER_TASK * 2):
        op = rng.choice("+-x")
        if op == "+":
            a, b = rng.randint(100, 999), rng.randint(100, 999)
            r = a + b
        elif op == "-":
            a, b = rng.randint(100, 999), rng.randint(100, 999)
            a, b = max(a, b), min(a, b)
            r = a - b
        else:
            a, b = rng.randint(11, 99), rng.randint(11, 99)
            r = a * b
        out.append((f"{a} {op.replace('x', '*')} {b} =", f" {r}"))
    return list(dict.fromkeys(out))


def wiki(lang):
    ds = load_dataset("wikimedia/wikipedia", f"20231101.{lang}", split="train", streaming=True)
    out = []
    for r in ds:
        paras = [p.strip() for p in r["text"].split("\n") if len(p.strip()) > 400]
        if paras:
            p = paras[0]
            cut = p.rfind(" ", 0, min(len(p) - 150, MAX_CONTEXT))
            if cut > 200:
                out.append((p[:cut], _cut(p[cut:], MAX_TARGET)))
        if len(out) >= PER_TASK * 4:
            break
    return out


def facts():
    ds = load_dataset("google-research-datasets/nq_open", split="validation")
    return [(f"Q: {r['question'].strip()}?\nA:", " " + r["answer"][0]) for r in ds]


def mmlu():
    from .data import load_mmlu
    return [(f"Question: {q.question.strip()}\nAnswer:", " " + _cut(q.choices[q.answer].strip(), MAX_TARGET))
            for q in load_mmlu() if q.choices[q.answer].strip()]


def build_items():
    rng = random.Random(1)
    items = []
    makers = {"code": code, "poetry": poetry, "arithmetic": arithmetic,
              "english": lambda: wiki("en"), "german": lambda: wiki("de"), "facts": facts, "mmlu": mmlu}
    for task in TASKS:
        pool = [(c, t) for c, t in makers[task]() if c.strip() and t.strip()]
        rng.shuffle(pool)
        for c, t in pool[:PER_TASK]:
            items.append(Item(len(items), task, c, t))
        print(f"{task}: {min(len(pool), PER_TASK)} items (pool {len(pool)})", flush=True)
    ITEMS.parent.mkdir(exist_ok=True)
    with ITEMS.open("w") as f:
        for it in items:
            f.write(json.dumps(asdict(it), ensure_ascii=False) + "\n")


def load_items() -> list[Item]:
    return [Item(**json.loads(l)) for l in ITEMS.open()]


if __name__ == "__main__":
    import sys
    {"items": build_items}[sys.argv[1]]()
