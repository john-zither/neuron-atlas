"""MMLU questions, prompt format and the fixed build/held-out split.

The prompt deliberately omits MMLU's usual header ("The following are
multiple choice questions about {subject}"). That header would write the
subject label into the activations, and the point of the project is to let
the model's own neurons decide what groups with what.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

from datasets import load_dataset

LETTERS = ["A", "B", "C", "D"]


@dataclass
class Question:
    qid: int
    subject: str
    question: str
    choices: list[str]
    answer: int  # index into LETTERS

    @property
    def prompt(self) -> str:
        opts = "\n".join(f"{L}. {c}" for L, c in zip(LETTERS, self.choices))
        return f"Question: {self.question.strip()}\n{opts}\nAnswer:"

    def rotated(self, r: int) -> "Question":
        """Same question with the options shifted r places: the option at
        index i moves to index (i + r) % 4. Used to cancel the answer
        letter out of every measurement (see attribute.py)."""
        ch = [self.choices[(j - r) % 4] for j in range(4)]
        return Question(self.qid, self.subject, self.question, ch, (self.answer + r) % 4)

    @property
    def split(self) -> str:
        """'build' (70%) is used to form clusters and pick neuron sets;
        'heldout' (30%) is only ever used to score pruned models.
        Hash-based so it is stable and independent of row order."""
        h = int(hashlib.sha1(self.question.encode()).hexdigest()[:8], 16)
        return "heldout" if h % 10 < 3 else "build"


def load_mmlu(split: str = "test") -> list[Question]:
    ds = load_dataset("cais/mmlu", "all", split=split)
    return [
        Question(i, r["subject"], r["question"], list(r["choices"]), int(r["answer"]))
        for i, r in enumerate(ds)
    ]
