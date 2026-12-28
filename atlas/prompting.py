"""The one prompt format used everywhere.

Zero-shot OLMo-2-1B answers "C" 60% of the time (36.8% accuracy on a
400-question sample). A fixed 3-shot prefix (same three MMLU *dev*
questions in front of every test question, chosen once with seed 1) fixes
the letter bias and gives 45.0%. Subtracting per-letter mean logits instead
only reached 40.7%.

The prefix is identical for every question, so it carries no information
about which question is being asked. Its subjects (econometrics, college
chemistry, microeconomics) are noted in the README as a possible small bias.
"""
from __future__ import annotations

import random
from functools import lru_cache

from .data import LETTERS, load_mmlu


@lru_cache
def prefix() -> str:
    dev = load_mmlu("dev")
    random.seed(1)
    shots = random.sample(dev, 3)
    return "\n\n".join(q.prompt + " " + LETTERS[q.answer] for q in shots) + "\n\n"


def prompt(q) -> str:
    return prefix() + q.prompt
