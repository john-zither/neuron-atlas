"""Which model is being studied, and where its files go.

Pick the model with the ATLAS_MODEL environment variable (default
olmo2-1b), e.g.  ATLAS_MODEL=qwen2.5-1.5b python -m atlas.attribute answers

OLMo-2 1B is the main model: it gets every MMLU question, and its files
live directly in data/ and runs/. The other models are for the
cross-family comparison: they get the same fixed subset of COMPARE_N
questions (attributing all 14k costs ~5 h per model on a 6 GB GPU), and
their files live in data/<name>/ and runs/<name>/.

All four are base (not instruction-tuned) models of 1-1.7B parameters
from different labs, trained on different data mixes. Llama-3.2-1B and
Gemma-3-1B would fit too but are gated on the Hub.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

MODELS = {
    "olmo2-1b": "allenai/OLMo-2-0425-1B",
    "smollm2-1.7b": "HuggingFaceTB/SmolLM2-1.7B",
    "qwen2.5-1.5b": "Qwen/Qwen2.5-1.5B",
    "falcon3-1b": "tiiuae/Falcon3-1B-Base",
    # dense baselines for pruned experts (same tokenizer as smollm2-1.7b)
    "smollm2-360m": "HuggingFaceTB/SmolLM2-360M",
    "smollm2-135m": "HuggingFaceTB/SmolLM2-135M",
}
DEFAULT = "olmo2-1b"
NAME = os.environ.get("ATLAS_MODEL", DEFAULT)
MODEL_ID = MODELS[NAME]

DATA = Path("data") if NAME == DEFAULT else Path("data") / NAME
RUNS = Path("runs") if NAME == DEFAULT else Path("runs") / NAME

COMPARE_N = 4000


def data_dir(name: str) -> Path:
    return Path("data") if name == DEFAULT else Path("data") / name


def compare_qids(qs) -> list[int]:
    """The fixed comparison subset: the COMPARE_N questions with the lowest
    salted hash of their text. Random with respect to subject, length and
    answer, independent of row order, and the same for every model."""
    def h(q):
        return hashlib.sha1(b"compare:" + q.question.encode()).hexdigest()
    return sorted(q.qid for q in sorted(qs, key=h)[:COMPARE_N])
