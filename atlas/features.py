"""Turn raw attributions into question vectors for clustering.

Steps:
1. Eligible questions: attributed, and not found in the training data.
2. Each question's 131k-dim attribution vector is L2-normalised, so a
   question the model is very sure about doesn't count more than one it
   barely answers; only the *pattern* of neurons matters.
3. Keep the TOP_NEURONS neurons with the largest mean |normalised attr| on
   build questions. The rest are near-zero everywhere and only add noise
   (and RAM: all 131k x 14k in float32 would be 7 GB).
4. Remove the answer letter. Without this, k-means at k=4 and k=8
   recovers the letter the model picked with zero errors (3258/0/0/0 etc.):
   the neurons that write " A" vs " C" dominate every vector. So each
   question has the mean vector of build questions *with the same chosen
   letter* subtracted. That also removes the shared core every question
   leans on; clustering happens on what differs between questions.
   (Only for scale="l2". With 4-rotation attributions the letter is
   cancelled at the source, and the default scale="logz" skips it.)
5. scale="logz": log|attr| z-scored per neuron (see build()).
6. PCA to N_PCS dimensions, fit on build questions only.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

from .attribute import ANSWERS, ATTR, DONE, QIDS
from .config import DATA
from .contamination import OUT as CONTAM
from .data import load_mmlu

TOP_NEURONS = 20000
N_PCS = 64
CHUNK = 512


def contamination_status() -> dict[int, str]:
    st = {}
    if CONTAM.exists():
        for r in map(json.loads, CONTAM.open()):
            st[r["qid"]] = r["status"]
    return st


@lru_cache
def table():
    """Per-question metadata as numpy arrays."""
    allq = load_mmlu()
    qs = [allq[i] for i in np.load(QIDS)] if QIDS.exists() else allq
    z = np.load(ANSWERS)
    st = contamination_status()
    logits = z["logits"]
    return {
        "qs": qs,
        "logits": logits,
        "pred": logits.argmax(1),
        "answer": np.array([q.answer for q in qs]),
        "subject": np.array([q.subject for q in qs]),
        "build": np.array([q.split == "build" for q in qs]),
        "done": np.load(DONE) if DONE.exists() else np.zeros(len(qs), bool),
        "status": np.array([st.get(q.qid, "unchecked") for q in qs]),
    }


def eligible(require_checked: bool = True) -> np.ndarray:
    t = table()
    ok = t["done"] & (t["status"] != "seen")
    if require_checked:
        ok &= np.isin(t["status"], ["clean", "uncheckable"])
    return ok


def attr_memmap():
    n = len(table()["qs"])
    return np.memmap(ATTR, dtype=np.float16, mode="r").reshape(n, -1)


def n_all() -> int:
    """Neurons per question for the current model (layers x MLP width)."""
    return attr_memmap().shape[1]


def _rows(mm, idx, letter_means=None):
    pred = table()["pred"]
    for i in range(0, len(idx), CHUNK):
        sl = idx[i : i + CHUNK]
        x = mm[sl].astype(np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-8
        if letter_means is not None:
            x -= letter_means[pred[sl]]
        yield sl, x


def letter_means(mm, bidx):
    pred = table()["pred"]
    s = np.zeros((4, mm.shape[1]), np.float64)
    n = np.zeros(4)
    for sl, x in _rows(mm, bidx):
        for L in range(4):
            m = pred[sl] == L
            s[L] += x[m].sum(0)
            n[L] += m.sum()
    return (s / n[:, None]).astype(np.float32)


def build(require_checked: bool = True, out: Path = DATA / "features.npz", scale: str = "logz"):
    t = table()
    mm = attr_memmap()
    ok = eligible(require_checked)
    idx = np.flatnonzero(ok)
    bidx = np.flatnonzero(ok & t["build"])

    # letter-centering was for single-order attributions; with the 4-rotation
    # average and per-neuron scaling it is not needed
    lm = letter_means(mm, bidx) if scale == "l2" else None
    score = np.zeros(mm.shape[1], np.float64)
    for _, x in _rows(mm, bidx, lm):
        score += np.abs(x).sum(0)
    neurons = np.sort(np.argsort(score)[::-1][:TOP_NEURONS])

    X = np.zeros((len(idx), TOP_NEURONS), np.float32)
    pos = {q: i for i, q in enumerate(idx)}
    for sl, x in _rows(mm, idx, lm):
        X[[pos[q] for q in sl]] = x[:, neurons]
    isb = t["build"][idx]
    if scale == "logz":
        # ~10 neurons carry a large share of every vector's energy whatever
        # the question, and without per-neuron scaling they dominate the PCA
        # (on the task battery, clustering then recovers the tasks no better
        # than chance: AMI 0.01 vs 0.53 with this scaling).
        X = np.log1p(np.abs(X) / np.median(np.abs(X[isb]), 0).clip(1e-8))
        X = (X - X[isb].mean(0)) / (X[isb].std(0) + 1e-6)
    pca = PCA(N_PCS, random_state=0).fit(X[isb])  # (PCA also re-centres)
    Z = pca.transform(X).astype(np.float32)
    kept = (score[neurons].sum() / score.sum())
    print(f"{len(idx)} questions ({isb.sum()} build); top {TOP_NEURONS} neurons hold "
          f"{kept:.1%} of |attr| mass; {N_PCS} PCs explain {pca.explained_variance_ratio_.sum():.1%}")
    np.savez(out, qid=idx, Z=Z, neurons=neurons, evr=pca.explained_variance_ratio_)
    return idx, Z


if __name__ == "__main__":
    build()
