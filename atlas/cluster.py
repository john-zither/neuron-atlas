"""Cluster questions by which neurons they rely on.

    python -m atlas.cluster scan          # k = 2..16: silhouette + split-half stability
    python -m atlas.cluster fit K         # write data/clusters.npz and runs/clusters_K.md

Spherical k-means on the PCA'd attribution vectors (rows L2-normalised,
so similarity is cosine), fit on build questions only; held-out
questions are assigned to the nearest centroid. Nothing here uses the
answer key or the subject labels. Subjects appear only in the
description, as one way to read what a cluster is.

Stability: fit k-means separately on two random halves of the build
set, label every build question with both models, and compute the
adjusted Rand index. Clusters that are real come back when you refit on
other data; clusters carved out of a continuum do not.
"""
from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_mutual_info_score as ami
from sklearn.metrics import adjusted_rand_score, silhouette_score

from .config import DATA, RUNS
from .features import table

FEAT = DATA / "features.npz"
OUT = DATA / "clusters.npz"


def load():
    f = np.load(FEAT)
    Z = f["Z"] / np.linalg.norm(f["Z"], axis=1, keepdims=True)
    qid = f["qid"]
    isb = table()["build"][qid]
    return qid, Z, isb


def km(k, X, seed=0):
    return KMeans(k, n_init=10, random_state=seed).fit(X)


def confounds(qid):
    """Trivial properties a cluster could be tracking instead of 'what the
    model does'. Reported as AMI with the cluster labels (0 = independent)."""
    t = table()
    L = np.array([len(t["qs"][q].prompt) for q in qid])
    return {
        "letter": t["pred"][qid],  # position of the chosen option in the original order
        "length": np.searchsorted(np.quantile(L, [0.2, 0.4, 0.6, 0.8]), L),
        "correct": (t["pred"] == t["answer"])[qid],
    }


def scan(ks=range(2, 17)):
    qid, Z, isb = load()
    B = Z[isb]
    rng = np.random.default_rng(0)
    conf = confounds(qid)
    print(" k  silhouette  stability(ARI, 3 splits)   AMI with: letter  length  correct")
    for k in ks:
        m = km(k, B)
        lab = m.predict(Z)
        amis = "  ".join(f"{ami(lab, v):.3f}" for v in conf.values())
        sil = silhouette_score(B, m.labels_, metric="cosine", sample_size=min(5000, len(B)), random_state=0)
        aris = []
        for s in range(3):
            perm = rng.permutation(len(B))
            h1, h2 = perm[: len(B) // 2], perm[len(B) // 2 :]
            a = km(k, B[h1], s).predict(B)
            b = km(k, B[h2], s + 10).predict(B)
            aris.append(adjusted_rand_score(a, b))
        print(f"{k:2d}  {sil:9.3f}  {np.mean(aris):.3f} ± {np.std(aris):.3f}              {amis}", flush=True)


WORD = re.compile(r"[a-z]{3,}")
STOP = set("the and for that with which are was this from what following not have has had his her their its they but who all one can will would been were any most than into only other more also such these those when where how there then each about after before".split())


def describe(k, labels, qid, md: Path):
    t = table()
    qs = t["qs"]
    correct = t["pred"] == t["answer"]
    docs = {c: Counter() for c in range(k)}
    for c, q in zip(labels, qid):
        docs[c].update(set(WORD.findall(qs[q].question.lower())) - STOP)
    total = sum(docs.values(), Counter())
    n_all = len(qid)
    lines = [f"# {k} clusters ({n_all} questions not found in training data)\n"]
    for c in range(k):
        members = qid[labels == c]
        n = len(members)
        # distinctive words: log-odds of document frequency vs everyone else, min support 15
        scored = []
        for w, dc in docs[c].items():
            if dc < 15:
                continue
            rest = total[w] - dc
            lo = np.log((dc + 1) / (n - dc + 1)) - np.log((rest + 1) / (n_all - n - rest + 1))
            scored.append((lo, w))
        words = ", ".join(w for _, w in sorted(scored, reverse=True)[:15])
        subj = Counter(t["subject"][members]).most_common(6)
        lines += [
            f"## Cluster {c}: {n} questions, full-model accuracy {correct[members].mean():.1%}\n",
            f"**Distinctive words:** {words}\n",
            "**Subjects (descriptive only):** " + ", ".join(f"{s} {cnt}" for s, cnt in subj) + "\n",
            "**Examples:**\n",
        ]
        rng = np.random.default_rng(c)
        for q in rng.choice(members, min(4, n), replace=False):
            txt = qs[q].question.strip().replace("\n", " ")
            lines.append(f"- {txt[:160]}{'…' if len(txt) > 160 else ''}")
        lines.append("")
    md.write_text("\n".join(lines))
    print("wrote", md)


def fit(k):
    qid, Z, isb = load()
    m = km(k, Z[isb])
    labels = m.predict(Z)
    np.savez(OUT, qid=qid, label=labels, k=k, build=isb)
    RUNS.mkdir(parents=True, exist_ok=True)
    describe(k, labels, qid, RUNS / f"clusters_{k}.md")
    print(Counter(labels.tolist()))


if __name__ == "__main__":
    if sys.argv[1] == "scan":
        scan()
    else:
        fit(int(sys.argv[2]))
