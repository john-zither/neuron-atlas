"""Do different model families carve up the same questions the same way?

    python -m atlas.compare features   # per-model question vectors on the shared questions
    python -m atlas.compare report     # agreement tables -> runs/compare.md, runs/compare.json

Clusters are groups of *questions*, so two models can be compared on the
same questions without any correspondence between their neurons.

Question vectors use one recipe for every model (OLMo included, so its
numbers here can differ slightly from the main pipeline's): L2-normalised
rotation-averaged attribution, the TOP neurons by |attr| mass on build
questions, PCA to N_PCS fit on build questions, then rows re-normalised.
No letter-centering: the 4-rotation average already cancels the letter,
and the letter AMI is reported as a check.

Two agreement measures between models A and B:
- RSA: Spearman correlation between A's and B's question-by-question
  cosine similarity matrices. Needs no choice of k.
- ARI between A's and B's k-means partitions, for several k, next to each
  model's own split-half stability (an upper bound on what agreement
  between two models can reach).
The same measures are computed against reference structures that are not
neurons: MMLU subject, a sentence-embedding of the question text (surface
topic), prompt length, and correctness. If the models agree with each
other far more than any of these explain, they share a structure of their
own.
"""
from __future__ import annotations

import json
import sys

import numpy as np
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_mutual_info_score as ami
from sklearn.metrics import adjusted_rand_score as ari

from .config import MODELS, compare_qids, data_dir
from .data import load_mmlu
from .prompting import prompt

TOP = 20000
N_PCS = 64
KS = [2, 4, 8, 12, 16]
SEEDS = 5
CHUNK = 256
OUT = data_dir("olmo2-1b") / "compare_features.npz"


def model_rows(name):
    """(MMLU qids, done mask, rotation-mean logits, memmap) for one model, or None."""
    d = data_dir(name)
    if not (d / "attr_rot_done.npy").exists():
        return None
    qids = np.load(d / "qids.npy")
    done = np.load(d / "attr_rot_done.npy")
    logits = np.load(d / "answers_rot.npz")["logits"]
    mm = np.memmap(d / "attr_rot.f16", dtype=np.float16, mode="r").reshape(len(qids), -1)
    return qids, done, logits, mm


def shared(qs):
    """MMLU qids of comparison questions attributed by every available model."""
    keep = set(compare_qids(qs))
    have = {}
    for name in MODELS:
        r = model_rows(name)
        if r is None:
            continue
        qids, done, _, _ = r
        keep &= set(qids[done].tolist())
        have[name] = r
    return np.array(sorted(keep)), have


def vectors(mm, rows, isb):
    def normed(sl):
        x = mm[sl].astype(np.float32)
        return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)

    score = np.zeros(mm.shape[1])
    b = rows[isb]
    for i in range(0, len(b), CHUNK):
        score += np.abs(normed(b[i : i + CHUNK])).sum(0)
    top = np.sort(np.argsort(-score)[:TOP])
    X = np.concatenate([normed(rows[i : i + CHUNK])[:, top] for i in range(0, len(rows), CHUNK)])
    pca = PCA(N_PCS, random_state=0).fit(X[isb])
    Z = pca.transform(X)
    return Z / np.linalg.norm(Z, axis=1, keepdims=True), score[top].sum() / score.sum()


def features():
    qs = load_mmlu()
    common, have = shared(qs)
    isb = np.array([qs[q].split == "build" for q in common])
    out = {"qid": common, "models": np.array(list(have))}
    for name, (qids, _, logits, mm) in have.items():
        pos = {q: i for i, q in enumerate(qids)}
        rows = np.array([pos[q] for q in common])
        Z, mass = vectors(mm, rows, isb)
        out[f"Z_{name}"] = Z.astype(np.float32)
        out[f"pred_{name}"] = logits[rows].argmax(1)
        print(f"{name}: {len(common)} shared questions, top {TOP} neurons hold {mass:.0%} "
              f"of |attr| mass (of {mm.shape[1]})", flush=True)
    np.savez(OUT, **out)


def text_embedding(qs, common):
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    E = enc.encode([qs[q].prompt for q in common], batch_size=64, normalize_embeddings=True)
    return np.asarray(E, np.float32)


def upper(S):
    i, j = np.triu_indices(len(S), 1)
    return S[i, j]


def km(Z, k, seed):
    return KMeans(k, n_init=10, random_state=seed).fit_predict(Z)


def stability(Z, k):
    """Mean ARI between partitions of the same vectors from different seeds,
    each fit on a different random half and applied to everything."""
    rng = np.random.default_rng(k)
    labs = []
    for s in range(SEEDS):
        half = rng.permutation(len(Z))[: len(Z) // 2]
        m = KMeans(k, n_init=10, random_state=s).fit(Z[half])
        labs.append(m.predict(Z))
    return float(np.mean([ari(labs[a], labs[b]) for a in range(SEEDS) for b in range(a + 1, SEEDS)]))


def report():
    qs = load_mmlu()
    f = np.load(OUT)
    common, names = f["qid"], [str(n) for n in f["models"]]
    ans = np.array([qs[q].answer for q in common])
    Z = {n: f[f"Z_{n}"] for n in names}
    E = text_embedding(qs, common)

    length = np.array([len(prompt(qs[q])) for q in common], float)
    subj = np.array([qs[q].subject for q in common])
    sims = {n: upper(Z[n] @ Z[n].T) for n in names}
    ref_sims = {
        "text embedding": upper(E @ E.T),
        "prompt length": -np.abs(upper(length[:, None] - length[None, :])),
    }
    res = {"n_questions": int(len(common)), "models": {}, "rsa": {}, "ari": {}, "ref": {}}

    for n in names:
        pred = f[f"pred_{n}"]
        res["models"][n] = {"accuracy": float(np.mean(pred == ans))}

    # subsample pairs for Spearman: 8M pairs is slow and gains nothing
    rng = np.random.default_rng(0)
    pick = rng.choice(len(sims[names[0]]), size=min(1_000_000, len(sims[names[0]])), replace=False)
    def rsa(a, b):
        return float(spearmanr(a[pick], b[pick]).statistic)
    cols = names + list(ref_sims)
    allsim = {**sims, **ref_sims}
    for a in cols:
        res["rsa"][a] = {b: rsa(allsim[a], allsim[b]) for b in cols}

    parts = {}
    for k in KS:
        parts[k] = {n: [km(Z[n], k, s) for s in range(3)] for n in names}
        parts[k]["text embedding"] = [km(E, k, s) for s in range(3)]
        for n in names:
            res["models"][n][f"stability_k{k}"] = stability(Z[n], k)
        allp = names + ["text embedding"]
        res["ari"][k] = {a: {b: float(np.mean([ari(x, y) for x in parts[k][a] for y in parts[k][b]
                                               if x is not y]))
                             for b in allp} for a in allp}
        res["ref"][k] = {}
        for n in allp:
            lab = parts[k][n][0]
            row = {"subject AMI": float(ami(subj, lab))}
            if n in names:
                pred = f[f"pred_{n}"]
                q5 = np.digitize(length, np.quantile(length, [.2, .4, .6, .8]))
                row["correct AMI"] = float(ami(pred == ans, lab))
                row["length AMI"] = float(ami(q5, lab))
                row["letter AMI"] = float(ami(pred, lab))
            res["ref"][k][n] = row
        print(f"k={k} done", flush=True)

    from .config import RUNS
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / "compare.json").write_text(json.dumps(res, indent=1))
    (RUNS / "compare.md").write_text(markdown(res, names))
    print((RUNS / "compare.md").read_text())


def markdown(res, names):
    def table(rows, cols, cell):
        h = "| | " + " | ".join(cols) + " |\n|---|" + "---|" * len(cols) + "\n"
        return h + "".join(f"| {r} | " + " | ".join(cell(r, c) for c in cols) + " |\n" for r in rows)

    out = [f"# Cross-family comparison ({res['n_questions']} shared questions)\n"]
    out.append("## Accuracy and split-half stability (ARI)\n")
    out.append(table(names, ["accuracy"] + [f"stability_k{k}" for k in KS],
                     lambda r, c: f"{res['models'][r][c]:.3f}"))
    cols = list(res["rsa"])
    out.append("\n## RSA: Spearman correlation of question-similarity matrices\n")
    out.append(table(cols, cols, lambda r, c: f"{res['rsa'][r][c]:.2f}"))
    for k in KS:
        allp = list(res["ari"][k])
        out.append(f"\n## k={k}: ARI between partitions (diagonal: across seeds)\n")
        out.append(table(allp, allp, lambda r, c: f"{res['ari'][k][r][c]:.2f}"))
        out.append(f"\n## k={k}: clusters vs non-neuron structure (AMI)\n")
        cs = ["subject AMI", "correct AMI", "length AMI", "letter AMI"]
        out.append(table(allp, cs, lambda r, c: f"{res['ref'][k][r].get(c, float('nan')):.3f}"))
    return "".join(out)


if __name__ == "__main__":
    {"features": features, "report": report}[sys.argv[1]]()
