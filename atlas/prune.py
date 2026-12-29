"""Reduce the network to one cluster's neurons and see what it can still do.

For a neuron budget N, every MLP neuron outside the kept set is pinned to
its mean activation (attention is untouched). Kept sets:

  cluster c : the N neurons with the highest mean attribution over the
              *build* questions of cluster c
  global    : the N neurons with the highest mean attribution over all
              build questions (the strong baseline: are cluster sets
              special, or just "important neurons"?)
  random    : N neurons drawn uniformly

Each reduced model answers a sample of *held-out* questions from every
cluster. Held-out questions never influenced clustering or neuron choice.
Two scores per cell:
  accuracy  - right answers (chance 25%)
  agreement - same answer as the full model (what the neurons were chosen
              to preserve)

The claim "different parts of the network serve different questions"
predicts: cluster c's set beats the global set on cluster c's questions
(diagonal) and loses to it elsewhere (off-diagonal).

    python -m atlas.prune sweep            # global/random sets at several N
    python -m atlas.prune matrix N         # full cluster x cluster matrix at budget N
    python -m atlas.prune pair 1 2         # chosen clusters only, at several budgets
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

from . import model as M
from .attribute import MEANS
from .cluster import OUT as CLUSTERS
from .features import _rows, attr_memmap, n_all, table
from .prompting import prompt

PER_CLUSTER = 120
MLP_WIDTH = 8192  # OLMo-2-1B; the pruning test runs on OLMo only
from .config import DATA, RUNS  # noqa: E402


def load_clusters():
    c = np.load(CLUSTERS)
    return c["qid"], c["label"], int(c["k"]), c["build"]


def rankings(qid, label, k, isb, kind="signed"):
    """Per-neuron score, one row per cluster plus global (last row).

    kind="signed": mean normalised attribution. Flawed for choosing what to
      keep: heavily used neurons that on average push *against* the chosen
      answer rank last and are removed first, and removing them breaks the
      model (at 80% kept, signed sets sat at chance while random 80% kept
      50% accuracy on cluster 2).
    kind="abs": mean |normalised attribution|, i.e. how much the neuron is
      involved at all, in either direction."""
    path = DATA / (f"rankings_k{k}.npy" if kind == "signed" else f"rankings_{kind}_k{k}.npy")
    if path.exists():
        return np.load(path)
    mm = attr_memmap()
    sums = np.zeros((k + 1, n_all()), np.float64)
    counts = np.zeros(k + 1)
    bq, bl = qid[isb], label[isb]
    lab = dict(zip(bq, bl))
    for sl, x in _rows(mm, bq):
        if kind == "abs":
            x = np.abs(x)
        for c in range(k):
            sel = [i for i, q in enumerate(sl) if lab[q] == c]
            sums[c] += x[sel].sum(0)
            counts[c] += len(sel)
        sums[k] += x.sum(0)
        counts[k] += len(sl)
    r = (sums / counts[:, None]).astype(np.float32)
    np.save(path, r)
    return r


def heldout_sample(qid, label, k, isb, clusters=None, per=PER_CLUSTER):
    rng = np.random.default_rng(0)
    out = {}
    for c in (range(k) if clusters is None else clusters):
        pool = qid[(~isb) & (label == c)]
        out[c] = np.sort(rng.choice(pool, min(per, len(pool)), replace=False))
    return out


def keep_mask(order: np.ndarray, n: int) -> torch.Tensor:
    m = torch.zeros(n_all())
    m[torch.from_numpy(order[:n].copy())] = 1
    return m.view(-1, MLP_WIDTH)


class Evaluator:
    def __init__(self):
        self.tok, self.model = M.load()
        self.mu = torch.load(MEANS)
        self.t = table()

    def score(self, keep, qids):
        qs = [self.t["qs"][q] for q in qids]
        with M.keep_only(self.model, keep, self.mu):
            # same letter-free answer rule as the full model: 4 rotations, mean per content
            pred = M.content_logits(self.tok, self.model, qs, prompt, 8).mean(1).argmax(1).numpy()
        acc = float((pred == self.t["answer"][qids]).mean())
        agree = float((pred == self.t["pred"][qids]).mean())
        return acc, agree


def sweep(fracs=(0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4)):
    qid, label, k, isb = load_clusters()
    R = rankings(qid, label, k, isb)
    sample = np.concatenate(list(heldout_sample(qid, label, k, isb).values()))
    ev = Evaluator()
    rng = np.random.default_rng(1)
    rows = [{"set": "full", "n": n_all(), "acc_agree": ev.score(None, sample)}]
    print(rows[-1], flush=True)
    for f in fracs:
        n = int(f * n_all())
        for name, order in [("global", np.argsort(-R[k])), ("random", rng.permutation(n_all()))]:
            rows.append({"set": name, "n": n, "frac": f, "acc_agree": ev.score(keep_mask(order, n), sample)})
            print(rows[-1], flush=True)
    (RUNS / f"sweep_k{k}.json").write_text(json.dumps(rows, indent=1))


def matrix(n):
    qid, label, k, isb = load_clusters()
    R = rankings(qid, label, k, isb)
    samples = heldout_sample(qid, label, k, isb)
    ev = Evaluator()
    rng = np.random.default_rng(1)
    sets = {f"c{c}": np.argsort(-R[c]) for c in range(k)}
    sets["global"] = np.argsort(-R[k])
    sets["random"] = rng.permutation(n_all())
    sets["full"] = None
    res = {}
    for name, order in sets.items():
        keep = None if order is None else keep_mask(order, n)
        res[name] = {c: ev.score(keep, samples[c]) for c in range(k)}
        print(name, {c: f"{a:.2f}/{g:.2f}" for c, (a, g) in res[name].items()}, flush=True)
    overlap = {
        f"c{a}-c{b}": len(set(sets[f"c{a}"][:n]) & set(sets[f"c{b}"][:n])) / n
        for a in range(k) for b in range(a + 1, k)
    }
    overlap.update({f"c{a}-global": len(set(sets[f"c{a}"][:n]) & set(sets["global"][:n])) / n for a in range(k)})
    out = {"n": n, "k": k, "per_cluster": PER_CLUSTER, "scores": res, "overlap": overlap}
    (RUNS / f"matrix_k{k}_n{n}.json").write_text(json.dumps(out, indent=1))


def pair(clusters, fracs=(0.01, 0.02, 0.05, 0.1, 0.2), per=300, kind="signed"):
    """Cluster sets for the chosen clusters only, plus global and random,
    each scored on every chosen cluster's held-out questions, at several
    budgets. Cheaper than sweep + matrix over all k clusters."""
    qid, label, k, isb = load_clusters()
    R = rankings(qid, label, k, isb, kind)
    samples = heldout_sample(qid, label, k, isb, clusters, per)
    ev = Evaluator()
    rng = np.random.default_rng(1)
    rand = rng.permutation(n_all())
    rows = []

    def run(name, n, keep):
        for c, qs in samples.items():
            acc, agree = ev.score(keep, qs)
            rows.append({"set": name, "n": n, "on": int(c), "acc": acc, "agree": agree, "n_q": len(qs)})
            print(rows[-1], flush=True)

    run("full", n_all(), None)
    for f in fracs:
        n = int(f * n_all())
        sets = {f"c{c}": np.argsort(-R[c]) for c in clusters}
        sets["global"] = np.argsort(-R[k])
        sets["random"] = rand
        for name, order in sets.items():
            run(name, n, keep_mask(order, n))
        a, b = clusters[:2]
        ov = len(set(sets[f"c{a}"][:n]) & set(sets[f"c{b}"][:n])) / n
        rows.append({"set": "overlap", "n": n, "pair": [int(a), int(b)], "frac_shared": ov})
        print(rows[-1], flush=True)
    tag = "_".join(map(str, clusters))
    ftag = "-".join(f"{f:g}" for f in fracs)
    (RUNS / f"pair_{kind}_k{k}_c{tag}_f{ftag}.json").write_text(json.dumps(rows, indent=1))


def remove(frac=0.01, per=150, n_random=3):
    """The battery's test on MMLU clusters: remove (mean-ablate) each
    cluster's most *specific* neurons and score every cluster's held-out
    questions. specific_c = abs_rank_c - mean(abs_rank_others), the same
    contrast that separated tasks in the battery. Keep-only budgets are
    dominated by the shared core (cluster sets overlapped 87-99%), so they
    cannot show specialisation; removing a small specific set can.

    Reports accuracy, agreement with the full model, and the mean log-prob
    (softmax over the 4 contents) of the full model's own answer: the last
    is a graded drop, far less noisy than agreement on 150 questions."""
    qid, label, k, isb = load_clusters()
    R = rankings(qid, label, k, isb, "abs").astype(np.float64)
    samples = heldout_sample(qid, label, k, isb, None, per)
    ev = Evaluator()
    n = int(frac * n_all())
    sets = {}
    for c in range(k):
        others = np.delete(R[:k], c, 0).mean(0)
        sets[f"spec{c}"] = np.argsort(-(R[c] - others))[:n]
    sets["important"] = np.argsort(-R[k])[:n]
    rng = np.random.default_rng(2)
    for i in range(n_random):
        sets[f"random{i}"] = rng.choice(n_all(), n, replace=False)
    rows = []

    def run(name, keep):
        for c, qs in samples.items():
            qs_ = [ev.t["qs"][q] for q in qs]
            with M.keep_only(ev.model, keep, ev.mu):
                L = M.content_logits(ev.tok, ev.model, qs_, prompt, 8).float().mean(1)
            pred = L.argmax(1).numpy()
            ref = ev.t["pred"][qs]
            lp = torch.log_softmax(L, 1)[torch.arange(len(qs)), torch.from_numpy(ref).long()]
            rows.append({"set": name, "on": int(c), "n_q": len(qs),
                         "acc": float((pred == ev.t["answer"][qs]).mean()),
                         "agree": float((pred == ref).mean()), "logp": float(lp.mean())})
            print(rows[-1], flush=True)

    run("full", None)
    for name, idx in sets.items():
        keep = torch.ones(n_all())
        keep[torch.from_numpy(idx.copy())] = 0
        run(name, keep.view(-1, MLP_WIDTH))
    (RUNS / f"remove_k{k}_f{frac:g}.json").write_text(json.dumps({"n": n, "rows": rows}, indent=1))


if __name__ == "__main__":
    RUNS.mkdir(exist_ok=True)
    if sys.argv[1] == "sweep":
        sweep()
    elif sys.argv[1] == "pair":
        # python -m atlas.prune pair 1 2 [0.4,0.6,0.8] [abs]
        args = sys.argv[2:]
        kind = "abs" if "abs" in args else "signed"
        fr = [a for a in args if "." in a]
        cl = [int(a) for a in args if a.isdigit()]
        kw = {"fracs": tuple(float(f) for f in fr[0].split(","))} if fr else {}
        pair(cl, kind=kind, **kw)
    elif sys.argv[1] == "remove":
        # python -m atlas.prune remove [0.01]
        remove(float(sys.argv[2]) if len(sys.argv) > 2 else 0.01)
    else:
        matrix(int(sys.argv[2]))
