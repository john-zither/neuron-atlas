"""Do different model families group the battery's items the same way?

For each model with a finished battery run: the same features the battery
report clusters on (log|attr| z-scored per neuron over the top 20k
neurons, PCA 64 fit on build items, row-normalised), cached per model.

Then, for every pair of models:
  - AMI between their k=7 clusterings (do they split the items alike?);
  - RSA: Spearman correlation of item-item cosine similarity, over all
    pairs and over within-task pairs only;
  - per task, the within-task RSA after partialling out two surface
    similarities: text embedding (MiniLM, context + target) and log length.
    If the models only mirrored wording, the partial would fall to ~0.

python -m atlas.xmodel  ->  runs/xmodel_battery.md
"""
from __future__ import annotations

import itertools
import sys

import numpy as np
from scipy.stats import rankdata, spearmanr
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_mutual_info_score as ami

from .config import MODELS, RUNS, data_dir
from .tasks import TASKS, load_items

ROOT_RUNS = RUNS if RUNS.name == "runs" else RUNS.parent


def features(name, items, build):
    d = data_dir(name)
    cache = d / "bat_Z.npy"
    if cache.exists():
        return np.load(cache)
    n = len(items)
    mm = np.memmap(d / "bat_attr.f16", dtype=np.float16, mode="r").reshape(n, -1)
    tot = np.zeros(mm.shape[1])
    for s in range(0, n, 64):  # chunked: the full matrix in fp32 is 1-2 GB
        tot += np.abs(mm[s : s + 64].astype(np.float32)).sum(0)
    keep = np.sort(np.argsort(-tot)[:20000])
    X = np.concatenate([np.abs(mm[s : s + 64][:, keep].astype(np.float32)) for s in range(0, n, 64)])
    X = np.log1p(X / np.median(X[build], 0).clip(1e-12))
    X = (X - X[build].mean(0)) / (X[build].std(0) + 1e-6)
    Z = PCA(64, random_state=0).fit(X[build]).transform(X)
    Z /= np.linalg.norm(Z, axis=1, keepdims=True)
    np.save(cache, Z)
    return Z


def partial(a, b, controls):
    """Spearman partial correlation of a and b given several controls:
    correlate the rank residuals after regressing out the controls."""
    C = np.column_stack([np.ones(len(a))] + [rankdata(c) for c in controls])

    def resid(x):
        x = rankdata(x)
        return x - C @ np.linalg.lstsq(C, x, rcond=None)[0]

    return float(np.corrcoef(resid(a), resid(b))[0, 1])


def main():
    items = load_items()
    n = len(items)
    task = np.array([it.task for it in items])
    build = np.array([it.split == "build" for it in items])
    names = [m for m in MODELS if (data_dir(m) / "bat_ablate.json").exists()]
    Z = {m: features(m, items, build) for m in names}
    lab = {m: KMeans(len(TASKS), n_init=10, random_state=0).fit_predict(Z[m]) for m in names}

    from sentence_transformers import SentenceTransformer

    enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    E = enc.encode([it.context + it.target for it in items], batch_size=64, normalize_embeddings=True)
    logL = np.log([len(it.context) + len(it.target) for it in items])

    out = [f"# Cross-model comparison on the task battery\n\nModels: {', '.join(names)}. {n} items.\n"]
    out.append("\n## Clusters vs task (AMI, k=7)\n\n| model | AMI with task | AMI with text-embedding clusters |\n|---|---|---|\n")
    lab_text = KMeans(len(TASKS), n_init=10, random_state=0).fit_predict(E)
    for m in names:
        out.append(f"| {m} | {ami(task, lab[m]):.2f} | {ami(lab_text, lab[m]):.2f} |\n")
    out.append(f"\nText embedding alone, AMI with task: {ami(task, lab_text):.2f}\n")

    iu = np.triu_indices(n, 1)
    S = {m: (Z[m] @ Z[m].T)[iu] for m in names}
    St = (E @ E.T)[iu]
    same = (task[:, None] == task[None, :])[iu]
    out.append("\n## Model vs model\n\n| pair | cluster AMI | RSA all pairs | RSA within-task pairs |\n|---|---|---|---|\n")
    for a, b in itertools.combinations(names, 2):
        out.append(f"| {a} vs {b} | {ami(lab[a], lab[b]):.2f} | {spearmanr(S[a], S[b])[0]:.2f} | "
                   f"{spearmanr(S[a][same], S[b][same])[0]:.2f} |\n")
    out.append("\nFor reference, RSA of each model with the text embedding (all pairs / within-task): "
               + ", ".join(f"{m} {spearmanr(S[m], St)[0]:.2f}/{spearmanr(S[m][same], St[same])[0]:.2f}" for m in names) + "\n")

    out.append("\n## Within-task structure, controlled for wording and length\n\n"
               "Per task: RSA between two models over that task's item pairs, then the same after partialling "
               "out text-embedding similarity and length difference. Mean over model pairs; shuffled baseline ~0.\n\n"
               "| task | raw RSA | partial RSA | model~text (mean) |\n|---|---|---|---|\n")
    rng = np.random.default_rng(0)
    for t in TASKS:
        idx = np.where(task == t)[0]
        ju = np.triu_indices(len(idx), 1)
        s = {m: (Z[m][idx] @ Z[m][idx].T)[ju] for m in names}
        st = (E[idx] @ E[idx].T)[ju]
        dl = -np.abs(logL[idx][:, None] - logL[idx][None, :])[ju]
        raw, par = [], []
        for a, b in itertools.combinations(names, 2):
            raw.append(spearmanr(s[a], s[b])[0])
            par.append(partial(s[a], s[b], [st, dl]))
        mt = np.mean([spearmanr(s[m], st)[0] for m in names])
        out.append(f"| {t} | {np.mean(raw):.2f} | {np.mean(par):.2f} | {mt:.2f} |\n")
    p = rng.permutation(n)
    out.append(f"\nShuffled baseline (one model's items permuted, all pairs): {spearmanr(S[names[0]], (Z[names[1]][p] @ Z[names[1]][p].T)[iu])[0]:.2f}\n")

    path = ROOT_RUNS / "xmodel_battery.md"
    path.write_text("".join(out))
    print("".join(out))


if __name__ == "__main__":
    sys.exit(main())
