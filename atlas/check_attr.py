"""Does the attribution score predict what actually happens on ablation?

For a sample of questions: mean-ablate the k top-attributed neurons, k random
neurons, and the k most negative ones, and measure the real change in the
margin of the model's chosen answer. Also reports how well the summed
attribution predicts the measured change.

    python -m atlas.check_attr
"""
from __future__ import annotations

import random

import numpy as np
import torch

from . import model as M
from .attribute import MEANS, attribute_batch
from .data import load_mmlu
from .prompting import prompt


def margin_of(tok, model, p, ids, pred=None):
    enc = tok([p], return_tensors="pt").to(model.device)
    with torch.no_grad():
        lg = model(**enc, logits_to_keep=1).logits[0, -1, ids].float()
    pred = int(lg.argmax()) if pred is None else pred
    return (lg[pred] - (lg.sum() - lg[pred]) / 3).item(), pred


def main(n=40, ks=(10, 50, 200)):
    qs = load_mmlu()
    random.seed(0)
    sample = random.sample(qs, n)
    tok, model = M.load()
    mu = torch.load(MEANS)
    ids = M.letter_ids(tok)
    L, W = M.n_neurons(model)
    rows = {k: {"top": [], "rand": [], "neg": [], "pred_top": []} for k in ks}
    for q in sample:
        p = prompt(q)
        a, _ = attribute_batch(tok, model, [p], mu.to(model.device), ids)
        a = a[0]
        base, pred = margin_of(tok, model, p, ids)
        order = torch.argsort(a, descending=True)
        for k in ks:
            sets = {
                "top": order[:k],
                "neg": order[-k:],
                "rand": torch.tensor(random.sample(range(L * W), k)),
            }
            for name, s in sets.items():
                keep = torch.ones(L * W)
                keep[s] = 0
                with M.keep_only(model, keep.view(L, W), mu):
                    m, _ = margin_of(tok, model, p, ids, pred)
                rows[k][name].append(m - base)
            rows[k]["pred_top"].append(-a[order[:k]].sum().item())
    print(f"{n} questions; change in chosen-answer margin after mean-ablating k neurons (mean ± sd)")
    for k in ks:
        r = {kk: np.array(v) for kk, v in rows[k].items()}
        corr = np.corrcoef(r["pred_top"], r["top"])[0, 1]
        print(
            f"k={k:4d}  top {r['top'].mean():+.2f}±{r['top'].std():.2f}   "
            f"random {r['rand'].mean():+.2f}±{r['rand'].std():.2f}   "
            f"most-negative {r['neg'].mean():+.2f}±{r['neg'].std():.2f}   "
            f"predicted(top) {r['pred_top'].mean():+.2f}  corr(pred,actual) {corr:.2f}"
        )


if __name__ == "__main__":
    main()
