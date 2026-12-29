"""Neuron attribution and ablation on the task battery (see battery.py).

    ATLAS_MODEL=<name> python -m atlas.tasks run       # means, scores, attribution (resumable)
    ATLAS_MODEL=<name> python -m atlas.tasks ablate    # ablation matrix on held-out items
    ATLAS_MODEL=<name> python -m atlas.tasks report    # overlap, clustering, ablation tables

Score of an item: mean log-probability of its target tokens given the
context. Attribution: A = sum over every token t of (a_t - mu) * d score /
d a_t, the same first-order estimate as for MMLU, with mu the neuron's
mean activation over build items. Every token of the item counts, and no
token is shared between items.

Neuron sets per task t, from build items only (each item's attribution
vector is L2-normalised first, so all items weigh the same):
  important_t : top-K by mean |attr| on t
  specific_t  : top-K by mean |attr| on t minus the mean over the other tasks
  random      : K uniform neurons (3 draws)
Each set is mean-ablated and every task's held-out items are rescored.
The tweet's claim predicts that ablating specific_t hurts task t and
leaves the other tasks mostly intact.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch

from . import model as M
from .battery import TASKS, load_items
from .config import DATA, NAME, RUNS

MEANS = DATA / "bat_means.pt"
ATTR = DATA / "bat_attr.f16"
DONE = DATA / "bat_done.npy"
SCORES = DATA / "bat_scores.npz"
ABLATE = DATA / "bat_ablate.json"
KS = (0.0025, 0.01)  # fraction of all MLP neurons ablated
SCALE = 256.0        # fp16 backward loss scale


def encode(tok, items, device):
    """Left-padded batch; returns enc and the number of target tokens per item.
    Target tokens are found from character offsets, so a BPE merge across
    the context/target boundary cannot misplace them."""
    texts = [it.context + it.target for it in items]
    enc = tok(texts, return_tensors="pt", padding=True, return_offsets_mapping=True)
    off = enc.pop("offset_mapping")
    nt = []
    for b, it in enumerate(items):
        real = enc.attention_mask[b].bool()
        starts = off[b][real][:, 0]
        ends = off[b][real][:, 1]
        is_t = (ends > len(it.context)) & (ends > starts)
        n = int(is_t.sum())
        # targets are the tail of the text: all target tokens are at the end
        assert n > 0 and bool(is_t[-n:].all()), (it.id, n)
        nt.append(n)
    return enc.to(device), nt


def item_scores(logits, enc, nt):
    """Mean target log-prob per item. logits: [B, T+1, V] for the last T+1 positions."""
    ids = enc.input_ids
    out = []
    for b, n in enumerate(nt):
        lp = torch.log_softmax(logits[b, -(n + 1) : -1].float(), -1)
        tgt = ids[b, -n:]
        out.append(lp.gather(1, tgt[:, None]).mean())
    return torch.stack(out)


@torch.no_grad()
def score(tok, model, items, bs=8):
    """(mean target log-prob, fraction of target tokens that are the argmax) per item."""
    order = sorted(range(len(items)), key=lambda i: len(items[i].context + items[i].target))
    lp = np.zeros(len(items), np.float32)
    acc = np.zeros(len(items), np.float32)
    for s in range(0, len(order), bs):
        sel = order[s : s + bs]
        enc, nt = encode(tok, [items[i] for i in sel], model.device)
        logits = model(**enc, logits_to_keep=max(nt) + 1).logits
        lp[sel] = item_scores(logits, enc, nt).cpu().numpy()
        for j, (b, n) in enumerate(zip(sel, nt)):
            pred = logits[j, -(n + 1) : -1].argmax(-1)
            acc[b] = (pred == enc.input_ids[j, -n:]).float().mean().item()
    return lp, acc


@torch.no_grad()
def means(tok, model, items):
    L, W = M.n_neurons(model)
    tot = torch.zeros(L, W, dtype=torch.float64, device=model.device)
    count = 0
    holder = {}

    def mk(li):
        def hook(mod, args):
            tot[li] += (args[0].double() * holder["m"]).sum((0, 1))
        return hook

    hs = [p.register_forward_pre_hook(mk(i)) for i, p in enumerate(M.mlp_layers(model))]
    build = [it for it in items if it.split == "build"]
    for s in range(0, len(build), 8):
        enc, _ = encode(tok, build[s : s + 8], model.device)
        holder["m"] = enc.attention_mask[..., None].double()
        count += int(enc.attention_mask.sum())
        model(**enc, logits_to_keep=1)
    for h in hs:
        h.remove()
    mu = (tot / count).float().cpu()
    torch.save(mu, MEANS)
    print(f"means over {count} tokens of {len(build)} build items", flush=True)


def attribute(tok, model, items, mu, scale=SCALE):
    enc, nt = encode(tok, items, model.device)
    acts = []

    def pre(mod, args):
        args[0].retain_grad()
        acts.append(args[0])

    emb = model.model.embed_tokens.register_forward_hook(lambda m, i, o: o.requires_grad_())
    hs = [p.register_forward_pre_hook(pre) for p in M.mlp_layers(model)]
    try:
        logits = model(**enc, logits_to_keep=max(nt) + 1).logits
        s = item_scores(logits, enc, nt)
        (s.sum() * scale).backward()
        mask = enc.attention_mask[..., None].float()
        attr = torch.cat([((a.detach().float() - mu[li]) * (a.grad.float() / scale) * mask).sum(1)
                          for li, a in enumerate(acts)], 1)
    finally:
        emb.remove()
        for h in hs:
            h.remove()
    return attr.cpu(), s.detach().cpu()


def run():
    DATA.mkdir(parents=True, exist_ok=True)
    items = load_items()
    tok, model = M.load()
    if not MEANS.exists():
        means(tok, model, items)
    mu = torch.load(MEANS).to(model.device)
    if not SCORES.exists():
        lp, acc = score(tok, model, items)
        np.savez(SCORES, lp=lp, acc=acc)
        for t in TASKS:
            m = np.array([it.task == t for it in items])
            print(f"{t:10s} mean logprob {lp[m].mean():6.2f}  token acc {acc[m].mean():.2f}", flush=True)
    L, W = M.n_neurons(model)
    n = len(items)
    mm = np.memmap(ATTR, dtype=np.float16, mode="r+" if ATTR.exists() else "w+", shape=(n, L * W))
    done = np.load(DONE) if DONE.exists() else np.zeros(n, bool)
    todo = sorted((i for i in range(n) if not done[i]), key=lambda i: len(items[i].context))
    t0 = time.time()
    bs = 2
    for j in range(0, len(todo), bs):
        sel = todo[j : j + bs]
        try:
            a, _ = attribute(tok, model, [items[i] for i in sel], mu)
        except torch.OutOfMemoryError:
            a = None
        if a is None:
            torch.cuda.empty_cache()
            a = torch.cat([attribute(tok, model, [items[i]], mu)[0] for i in sel])
        if not torch.isfinite(a).all():
            # Seen on short arithmetic items batched with longer ones: the
            # padded positions yield NaN, and NaN * mask 0 stays NaN. Alone,
            # the same items are finite. Redo them one by one, then at lower
            # loss scales in case fp16 overflow is the cause.
            rows = []
            for i in sel:
                for sc in (SCALE, 16.0, 1.0):
                    r = attribute(tok, model, [items[i]], mu, sc)[0]
                    if torch.isfinite(r).all():
                        break
                else:
                    raise RuntimeError(f"non-finite attribution for item {i} at every scale")
                rows.append(r)
            a = torch.cat(rows)
        mm[sel] = a.clamp(-65000, 65000).numpy().astype(np.float16)
        done[sel] = True
        if (j // bs) % 100 == 0 or j + bs >= len(todo):
            mm.flush()
            np.save(DONE.with_suffix(".tmp.npy"), done)
            os.replace(DONE.with_suffix(".tmp.npy"), DONE)
            r = (j + len(sel)) / (time.time() - t0)
            print(f"{done.sum()}/{n} {r:.1f} items/s", flush=True)


def importance(items):
    """[task, neuron] mean |normalised attr| over build items, plus split-half
    versions for a noise ceiling: [2, task, neuron]."""
    n = len(items)
    mm = np.memmap(ATTR, dtype=np.float16, mode="r").reshape(n, -1)
    task = np.array([TASKS.index(it.task) for it in items])
    build = np.array([it.split == "build" for it in items])
    I = np.zeros((len(TASKS), mm.shape[1]))
    H = np.zeros((2, len(TASKS), mm.shape[1]))
    cnt = np.zeros(len(TASKS))
    hcnt = np.zeros((2, len(TASKS)))
    for s in range(0, n, 128):
        x = mm[s : s + 128].astype(np.float32)
        x = np.abs(x) / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)
        for j in range(len(x)):
            i = s + j
            if build[i]:
                I[task[i]] += x[j]
                cnt[task[i]] += 1
                H[i % 2, task[i]] += x[j]
                hcnt[i % 2, task[i]] += 1
    return I / cnt[:, None], H / hcnt[..., None]


def ablate():
    items = load_items()
    I, _ = importance(items)
    tok, model = M.load()
    mu = torch.load(MEANS)
    L, W = M.n_neurons(model)
    N = L * W
    held = [i for i, it in enumerate(items) if it.split == "heldout"]
    hitems = [items[i] for i in held]
    base = np.load(SCORES)["lp"][held]
    specific = np.stack([I[t] - np.delete(I, t, 0).mean(0) for t in range(len(TASKS))])
    rng = np.random.default_rng(0)
    res = {"model": NAME, "neurons": N, "heldout_ids": held, "runs": []}

    def go(kind, t, k, ablated):
        keep = torch.ones(N)
        keep[torch.from_numpy(ablated)] = 0
        with M.keep_only(model, keep.view(L, W), mu):
            lp, _ = score(tok, model, hitems)
        d = lp - base
        row = {"kind": kind, "task": t, "k": k, "n": len(ablated), "delta": d.tolist()}
        res["runs"].append(row)
        summ = {u: float(np.mean([d[j] for j, it in enumerate(hitems) if it.task == u])) for u in TASKS}
        print(kind, t, k, " ".join(f"{u}:{v:+.2f}" for u, v in summ.items()), flush=True)

    for k in KS:
        n = int(k * N)
        for t, name in enumerate(TASKS):
            go("important", name, k, np.argsort(-I[t])[:n])
            go("specific", name, k, np.argsort(-specific[t])[:n])
        for r in range(3):
            go("random", f"r{r}", k, rng.choice(N, n, replace=False))
    ABLATE.write_text(json.dumps(res))


if __name__ == "__main__":
    {"run": run, "ablate": ablate}[sys.argv[1]]()
