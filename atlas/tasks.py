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
CRITICAL = DATA / "bat_critical.json"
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


def body_mask(enc):
    """Real tokens except each item's first one, [B, T, 1] float. The first
    token is an attention sink: in Qwen2.5 a handful of layer 1-2 neurons
    fire at ~1000x their usual size there, so averages over all tokens are
    dominated by it, and pinning those neurons to such an average at every
    position wrecks the model (-6.5 log-prob on every task, from one neuron).
    Means, attribution and ablation therefore all skip the first token."""
    m = enc.attention_mask.clone()
    m[torch.arange(m.shape[0]), m.argmax(1)] = 0  # left padding: argmax = first real token
    return m[..., None].float()


class Ablation:
    """Mean-ablate neurons not in keep [L, W], leaving each item's first
    token untouched (see body_mask). Set .mask before every forward."""

    def __init__(self, model, keep, mu):
        self.mask = None
        self.hs = []
        for li, proj in enumerate(M.mlp_layers(model)):
            k = keep[li].to(proj.weight.device, proj.weight.dtype)
            m = mu[li].to(proj.weight.device, proj.weight.dtype)

            def hook(mod, args, k=k, m=m):
                x = args[0]
                b = self.mask.to(x.dtype)  # 1 = ablate here
                return (x * (1 - b) + (x * k + m * (1 - k)) * b,)

            self.hs.append(proj.register_forward_pre_hook(hook))

    def remove(self):
        for h in self.hs:
            h.remove()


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
def score(tok, model, items, bs=8, ablation: "Ablation | None" = None):
    """(mean target log-prob, fraction of target tokens that are the argmax) per item."""
    order = sorted(range(len(items)), key=lambda i: len(items[i].context + items[i].target))
    lp = np.zeros(len(items), np.float32)
    acc = np.zeros(len(items), np.float32)
    for s in range(0, len(order), bs):
        sel = order[s : s + bs]
        enc, nt = encode(tok, [items[i] for i in sel], model.device)
        if ablation is not None:
            ablation.mask = body_mask(enc)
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
        holder["m"] = body_mask(enc).double()
        count += int(holder["m"].sum())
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
        mask = body_mask(enc)
        attr = torch.cat([((a.detach().float() - mu[li]) * (a.grad.float() / scale) * mask).sum(1)
                          for li, a in enumerate(acts)], 1)
    finally:
        emb.remove()
        for h in hs:
            h.remove()
    return attr.cpu(), s.detach().cpu()


@torch.no_grad()
def critical(tok, model, items, mu, n_cand=64, threshold=-0.5):
    """Neurons whose removal *alone* breaks the model. Even with the first
    token left alone, one Qwen2.5 neuron (layer 1, #5601) costs -4.4
    log-prob on every task when mean-ablated. Any set containing such a
    neuron fails everywhere, which says nothing about task specificity, so
    they are excluded from every ablation set (random ones too) and listed.
    Candidates: the n_cand neurons with the largest peak |activation| on
    build items; each is ablated alone on every 4th held-out item."""
    L, W = M.n_neurons(model)
    peak = torch.zeros(L, W, device=model.device)

    def mk(li):
        def hook(mod, args):
            peak[li] = torch.maximum(peak[li], args[0].abs().amax((0, 1)).float())
        return hook

    hs = [p.register_forward_pre_hook(mk(i)) for i, p in enumerate(M.mlp_layers(model))]
    build = [it for it in items if it.split == "build"][::4]
    for s in range(0, len(build), 8):
        enc, _ = encode(tok, build[s : s + 8], model.device)
        model(**enc, logits_to_keep=1)
    for h in hs:
        h.remove()
    cand = torch.argsort(peak.flatten().cpu(), descending=True)[:n_cand].tolist()
    held = [it for it in items if it.split == "heldout"][::4]
    base, _ = score(tok, model, held)
    out = []
    for c in cand:
        keep = torch.ones(L * W)
        keep[c] = 0
        ab = Ablation(model, keep.view(L, W), mu)
        try:
            lp, _ = score(tok, model, held, ablation=ab)
        finally:
            ab.remove()
        d = float(np.mean(lp - base))
        out.append({"neuron": c, "layer": c // W, "index": c % W, "peak": float(peak.flatten()[c]), "delta": d})
        if d < threshold:
            print(f"critical: layer {c // W} neuron {c % W}  solo ablation {d:+.2f}", flush=True)
    crit = [o["neuron"] for o in out if o["delta"] < threshold]
    CRITICAL.write_text(json.dumps({"threshold": threshold, "critical": crit, "screened": out}, indent=1))
    return crit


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
    crit = critical(tok, model, items, mu) if not CRITICAL.exists() else json.loads(CRITICAL.read_text())["critical"]
    specific = np.stack([I[t] - np.delete(I, t, 0).mean(0) for t in range(len(TASKS))])
    I = I.copy()
    I[:, crit] = -np.inf
    specific[:, crit] = -np.inf
    allowed = np.setdiff1d(np.arange(N), crit)
    rng = np.random.default_rng(0)
    res = {"model": NAME, "neurons": N, "critical": crit, "heldout_ids": held, "runs": []}

    def go(kind, t, k, ablated):
        keep = torch.ones(N)
        keep[torch.from_numpy(ablated)] = 0
        ab = Ablation(model, keep.view(L, W), mu)
        try:
            lp, _ = score(tok, model, hitems, ablation=ab)
        finally:
            ab.remove()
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
            go("random", f"r{r}", k, rng.choice(allowed, n, replace=False))
    ABLATE.write_text(json.dumps(res))


def report():
    """Markdown report for the current model -> runs/<model>/battery.md"""
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.metrics import adjusted_mutual_info_score as ami

    items = load_items()
    n = len(items)
    task = np.array([it.task for it in items])
    build = np.array([it.split == "build" for it in items])
    sc = np.load(SCORES)
    I, H = importance(items)
    N = I.shape[1]
    out = [f"# Task battery: {NAME}\n\n{n} items, {N} MLP neurons\n"]

    out.append("\n## How well the model does each task (all items)\n\n| task | mean target log-prob | target tokens right |\n|---|---|---|\n")
    for t in TASKS:
        m = task == t
        out.append(f"| {t} | {sc['lp'][m].mean():.2f} | {sc['acc'][m].mean():.0%} |\n")

    k1 = int(0.01 * N)
    tops = [set(np.argsort(-I[t])[:k1]) for t in range(len(TASKS))]
    halves = [[set(np.argsort(-H[h, t])[:k1]) for t in range(len(TASKS))] for h in range(2)]
    out.append(f"\n## Overlap of each task's top 1% neurons ({k1}), share of neurons in common\n\n"
               "Diagonal: two random halves of the same task's build items (noise ceiling).\n\n")
    out.append("| | " + " | ".join(TASKS) + " |\n|---|" + "---|" * len(TASKS) + "\n")
    for a in range(len(TASKS)):
        cells = []
        for b in range(len(TASKS)):
            x, y = (halves[0][a], halves[1][a]) if a == b else (tops[a], tops[b])
            cells.append(f"{len(x & y) / k1:.2f}")
        out.append(f"| {TASKS[a]} | " + " | ".join(cells) + " |\n")

    # unsupervised: do items cluster by task without being told?
    mm = np.memmap(ATTR, dtype=np.float16, mode="r").reshape(n, -1)
    score = I.mean(0)
    keep = np.sort(np.argsort(-score)[:20000])
    X = np.concatenate([mm[s : s + 256][:, keep].astype(np.float32) for s in range(0, n, 256)])
    # Per-neuron scaling matters: ~10 neurons in layers 12-14 hold ~40% of
    # every item's attribution energy, whatever the task, and swamp PCA.
    # L2-per-item only: AMI with task 0.01. log|attr| z-scored per neuron:
    # 0.53 (signed z-scored 0.49, |attr| z-scored 0.49) on OLMo.
    X = np.log1p(np.abs(X) / np.median(np.abs(X[build]), 0).clip(1e-8))
    X = (X - X[build].mean(0)) / (X[build].std(0) + 1e-6)
    Z = PCA(64, random_state=0).fit(X[build]).transform(X)
    Z /= np.linalg.norm(Z, axis=1, keepdims=True)
    lab = KMeans(len(TASKS), n_init=10, random_state=0).fit_predict(Z)
    out.append(f"\n## Unsupervised clusters (k={len(TASKS)}) vs task\n\nAMI with task: **{ami(task, lab):.2f}** "
               "(1 = clusters are exactly the tasks, 0 = unrelated)\n\n")
    out.append("| cluster | " + " | ".join(TASKS) + " |\n|---|" + "---|" * len(TASKS) + "\n")
    for c in range(len(TASKS)):
        out.append(f"| {c} | " + " | ".join(str(int(((lab == c) & (task == t)).sum())) for t in TASKS) + " |\n")

    if ABLATE.exists():
        ab = json.loads(ABLATE.read_text())
        W_ = N // M_layers(N)
        out.append(f"\n## Critical neurons (removal alone breaks the model; excluded from all ablation sets)\n\n"
                   + (", ".join(f"layer {c // W_} #{c % W_}" for c in ab.get("critical", [])) or "none") + "\n")
        held = ab["heldout_ids"]
        ht = np.array([items[i].task for i in held])
        for k in KS:
            rand = [r for r in ab["runs"] if r["kind"] == "random" and r["k"] == k]
            rd = np.mean([np.array(r["delta"]) for r in rand], 0)
            for kind in ("specific", "important"):
                out.append(f"\n## Ablate each task's {kind} {k:.2%} of neurons: change in held-out log-prob\n\n"
                           "Rows: the task whose neurons were removed. Columns: the task scored. "
                           "Mean change per item (more negative = more damage); random sets of the same size in the last row.\n\n")
                out.append("| removed \\ scored | " + " | ".join(TASKS) + " | own vs others |\n|---|" + "---|" * (len(TASKS) + 1) + "\n")
                for r in [r for r in ab["runs"] if r["kind"] == kind and r["k"] == k]:
                    d = np.array(r["delta"])
                    per = [d[ht == t].mean() for t in TASKS]
                    own = per[TASKS.index(r["task"])]
                    oth = np.mean([p for t, p in zip(TASKS, per) if t != r["task"]])
                    out.append(f"| {r['task']} | " + " | ".join(f"{p:+.2f}" for p in per) + f" | {own:+.2f} vs {oth:+.2f} |\n")
                out.append("| random | " + " | ".join(f"{rd[ht == t].mean():+.2f}" for t in TASKS) + " | |\n")

    L = M_layers(N)
    specific = np.stack([I[t] - np.delete(I, t, 0).mean(0) for t in range(len(TASKS))])
    out.append(f"\n## Where each task's specific top 1% neurons sit (share per layer, {L} layers)\n\n")
    for t, name in enumerate(TASKS):
        lay = np.argsort(-specific[t])[:k1] // (N // L)
        h = np.bincount(lay, minlength=L) / k1
        out.append(f"- {name}: " + " ".join(f"{x:.2f}" for x in h) + "\n")

    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / "battery.md").write_text("".join(out))
    print("".join(out))


KEEP = DATA / "bat_keeponly.json"


def keeponly(fracs=(0.1, 0.2, 0.4, 0.6)):
    """Feasibility test for task experts: keep only a task's most important
    neurons (mean |attr| on its build items), mean-ablate the rest, score
    all held-out items. Compared with the globally important set and
    random sets of the same size. Critical neurons are always kept, so a
    set is not broken just by missing one of them. Reports mean target
    log-prob and next-token accuracy per task, next to the full model's."""
    items = load_items()
    I, _ = importance(items)
    tok, model = M.load()
    mu = torch.load(MEANS)
    L, W = M.n_neurons(model)
    N = L * W
    held = [i for i, it in enumerate(items) if it.split == "heldout"]
    hitems = [items[i] for i in held]
    ht = np.array([it.task for it in hitems])
    crit = json.loads(CRITICAL.read_text())["critical"] if CRITICAL.exists() else []
    lp0, acc0 = score(tok, model, hitems)
    res = {"model": NAME, "neurons": N, "critical": crit, "runs": [],
           "full": {t: [float(lp0[ht == t].mean()), float(acc0[ht == t].mean())] for t in TASKS}}
    print("full", res["full"], flush=True)
    rng = np.random.default_rng(0)
    G = I.mean(0)

    def go(name, f, order):
        n = int(f * N)
        keep = torch.zeros(N)
        keep[torch.from_numpy(np.asarray(order[:n]).copy())] = 1
        keep[crit] = 1
        ab = Ablation(model, keep.view(L, W), mu)
        try:
            lp, acc = score(tok, model, hitems, ablation=ab)
        finally:
            ab.remove()
        per = {t: [float(lp[ht == t].mean()), float(acc[ht == t].mean())] for t in TASKS}
        res["runs"].append({"set": name, "frac": f, "per": per})
        print(name, f, " ".join(f"{t}:{v[0]:+.2f}/{v[1]:.0%}" for t, v in per.items()), flush=True)
        KEEP.write_text(json.dumps(res, indent=1))

    for f in fracs:
        for t, name in enumerate(TASKS):
            go(name, f, np.argsort(-I[t]))
        go("global", f, np.argsort(-G))
        go("random", f, rng.permutation(N))


def baseline():
    """Score the held-out items with the unmodified current model: dense
    small models as the bar a pruned expert of the same size must clear."""
    items = load_items()
    tok, model = M.load()
    hitems = [it for it in items if it.split == "heldout"]
    ht = np.array([it.task for it in hitems])
    lp, acc = score(tok, model, hitems)
    nparams = sum(p.numel() for p in model.parameters())
    out = {"model": NAME, "params": nparams,
           "full": {t: [float(lp[ht == t].mean()), float(acc[ht == t].mean())] for t in TASKS}}
    (DATA / "bat_baseline.json").write_text(json.dumps(out, indent=1))
    print(out, flush=True)


def M_layers(N):
    from .config import MODEL_ID
    from transformers import AutoConfig
    return AutoConfig.from_pretrained(MODEL_ID).num_hidden_layers


if __name__ == "__main__":
    {"run": run, "ablate": ablate, "report": report, "keeponly": keeponly, "baseline": baseline}[sys.argv[1]]()
