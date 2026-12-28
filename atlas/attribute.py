"""Per-question neuron attribution.

For each question and each MLP neuron (l, n):

    A[l, n] = sum over positions t of (a_t - mu) * d(margin)/d(a_t)

where a_t is the neuron's activation at token t, mu its mean activation
(the value pruning pins it to), and margin = logit(model's chosen letter)
- mean(logits of the other three). It is a first-order estimate of how much
the model's confidence in its own answer drops if that neuron alone is
mean-ablated. Positive = the neuron supports the answer the model gives.

The target is the model's *own* answer, not the correct one, so nothing
downstream (clustering, neuron-set selection) ever sees the answer key.
Right/wrong is recorded separately and only used to score pruned models.

    python -m atlas.attribute means     # mu from 300 build questions
    python -m atlas.attribute run       # all questions -> data/attr.f16 (resumable)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import model as M
from .data import load_mmlu
from .prompting import prompt

DATA = Path("data")
MEANS = DATA / "neuron_means.pt"
ATTR = DATA / "attr.f16"          # memmap [n_questions, layers*width] float16
ANSWERS = DATA / "answers.npz"     # logits [n,4], done mask
BATCH = 2  # 4 OOMs on 6 GB during backward


@torch.no_grad()
def compute_means(tok, model, qs, n=300):
    """Per-neuron mean activation over every real (non-pad) token of n build prompts."""
    L, W = M.n_neurons(model)
    tot = torch.zeros(L, W, dtype=torch.float64, device=model.device)
    count = 0
    mask_holder = {}

    def mk(li):
        def hook(mod, args):
            x = args[0].double() * mask_holder["m"]
            tot[li] += x.sum((0, 1))
        return hook

    hs = [p.register_forward_pre_hook(mk(i)) for i, p in enumerate(M.mlp_layers(model))]
    build = [q for q in qs if q.split == "build"][:n]
    for i in range(0, len(build), BATCH):
        enc = tok([prompt(q) for q in build[i : i + BATCH]], return_tensors="pt", padding=True).to(model.device)
        mask_holder["m"] = enc.attention_mask[..., None].double()
        count += enc.attention_mask.sum().item()
        model(**enc, logits_to_keep=1)
    for h in hs:
        h.remove()
    mu = (tot / count).float().cpu()
    torch.save(mu, MEANS)
    print("means over", count, "tokens; |mu| mean", mu.abs().mean().item())


def attribute_batch(tok, model, prompts, mu, ids):
    """Returns (attr [B, L*W] float32 cpu, letter logits [B,4] float32 cpu)."""
    enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
    acts = []

    def pre(mod, args):
        a = args[0]
        a.retain_grad()
        acts.append(a)

    # Make the graph start at the embeddings so gradients reach every layer
    # through every path (detaching per layer would drop paths through
    # later MLPs).
    emb = model.model.embed_tokens.register_forward_hook(lambda m, i, o: o.requires_grad_())
    hs = [p.register_forward_pre_hook(pre) for p in M.mlp_layers(model)]
    try:
        logits = model(**enc, logits_to_keep=1).logits[:, -1, ids].float()  # [B,4]
        pred = logits.argmax(1)
        chosen = logits.gather(1, pred[:, None]).squeeze(1)
        others = (logits.sum(1) - chosen) / 3
        margin = chosen - others
        # fp16 backward: scale up so small gradients don't flush to zero
        (margin.sum() * 256.0).backward()
        mask = enc.attention_mask[..., None].float()
        out = []
        for li, a in enumerate(acts):
            g = a.grad.float() / 256.0
            d = (a.detach().float() - mu[li].to(a.device)) * g * mask
            out.append(d.sum(1))  # [B, W]
        attr = torch.cat(out, 1).cpu()
    finally:
        emb.remove()
        for h in hs:
            h.remove()
    return attr, logits.detach().cpu()


def run(tok, model, qs):
    L, W = M.n_neurons(model)
    mu = torch.load(MEANS).to(model.device)
    ids = M.letter_ids(tok)
    n = len(qs)
    mm = np.memmap(ATTR, dtype=np.float16, mode="r+" if ATTR.exists() else "w+", shape=(n, L * W))
    if ANSWERS.exists():
        z = np.load(ANSWERS)
        logits, done = z["logits"], z["done"]
    else:
        logits, done = np.zeros((n, 4), np.float32), np.zeros(n, bool)
    todo = [i for i in range(n) if not done[i]]
    # sort by length so padding is small
    todo.sort(key=lambda i: len(qs[i].prompt))
    t0 = time.time()
    for bi in range(0, len(todo), BATCH):
        idx = todo[bi : bi + BATCH]
        oom = False
        try:
            a, lg = attribute_batch(tok, model, [prompt(qs[i]) for i in idx], mu, ids)
        except torch.OutOfMemoryError:
            oom = True
        if oom:
            # The longest prompts don't fit two at a time. Retry one by one
            # *outside* the except block: inside it, the traceback keeps the
            # failed batch's tensors alive and the retry OOMs too.
            torch.cuda.empty_cache()
            parts = [attribute_batch(tok, model, [prompt(qs[i])], mu, ids) for i in idx]
            a, lg = torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])
        if not torch.isfinite(a).all():
            raise RuntimeError(f"non-finite attribution in batch {idx}")
        mm[idx] = a.clamp(-65000, 65000).numpy().astype(np.float16)
        logits[idx], done[idx] = lg.numpy(), True
        if (bi // BATCH) % 250 == 0:
            mm.flush()
            np.savez(ANSWERS, logits=logits, done=done)
            r = (bi + len(idx)) / (time.time() - t0)
            print(f"{done.sum()}/{n}  {r:.1f} q/s  eta {(len(todo)-bi)/r/60:.0f} min", flush=True)
    mm.flush()
    np.savez(ANSWERS, logits=logits, done=done)
    print("done", done.sum())


def main():
    DATA.mkdir(exist_ok=True)
    qs = load_mmlu()
    tok, model = M.load()
    if sys.argv[1] == "means":
        compute_means(tok, model, qs)
    elif sys.argv[1] == "run":
        run(tok, model, qs)


if __name__ == "__main__":
    main()
