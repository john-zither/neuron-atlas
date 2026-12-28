"""Per-question neuron attribution, with the answer letter cancelled out.

For each question and each MLP neuron (l, n):

    A[l, n] = sum over positions t of (a_t - mu) * d(margin)/d(a_t)

where a_t is the neuron's activation at token t, mu its mean activation
(the value pruning pins it to), and margin = logit(letter of the model's
chosen option) - mean(logits of the other three). It is a first-order
estimate of how much the model's confidence in its own answer drops if that
neuron alone is mean-ablated.

Letter cancellation. The first version scored only the original option
order. k-means on those vectors at k=4 and k=8 simply recovered which
letter the model had picked, with zero errors, and for the median neuron
22% of its attribution variance was explained by the letter alone, in
every layer. The gradient of a letter's logit points a different way for
" A" than for " C", so the letter is mixed into every neuron's score.
Now every question is asked in all 4 cyclic option rotations:
  * the model's answer is the option *content* with the highest mean logit
    over the rotations (letter-debiased, still label-free);
  * attribution is computed in each rotation for the letter that content
    sits under, and the four are averaged. Each letter now contributes
    equally to every question.

The target is the model's own answer, never the correct one: clustering and
neuron-set selection never see the answer key. Right/wrong is recorded
separately and used only to score pruned models.

    python -m atlas.attribute means     # mu from 300 build questions
    python -m atlas.attribute answers   # 4-rotation answers, forward only
    python -m atlas.attribute run       # attributions -> data/attr_rot.f16 (resumable)
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import model as M
from .config import DATA, DEFAULT, NAME, compare_qids
from .data import load_mmlu
from .prompting import prompt

MEANS = DATA / "neuron_means.pt"
ATTR = DATA / "attr_rot.f16"         # memmap [n_questions, layers*width] float16
ANSWERS = DATA / "answers_rot.npz"   # logits [n,4] (content order, rotation-mean), logits_rot [n,4,4]
DONE = DATA / "attr_rot_done.npy"
QIDS = DATA / "qids.npy"           # MMLU row of each memmap row (comparison models use a subset)
BATCH = 2  # rotations per backward pass; 4 OOMs on 6 GB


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
    for i in range(0, len(build), 4):
        enc = tok([prompt(q) for q in build[i : i + 4]], return_tensors="pt", padding=True).to(model.device)
        mask_holder["m"] = enc.attention_mask[..., None].double()
        count += enc.attention_mask.sum().item()
        model(**enc, logits_to_keep=1)
    for h in hs:
        h.remove()
    mu = (tot / count).float().cpu()
    torch.save(mu, MEANS)
    print("means over", count, "tokens; |mu| mean", mu.abs().mean().item())


def attribute_batch(tok, model, prompts, mu, ids, targets=None):
    """Attribution for each prompt towards letter targets[i] (default: the
    prompt's own argmax letter). Returns (attr [B, L*W] float32 cpu,
    letter logits [B,4] float32 cpu)."""
    enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
    acts = []

    def pre(mod, args):
        a = args[0]
        a.retain_grad()
        acts.append(a)

    # Root the graph at the embeddings so gradients reach every layer
    # through every path (detaching per layer would drop paths through
    # later MLPs).
    emb = model.model.embed_tokens.register_forward_hook(lambda m, i, o: o.requires_grad_())
    hs = [p.register_forward_pre_hook(pre) for p in M.mlp_layers(model)]
    try:
        logits = model(**enc, logits_to_keep=1).logits[:, -1, ids].float()  # [B,4]
        tgt = logits.argmax(1) if targets is None else torch.tensor(targets, device=logits.device)
        chosen = logits.gather(1, tgt[:, None]).squeeze(1)
        margin = chosen - (logits.sum(1) - chosen) / 3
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


def answers(tok, model, qs):
    t0 = time.time()
    C = M.content_logits(tok, model, qs, prompt, batch_size=8)
    np.savez(ANSWERS, logits=C.mean(1).numpy(), logits_rot=C.numpy())
    pred = C.mean(1).argmax(1).numpy()
    ans = np.array([q.answer for q in qs])
    first = C[:, 0].argmax(1).numpy()
    print(f"{len(qs)} questions x 4 rotations in {(time.time()-t0)/60:.0f} min")
    print(f"accuracy: rotation-mean {np.mean(pred == ans):.3f}, original order only {np.mean(first == ans):.3f}")


def attribute_question(tok, model, q, content, mu, ids):
    """Mean attribution over the 4 rotations towards option `content`."""
    jobs = [(prompt(q.rotated(r)), (content + r) % 4) for r in range(4)]
    total = None
    for i in range(0, 4, BATCH):
        chunk = jobs[i : i + BATCH]
        oom = False
        try:
            a, _ = attribute_batch(tok, model, [p for p, _ in chunk], mu, ids, [t for _, t in chunk])
        except torch.OutOfMemoryError:
            oom = True
        if oom:
            # The longest prompts don't fit two at a time. Retry one by one
            # *outside* the except block: inside it, the traceback keeps the
            # failed batch's tensors alive and the retry OOMs too.
            torch.cuda.empty_cache()
            a = torch.cat([attribute_batch(tok, model, [p], mu, ids, [t])[0] for p, t in chunk])
        s = a.sum(0)
        total = s if total is None else total + s
    return total / 4


def run(tok, model, qs):
    L, W = M.n_neurons(model)
    mu = torch.load(MEANS).to(model.device)
    ids = M.letter_ids(tok)
    pred = np.load(ANSWERS)["logits"].argmax(1)
    n = len(qs)
    mm = np.memmap(ATTR, dtype=np.float16, mode="r+" if ATTR.exists() else "w+", shape=(n, L * W))
    done = np.load(DONE) if DONE.exists() else np.zeros(n, bool)
    todo = sorted((i for i in range(n) if not done[i]), key=lambda i: len(qs[i].prompt))
    t0 = time.time()
    for j, i in enumerate(todo):
        a = attribute_question(tok, model, qs[i], int(pred[i]), mu, ids)
        if not torch.isfinite(a).all():
            raise RuntimeError(f"non-finite attribution for question {i}")
        mm[i] = a.clamp(-65000, 65000).numpy().astype(np.float16)
        done[i] = True
        if j % 250 == 0 or j == len(todo) - 1:
            mm.flush()
            # write-then-rename: a shutdown mid-save must not corrupt the
            # checkpoint (the job is routinely stopped and resumed)
            np.save(DONE.with_suffix(".tmp.npy"), done)
            os.replace(DONE.with_suffix(".tmp.npy"), DONE)
            r = (j + 1) / (time.time() - t0)
            print(f"{done.sum()}/{n}  {r:.2f} q/s  eta {(len(todo)-j)/r/60:.0f} min", flush=True)
    print("done", done.sum())


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    qs = load_mmlu()
    if NAME != DEFAULT:
        keep = compare_qids(qs)
        qs = [qs[i] for i in keep]
    np.save(QIDS, np.array([q.qid for q in qs]))
    tok, model = M.load()
    {"means": compute_means, "answers": answers, "run": run}[sys.argv[1]](tok, model, qs)


if __name__ == "__main__":
    main()
