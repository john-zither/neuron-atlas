"""Model loading, answer scoring, and access to MLP neurons.

A "neuron" here is one channel of the MLP hidden layer: the input to
`mlp.down_proj`, i.e. act(gate(x)) * up(x). OLMo-2-1B has 16 layers x 8192
such channels = 131,072 neurons. Each neuron's only effect on the model is
through its column of down_proj, which makes it a clean unit to ablate.
"""
from __future__ import annotations

import time
import contextlib

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .data import LETTERS

from .config import MODEL_ID  # noqa: E402  (chosen by ATLAS_MODEL)


def load(dtype=torch.float16, device="cuda"):
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return tok, model


def letter_ids(tok) -> list[int]:
    ids = [tok.encode(" " + L, add_special_tokens=False) for L in LETTERS]
    assert all(len(i) == 1 for i in ids), ids
    return [i[0] for i in ids]


def mlp_layers(model):
    return [layer.mlp.down_proj for layer in model.model.layers]


def n_neurons(model) -> tuple[int, int]:
    d = mlp_layers(model)[0]
    return len(mlp_layers(model)), d.in_features


@torch.no_grad()
def option_logits(tok, model, prompts: list[str], batch_size: int = 8, verbose: bool = False) -> torch.Tensor:
    """Logits of ' A'..' D' at the last position, shape [n, 4], float32 on CPU."""
    ids = letter_ids(tok)
    # Sort by length so each batch pads to similar lengths; unsorted batches
    # pad short prompts to the longest one and ran ~10x slower on the 2060.
    lens = [len(p) for p in prompts]
    order = sorted(range(len(prompts)), key=lens.__getitem__)
    out = torch.empty(len(prompts), 4)
    t0 = time.time()
    with torch.inference_mode():
        for b, i in enumerate(range(0, len(prompts), batch_size)):
            sel = order[i : i + batch_size]
            enc = tok([prompts[j] for j in sel], return_tensors="pt", padding=True).to(model.device)
            logits = model(**enc, logits_to_keep=1).logits[:, -1, :]
            out[sel] = logits[:, ids].float().cpu()
            if verbose and b % 500 == 0:
                print(f"  {i}/{len(prompts)} prompts, {time.time()-t0:.0f}s", flush=True)
    return out


def content_logits(tok, model, qs, prompt_fn, batch_size: int = 8) -> torch.Tensor:
    """Ask each question in all 4 option rotations and average the logits
    per option *content*. Returns [n, 4, 4] (rotation, content index).
    The model's letter-free answer is argmax of .mean(1)."""
    prompts = [prompt_fn(q.rotated(r)) for q in qs for r in range(4)]
    L = option_logits(tok, model, prompts, batch_size, verbose=len(prompts) > 2000).view(len(qs), 4, 4)  # [q, r, letter]
    # content i sits at letter (i + r) % 4 in rotation r
    idx = torch.tensor([[(i + r) % 4 for i in range(4)] for r in range(4)])
    return torch.gather(L, 2, idx.expand(len(qs), 4, 4))


@contextlib.contextmanager
def keep_only(model, keep: torch.Tensor | None, mean: torch.Tensor):
    """Mean-ablate every MLP neuron not in `keep`.

    keep: bool [layers, width] (True = neuron stays live), or None for no-op.
    mean: [layers, width] per-neuron mean activation, the value an ablated
          neuron is pinned to. Mean (not zero) ablation keeps the residual
          stream on-distribution, so a pruned model fails because it lost
          information, not because it got an input it has never seen.
    """
    if keep is None:
        yield
        return
    handles = []
    for li, proj in enumerate(mlp_layers(model)):
        k = keep[li].to(proj.weight.device, proj.weight.dtype)
        m = (mean[li].to(proj.weight.device, proj.weight.dtype)) * (1 - k)

        def hook(mod, args, k=k, m=m):
            return (args[0] * k + m,)

        handles.append(proj.register_forward_pre_hook(hook))
    try:
        yield
    finally:
        for h in handles:
            h.remove()
