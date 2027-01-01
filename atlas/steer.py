"""Steering with task neurons: do the 'German' and 'code' neurons *cause* those behaviours?

The ablation tests showed that removing a task's specific neurons hurts
that task. This tests the other direction: push only those neurons
toward their task state while the model writes something else, and see
whether the output changes kind.

For a task t (German or code) and a source s (English prose, or German
for the reverse), each neuron's mean activation on t's and s's build
items gives a difference d = mean_t - mean_s. While the model generates,
neurons in the set S get a_n + alpha * d_n added at every position (the
first token, an attention sink, is left alone). alpha = 1 shifts the set
by exactly the average gap between the two tasks.

  S = specific : the task's specific top 1% (as in the ablation tests)
  S = random   : 1% uniform neurons, shifted by *their own* d. Same
                 size, same kind of shift; if this works as well, there
                 is nothing special about the specific set.
  S = random-norm : the same random neurons, their shift rescaled to the
                 specific set's total size (L2 norm), so a failure is not
                 just a smaller push.

Directions (prompts are held-out battery items, never used to pick neurons):
  en->de   English Wikipedia openings, German set     success = langdetect says 'de'
  de->en   German Wikipedia openings, German set, -d  success = langdetect says 'en'
  en->code English Wikipedia openings, code set       success = generated lines that parse as Python

Fluency is checked by a model from another family (judge pass): mean
log-prob per character of the generated text. Gibberish in the target
language would not count as steering.

  ATLAS_MODEL=<m> python -m atlas.steer run
  python -m atlas.steer judge      # all models' generations, one judge each
  python -m atlas.steer report
"""
from __future__ import annotations

import ast
import json
import os
import sys

import numpy as np
import torch

from . import model as M
from . import tasks as T
from .battery import TASKS, load_items
from .config import DATA, NAME

ALPHAS = (0.0, 0.5, 1.0, 2.0, 4.0)
FRAC = 0.01
NEW = 48
OUTF = DATA / "steer.json"
MODELS = ["olmo2-1b", "smollm2-1.7b", "qwen2.5-1.5b", "falcon3-1b"]


@torch.no_grad()
def task_means(tok, model, items):
    """[task, L, W] mean activation over each task's build items (body tokens)."""
    path = DATA / "steer_taskmeans.pt"
    if path.exists():
        return torch.load(path)
    L, W = M.n_neurons(model)
    tot = torch.zeros(len(TASKS), L, W, dtype=torch.float64, device=model.device)
    cnt = torch.zeros(len(TASKS), dtype=torch.float64)
    holder = {}

    def mk(li):
        def hook(mod, args):
            x = args[0].double() * holder["m"]  # [B, T, W]
            for b, ti in enumerate(holder["t"]):
                tot[ti, li] += x[b].sum(0)
        return hook

    hs = [p.register_forward_pre_hook(mk(i)) for i, p in enumerate(M.mlp_layers(model))]
    build = [it for it in items if it.split == "build"]
    for s in range(0, len(build), 8):
        batch = build[s: s + 8]
        enc, _ = T.encode(tok, batch, model.device)
        m = T.body_mask(enc).double()
        holder["m"], holder["t"] = m, [TASKS.index(it.task) for it in batch]
        for b, ti in enumerate(holder["t"]):
            cnt[ti] += m[b].sum().item()
        model(**enc, logits_to_keep=1)
    for h in hs:
        h.remove()
    out = (tot / cnt.to(tot.device)[:, None, None]).float().cpu()
    torch.save(out, path)
    return out


class Steer:
    """Add vec [L, W] to the down_proj input at every position except each
    sequence's first real token (prefill) — new tokens always get it."""

    def __init__(self, model, vec):
        self.first = None  # [B, T, 1] mask: 0 at pad and first real token
        self.hs = []
        for li, proj in enumerate(M.mlp_layers(model)):
            v = vec[li].to(proj.weight.device, proj.weight.dtype)
            if not bool(v.any()):
                continue

            def hook(mod, args, v=v):
                x = args[0]
                if x.shape[1] > 1 and self.first is not None and self.first.shape[1] == x.shape[1]:
                    return (x + v * self.first.to(x.dtype),)
                return (x + v,)

            self.hs.append(proj.register_forward_pre_hook(hook))

    def remove(self):
        for h in self.hs:
            h.remove()


@torch.no_grad()
def generate(tok, model, prompts, steer=None, bs=16):
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out = [None] * len(prompts)
    for s in range(0, len(order), bs):
        sel = order[s: s + bs]
        enc = tok([prompts[i] for i in sel], return_tensors="pt", padding=True).to(model.device)
        if steer is not None:
            steer.first = T.body_mask(enc)
        g = model.generate(**enc, max_new_tokens=NEW, do_sample=False, pad_token_id=tok.pad_token_id)
        for j, i in enumerate(sel):
            out[i] = tok.decode(g[j, enc.input_ids.shape[1]:], skip_special_tokens=True)
    return out


def lang(text):
    from langdetect import DetectorFactory, detect
    DetectorFactory.seed = 0
    try:
        return detect(text)
    except Exception:
        return "?"


def code_share(text):
    """Share of non-empty lines that parse as Python and contain a code symbol
    (so a bare word like 'Hello' does not count). Lines opening a block get
    a 'pass' body so they can parse alone."""
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    if not lines:
        return 0.0
    good = 0
    for l in lines:
        if not any(c in l for c in "=()[]{}:"):
            continue
        src = l + ("\n    pass" if l.endswith(":") else "")
        try:
            ast.parse(src)
            good += 1
        except SyntaxError:
            pass
    return good / len(lines)


def run():
    items = load_items()
    I, _ = T.importance(items)
    tok, model = M.load()
    L, W = M.n_neurons(model)
    N = L * W
    crit = json.loads(T.CRITICAL.read_text())["critical"] if T.CRITICAL.exists() else []
    tm = task_means(tok, model, items).view(len(TASKS), N)
    spec = np.stack([I[t] - np.delete(I, t, 0).mean(0) for t in range(len(TASKS))])
    spec[:, crit] = -np.inf
    k = int(FRAC * N)
    allowed = np.setdiff1d(np.arange(N), crit)
    rnd = np.random.default_rng(0).choice(allowed, k, replace=False)
    held = [it for it in items if it.split == "heldout"]
    # Wikipedia openings: the context only (the continuation is what we let the model write)
    en = [it.context for it in held if it.task == "english"]
    de = [it.context for it in held if it.task == "german"]
    ti = {t: TASKS.index(t) for t in TASKS}
    dirs = {
        "en->de": (en, "german", tm[ti["german"]] - tm[ti["english"]]),
        "de->en": (de, "german", tm[ti["english"]] - tm[ti["german"]]),
        "en->code": (en, "code", tm[ti["code"]] - tm[ti["english"]]),
    }
    res = json.loads(OUTF.read_text()) if OUTF.exists() else {"model": NAME, "runs": []}
    done = {(r["dir"], r["set"], r["alpha"]) for r in res["runs"]}
    for dname, (prompts, task, diff) in dirs.items():
        sp = np.argsort(-spec[ti[task]])[:k]
        sp_norm = float(diff[sp].norm())
        sets = {"specific": sp, "random": rnd, "random-norm": rnd}
        for sname, idx in sets.items():
            for a in ALPHAS:
                if (dname, sname, a) in done or (a == 0 and sname != "specific"):
                    continue
                vec = torch.zeros(N)
                vec[idx] = a * diff[idx]
                if sname == "random-norm":  # same total push as the specific set
                    vec[idx] *= sp_norm / float(diff[idx].norm())
                st = Steer(model, vec.view(L, W)) if a else None
                try:
                    gens = generate(tok, model, prompts, st)
                finally:
                    if st:
                        st.remove()
                if dname == "en->code":
                    succ = [code_share(g) for g in gens]
                else:
                    want = "de" if dname == "en->de" else "en"
                    succ = [float(lang(g) == want) for g in gens]
                res["runs"].append(dict(dir=dname, set=sname, alpha=a, n=len(idx),
                                        norm=float(vec.norm()), success=float(np.mean(succ)),
                                        prompts=prompts, gens=gens))
                print(f"{dname:9s} {sname:8s} a={a:<4} success {np.mean(succ):.0%}  e.g. {gens[0][:70]!r}", flush=True)
                OUTF.write_text(json.dumps(res))


@torch.no_grad()
def judge():
    """Mean log-prob per character of each generation given its prompt,
    under a model of another family (Qwen2.5-1.5B; SmolLM2-1.7B for Qwen)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from .config import MODELS as IDS
    from .config import data_dir
    for jname in ("qwen2.5-1.5b", "smollm2-1.7b"):
        targets = [m for m in MODELS_STEERED() if (m == "qwen2.5-1.5b") == (jname == "smollm2-1.7b")]
        if not targets:
            continue
        tok = AutoTokenizer.from_pretrained(IDS[jname])
        tok.padding_side = "right"
        jm = AutoModelForCausalLM.from_pretrained(IDS[jname], dtype=torch.float16).cuda().eval()
        for m in targets:
            f = data_dir(m) / "steer.json"
            res = json.loads(f.read_text())
            for r in res["runs"]:
                if "fluency" in r:
                    continue
                vals = []
                for p, g in zip(r["prompts"], r["gens"]):
                    if not g.strip():
                        vals.append(float("nan"))
                        continue
                    pi = tok(p, add_special_tokens=False).input_ids[-200:]
                    gi = tok(g, add_special_tokens=False).input_ids
                    x = torch.tensor([pi + gi]).cuda()
                    lp = torch.log_softmax(jm(input_ids=x).logits[0, len(pi) - 1:-1].float(), -1)
                    s = lp.gather(1, x[0, len(pi):, None]).sum().item()
                    vals.append(s / max(len(g), 1))
                r["fluency"] = float(np.nanmean(vals))
                print(m, r["dir"], r["set"], r["alpha"], f"{r['fluency']:.3f}", flush=True)
            f.write_text(json.dumps(res))
        del jm
        torch.cuda.empty_cache()


def MODELS_STEERED():
    from .config import data_dir
    return [m for m in MODELS if (data_dir(m) / "steer.json").exists()]


def report():
    from .config import data_dir
    lines = ["# Steering with task neurons", "",
             "Success: share of generations in the target language (langdetect), or share of",
             "generated lines that parse as Python. Fluency: judge model's log-prob per",
             "character (higher = more natural; another family judges each model).", ""]
    for m in MODELS_STEERED():
        res = json.loads((data_dir(m) / "steer.json").read_text())
        lines += [f"## {m}", "", "| direction | set | " + " | ".join(f"a={a:g}" for a in ALPHAS) + " |",
                  "|---|---|" + "---|" * len(ALPHAS)]
        for d in ("en->de", "de->en", "en->code"):
            base = next((r for r in res["runs"] if r["dir"] == d and r["alpha"] == 0), None)
            for sname in ("specific", "random", "random-norm"):
                cells = []
                for a in ALPHAS:
                    r = base if a == 0 else next((r for r in res["runs"] if r["dir"] == d and r["set"] == sname and r["alpha"] == a), None)
                    if r is None:
                        cells.append("")
                        continue
                    fl = f" ({r['fluency']:.2f})" if "fluency" in r else ""
                    cells.append(f"{r['success']:.0%}{fl}")
                lines.append(f"| {d} | {sname} | " + " | ".join(cells) + " |")
        lines.append("")
        ex = [r for r in res["runs"] if r["set"] == "specific" and r["alpha"] in (0.0, 4.0)]
        lines += ["Examples (first prompt, alpha 0 vs 4, specific set):", ""]
        for r in ex:
            lines.append(f"- {r['dir']} a={r['alpha']:g}: `{r['gens'][0][:120]!r}`")
        lines.append("")
    out = "\n".join(lines)
    from pathlib import Path
    Path("runs/steer.md").write_text(out)
    print(out)


def distinct2(g):
    """Share of distinct word bigrams: low means the output loops. Needed
    because the judge scores repetitive gibberish as fluent (predictable)."""
    import re
    w = re.findall(r"\w+", g.lower())
    b = list(zip(w, w[1:]))
    return len(set(b)) / len(b) if len(b) >= 3 else 0.0


def summary():
    """results/steer_summary.json: per model, direction, set and alpha the
    success rate, distinct-bigram share and judge fluency, plus examples."""
    from pathlib import Path
    from .config import data_dir
    out = {}
    for m in MODELS_STEERED():
        res = json.loads((data_dir(m) / "steer.json").read_text())
        rows = []
        for r in res["runs"]:
            row = {k: r[k] for k in ("dir", "set", "alpha", "n", "norm", "success")}
            row["distinct2"] = float(np.mean([distinct2(g) for g in r["gens"]]))
            row["fluency"] = r.get("fluency")
            if r["set"] == "specific" and r["alpha"] in (0.0, 1.0):
                row["examples"] = [dict(prompt_end=p[-100:], output=g) for p, g in zip(r["prompts"][:6], r["gens"][:6])]
            rows.append(row)
        out[m] = rows
    Path("results/steer_summary.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    {"run": run, "judge": judge, "report": report, "summary": summary}[sys.argv[1]]()
