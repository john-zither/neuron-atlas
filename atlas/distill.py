"""Can a pruned code expert, retrained by distillation, beat a dense small model?

Section 3 of the README found that SmolLM2-1.7B cut down to its code
neurons (no retraining) loses badly to the dense SmolLM2-360M. The
pruning literature says recovery training is what makes pruning work.
This tests that at small scale, with a fair control:

  student "code"   : SmolLM2-1.7B with only its top 10% code neurons kept
                     (~0.62B parameters; removed neurons folded into a
                     down_proj bias, so step 0 equals mean ablation)
  student "global" : same size, globally important neurons instead
                     (does choosing *code* neurons matter?)
  control "360m"   : dense SmolLM2-360M

All are distilled from the same teacher (the full SmolLM2-1.7B; same
tokenizer for all) on the same tokens of real GitHub Python
(codeparrot-clean-valid), decontaminated against the eval problems.
Only MLP weights and norms train (6 GB GPU); that gives the 360M more
trainable weights (0.24B) than the students (0.12B).

Eval, never trained on:
  - pass@1 (greedy) on HumanEval + MBPP test problems, run against their
    unit tests; problems in the battery's build split (used to pick the
    code neurons) are reported separately
  - held-out next-token loss on codeparrot files
  - the battery's held-out items on all 7 tasks (what the expert lost)

  python -m atlas.distill data [ntok]     # tokenise + decontaminate
  python -m atlas.distill teacher         # top-32 teacher log-probs, resumable
  python -m atlas.distill train NAME      # NAME in code, global, 360m
  python -m atlas.distill eval NAME [ckpt]   # NAME also: teacher, init-code, init-global, 360m-base
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

OUT = Path("data/distill")
RUNS = Path("runs/distill")
TEACHER = "HuggingFaceTB/SmolLM2-1.7B"
DENSE = "HuggingFaceTB/SmolLM2-360M"
SRC = Path("data/smollm2-1.7b")  # battery attribution of the teacher
SEQ = 512
TOPK = 32
KEEP_FRAC = 0.10
VAL_SEQS = 400


# ---------------------------------------------------------------- eval problems

def problems():
    """HumanEval + MBPP test problems with prompt, test code, and whether
    the problem was a battery build item (used to choose code neurons)."""
    from datasets import load_dataset
    from .battery import MAX_CONTEXT, load_items
    build_ctx = {it.context for it in load_items() if it.task == "code" and it.split == "build"}
    out = []
    for r in load_dataset("openai/openai_humaneval", split="test"):
        p = r["prompt"]
        out.append(dict(id=r["task_id"], src="humaneval", prompt=p,
                        test=r["test"] + f"\ncheck({r['entry_point']})\n",
                        ref=r["canonical_solution"], build=p[-MAX_CONTEXT:] in build_ctx))
    for r in load_dataset("google-research-datasets/mbpp", "full", split="test"):
        lines = r["code"].replace("\r\n", "\n").split("\n")
        head = next((i for i, l in enumerate(lines) if l.startswith("def ")), None)
        if head is None or head + 1 >= len(lines):
            continue
        # same prompt shape as the battery: imports/helpers + signature + task as docstring
        ctx = "\n".join(lines[: head + 1]) + f'\n    """{r["text"].strip()}"""\n'  # battery's form
        body = lines[head + 1]
        ind = body[: len(body) - len(body.lstrip())] or "    "
        prompt = "\n".join(lines[: head + 1]) + f'\n{ind}"""{r["text"].strip()}"""\n'  # indent as the solution
        test = "\n".join(r["test_setup_code"].splitlines() + r["test_list"]) + "\n"
        out.append(dict(id=f"mbpp/{r['task_id']}", src="mbpp", prompt=prompt, test=test,
                        ref="\n".join(lines[head + 1:]), build=ctx[-MAX_CONTEXT:] in build_ctx))
    return out


# ---------------------------------------------------------------- data

def _shingles(text, n=8):
    w = re.findall(r"\w+", text)
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def data(ntok=40_000_000):
    """Pack codeparrot-clean-valid files (EOS-separated) into SEQ+1-token rows.
    A file is dropped if it shares any 8-word shingle with an eval problem's
    prompt+solution, after removing shingles that occur in 10+ problems
    (boilerplate like 'for i in range len')."""
    from collections import Counter
    from datasets import load_dataset
    from transformers import AutoTokenizer
    OUT.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(TEACHER)
    cnt = Counter()
    per = [_shingles(p["prompt"] + p["ref"]) for p in problems()]
    for s in per:
        cnt.update(s)
    bad = {s for s in cnt if cnt[s] < 10}
    print(f"{len(bad)} eval shingles", flush=True)
    ds = load_dataset("codeparrot/codeparrot-clean-valid", split="train", streaming=True)
    rows = (ntok // SEQ) + VAL_SEQS
    arr = np.lib.format.open_memmap(OUT / "tokens.npy", mode="w+", dtype=np.uint16, shape=(rows, SEQ + 1))
    buf, r, seen, dropped, t0 = [], 0, 0, 0, time.time()
    for ex in ds:
        if ex["autogenerated"] or ex["alpha_frac"] < 0.25:
            continue
        seen += 1
        if _shingles(ex["content"]) & bad:
            dropped += 1
            continue
        buf.extend(tok(ex["content"], add_special_tokens=False).input_ids + [tok.eos_token_id])
        while len(buf) >= SEQ + 1 and r < rows:
            arr[r] = buf[: SEQ + 1]
            buf = buf[SEQ + 1:]
            r += 1
        if r >= rows:
            break
        if seen % 2000 == 0:
            print(f"  {seen} files, {r}/{rows} rows, dropped {dropped}, {time.time()-t0:.0f}s", flush=True)
    arr.flush()
    meta = dict(rows=r, files=seen, dropped=dropped, seq=SEQ, val_rows=VAL_SEQS)
    (OUT / "meta.json").write_text(json.dumps(meta))
    print(meta)


def tokens():
    a = np.load(OUT / "tokens.npy", mmap_mode="r")
    n = json.loads((OUT / "meta.json").read_text())["rows"]
    return a[: n - VAL_SEQS], a[n - VAL_SEQS: n]


# ---------------------------------------------------------------- teacher

@torch.no_grad()
def teacher(bs=4):
    """Top-32 next-token log-probs of the teacher at every training position."""
    from transformers import AutoModelForCausalLM
    tr, _ = tokens()
    n = len(tr)
    mode = "r+" if (OUT / "top_i.npy").exists() else "w+"
    ti = np.lib.format.open_memmap(OUT / "top_i.npy", mode=mode, dtype=np.uint16, shape=(n, SEQ, TOPK))
    tv = np.lib.format.open_memmap(OUT / "top_v.npy", mode=mode, dtype=np.float16, shape=(n, SEQ, TOPK))
    done_f = OUT / "teacher_done.txt"
    start = int(done_f.read_text()) if done_f.exists() else 0
    model = AutoModelForCausalLM.from_pretrained(TEACHER, dtype=torch.float16).cuda().eval()
    t0 = time.time()
    for s in range(start, n, bs):
        x = torch.from_numpy(tr[s: s + bs, :SEQ].astype(np.int64)).cuda()
        lg = model(input_ids=x).logits  # fp16 [B, T, V]
        v, i = lg.topk(TOPK, -1)
        # log-softmax one row at a time: a float copy of the whole batch's logits ran out of memory
        lse = torch.stack([torch.logsumexp(lg[b].float(), -1) for b in range(len(lg))])
        v = v.float() - lse[..., None]
        del lg
        ti[s: s + bs] = i.cpu().numpy().astype(np.uint16)
        tv[s: s + bs] = v.cpu().numpy().astype(np.float16)
        if (s // bs) % 400 == 0:
            ti.flush(); tv.flush()
            done_f.write_text(str(s + bs))
            el = time.time() - t0
            rate = (s + bs - start) * SEQ / max(el, 1)
            print(f"  teacher {s+bs}/{n} rows, {rate:.0f} tok/s, eta {(n-s)*SEQ/rate/3600:.1f} h", flush=True)
    ti.flush(); tv.flush()
    done_f.write_text(str(n))


# ---------------------------------------------------------------- models

def _keep_sets():
    """Per-layer indices of kept neurons for the 'code' and 'global' students."""
    from . import tasks
    from .battery import TASKS, load_items
    tasks.ATTR = SRC / "bat_attr.f16"
    I, _ = tasks.importance(load_items())
    L = 24
    W = I.shape[1] // L
    crit = json.loads((SRC / "bat_critical.json").read_text())["critical"]
    out = {}
    for name, score in (("code", I[TASKS.index("code")]), ("global", I.mean(0))):
        n = int(KEEP_FRAC * L * W)
        keep = np.zeros(L * W, bool)
        keep[np.argsort(-score)[:n]] = True
        keep[crit] = True
        keep = keep.reshape(L, W)
        for li in range(L):  # never leave a layer empty
            if keep[li].sum() < 16:
                keep[li, np.argsort(-score.reshape(L, W)[li])[:16]] = True
        out[name] = [np.flatnonzero(k) for k in keep]
    return out


def build_student(kind, dtype=torch.float16):
    """SmolLM2-1.7B with each layer's MLP physically cut to the kept neurons.
    The removed neurons' mean contribution W_down[:, removed] @ mu[removed]
    becomes a down_proj bias, so the cut model equals mean ablation."""
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(TEACHER, dtype=torch.float16)  # fp32 copy would need 7 GB RAM
    mu = torch.load(SRC / "bat_means.pt").float().cpu()
    keep = _keep_sets()[kind]
    for li, layer in enumerate(m.model.layers):
        mlp, idx = layer.mlp, torch.from_numpy(keep[li])
        H = mlp.down_proj.out_features
        rem = torch.ones(mlp.down_proj.in_features, dtype=torch.bool)
        rem[idx] = False
        bias = mlp.down_proj.weight[:, rem].float() @ mu[li][rem]
        g = nn.Linear(H, len(idx), bias=False); g.weight.data = mlp.gate_proj.weight[idx].clone()
        u = nn.Linear(H, len(idx), bias=False); u.weight.data = mlp.up_proj.weight[idx].clone()
        d = nn.Linear(len(idx), H, bias=True)
        d.weight.data = mlp.down_proj.weight[:, idx].clone(); d.bias.data = bias.to(d.weight.dtype)
        mlp.gate_proj, mlp.up_proj, mlp.down_proj = g, u, d
    return m.to(dtype)


def load_model(name, ckpt=None):
    """name: teacher | 360m | 360m-base | code | global | init-code | init-global."""
    from transformers import AutoModelForCausalLM
    if name == "teacher":
        m = AutoModelForCausalLM.from_pretrained(TEACHER, dtype=torch.float16)
    elif name in ("360m", "360m-base"):
        m = AutoModelForCausalLM.from_pretrained(DENSE, dtype=torch.float16)
    else:
        m = build_student(name.replace("init-", ""))
    if ckpt is not None:
        sd = torch.load(ckpt, map_location="cpu")["model"]
        missing = m.load_state_dict({k: v.to(torch.float16) for k, v in sd.items()}, strict=False)
        assert not missing.unexpected_keys, missing.unexpected_keys
    return m.cuda().eval()


def nparams(m):
    return sum(p.numel() for p in m.parameters())


# ---------------------------------------------------------------- training

def _trainable(name, p_name):
    return ".mlp." in p_name or "norm" in p_name


def train(name, steps=None, micro=4, accum=8, lr=2e-4, warm=100, eval_every=250):
    """Distil into `name` (code | global | 360m): loss = 0.5 * CE(true token)
    + 0.5 * CE(teacher top-32, renormalised). fp16 autocast, fp32 trainable
    weights, gradient checkpointing. Resumes from runs/distill/NAME/last.pt."""
    from transformers import AutoTokenizer
    torch.manual_seed(0)
    d = RUNS / name
    d.mkdir(parents=True, exist_ok=True)
    tr, va = tokens()
    ti = np.load(OUT / "top_i.npy", mmap_mode="r")
    tv = np.load(OUT / "top_v.npy", mmap_mode="r")
    n_t = int((OUT / "teacher_done.txt").read_text())
    assert n_t >= len(tr), "teacher pass not finished"
    if name == "360m":  # 0.24B fp32 trainable + Adam leaves no room for 4 x 512 x 49k logits
        micro, accum = 2, 16  # same tokens per step
    per_step = micro * accum
    total = steps or len(tr) // per_step  # one epoch
    m = load_model(name if name == "360m" else f"init-{name}")
    names = []
    for pn, p in m.named_parameters():
        if _trainable(name, pn):
            p.data = p.data.float()
            p.requires_grad_(True)
            names.append(pn)
        else:
            p.requires_grad_(False)
    m.gradient_checkpointing_enable()
    m.enable_input_require_grads()
    m.config.use_cache = False
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    scaler = torch.amp.GradScaler()
    step, log = 0, []
    if (d / "last.pt").exists():
        ck = torch.load(d / "last.pt", map_location="cpu")
        m.load_state_dict(ck["model"], strict=False)
        opt.load_state_dict(ck["opt"])
        step, log = ck["step"], ck["log"]
        print(f"resumed {name} at step {step}", flush=True)
    order = np.random.default_rng(0).permutation(len(tr))
    sched = lambda s: lr * min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total))
    print(f"train {name}: {nparams(m)/1e6:.0f}M params, {sum(p.numel() for p in params)/1e6:.0f}M trainable, "
          f"{total} steps x {per_step * SEQ} tokens", flush=True)
    t0 = time.time()
    m.train()
    while step < total:
        for g in opt.param_groups:
            g["lr"] = sched(step)
        tot_ce = tot_kd = 0.0
        for a in range(accum):
            rows = np.sort(order[(step * per_step + a * micro) % len(tr):][:micro])
            x = torch.from_numpy(tr[rows].astype(np.int64)).cuda()
            ki = torch.from_numpy(ti[rows].astype(np.int64)).cuda()
            kv = torch.from_numpy(tv[rows].astype(np.float32)).cuda()
            with torch.autocast("cuda", dtype=torch.float16):
                lg = m(input_ids=x[:, :SEQ]).logits
            lp = torch.log_softmax(lg.float(), -1)
            ce = -lp.gather(-1, x[:, 1:, None]).mean()
            pt = torch.softmax(kv, -1)  # renormalised teacher top-k
            kd = -(pt * lp.gather(-1, ki)).sum(-1).mean()
            loss = 0.5 * ce + 0.5 * kd
            scaler.scale(loss / accum).backward()
            tot_ce += ce.item() / accum
            tot_kd += kd.item() / accum
            del lg, lp, loss
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        step += 1
        if step % 25 == 0:
            el = time.time() - t0
            print(f"  {name} step {step}/{total} ce {tot_ce:.3f} kd {tot_kd:.3f} lr {sched(step):.1e} "
                  f"{el/3600:.2f} h", flush=True)
        if step % eval_every == 0 or step == total:
            vl = val_loss(m, va)
            log.append(dict(step=step, train_ce=tot_ce, train_kd=tot_kd, val_ce=vl, hours=(time.time() - t0) / 3600))
            print(f"  {name} step {step} val ce {vl:.3f}", flush=True)
            sd = {k: v for k, v in m.state_dict().items() if k in set(names)}
            torch.save(dict(model=sd, opt=opt.state_dict(), step=step, log=log), d / "last.pt.tmp")
            os.replace(d / "last.pt.tmp", d / "last.pt")
            m.train()
    sd = {k: v for k, v in m.state_dict().items() if k in set(names)}
    torch.save(dict(model=sd, step=step, log=log), d / "final.pt")
    (d / "log.json").write_text(json.dumps(log, indent=1))


@torch.no_grad()
def val_loss(m, va, bs=2):
    # bs 2: during 360m training, Adam state leaves too little room for a
    # float copy of 8 x 512 x 49k logits (crashed at the first val step)
    m.eval()
    tot = 0.0
    for s in range(0, len(va), bs):
        x = torch.from_numpy(va[s: s + bs].astype(np.int64)).cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            lg = m(input_ids=x[:, :SEQ]).logits
        tot += F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1), reduction="sum").item()
        del lg
    return tot / (len(va) * SEQ)


# ---------------------------------------------------------------- pass@1

STOP = ["\ndef ", "\nclass ", "\nif __name__", "\nprint(", "\n#", "\nassert", '\n"""', "\n```"]

RUNNER = r'''
import resource, sys, os, faulthandler
resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
resource.setrlimit(resource.RLIMIT_CPU, (10, 10))
src = sys.stdin.read()
# reliability guard, as in OpenAI's human-eval: disable destructive calls
import builtins, shutil, subprocess
for mod, names in ((os, "kill system putenv remove removedirs rmdir fchdir setuid fork forkpty killpg rename renames truncate replace unlink fchmod fchown chmod chown chroot lchown"),
                   (shutil, "rmtree move chown"), (subprocess, "Popen run call check_call check_output")):
    for n in names.split():
        if hasattr(mod, n):
            setattr(mod, n, None)
builtins.exit = builtins.quit = None
exec(compile(src, "<prog>", "exec"), {"__name__": "__main__"})
'''


def run_test(program, timeout=10):
    import subprocess
    import tempfile
    with tempfile.TemporaryDirectory() as tdir:
        try:
            r = subprocess.run([sys.executable, "-I", "-c", RUNNER], input=program, capture_output=True,
                               text=True, timeout=timeout, cwd=tdir, env={"PATH": "/usr/bin"})
            return r.returncode == 0
        except subprocess.TimeoutExpired:
            return False


def truncate(s):
    cut = len(s)
    for st in STOP:
        j = s.find(st)
        if j != -1:
            cut = min(cut, j)
    return s[:cut]


@torch.no_grad()
def generate(tok, m, prompts, bs=16, max_new=320):
    tok.padding_side = "left"
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out = [None] * len(prompts)
    for s in range(0, len(order), bs):
        sel = order[s: s + bs]
        enc = tok([prompts[i] for i in sel], return_tensors="pt", padding=True).to("cuda")
        g = m.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
        for j, i in enumerate(sel):
            out[i] = truncate(tok.decode(g[j, enc.input_ids.shape[1]:], skip_special_tokens=True))
    return out


def evaluate(name, ckpt=None):
    """pass@1 on HumanEval+MBPP, codeparrot held-out loss, battery held-out items."""
    from transformers import AutoTokenizer
    from .battery import TASKS, load_items
    from .tasks import score
    tok = AutoTokenizer.from_pretrained(TEACHER)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    m = load_model(name, ckpt)
    probs = problems()
    # Prompts end in a bare newline. In training every file ends with a
    # newline then EOS, so a lone trailing newline token reads as end of
    # file and the distilled student emitted EOS at once (0/664). As in
    # bigcode-evaluation-harness, strip it and let the model write it.
    prompts = [p["prompt"].rstrip() for p in probs]
    gens = generate(tok, m, prompts, bs=4 if nparams(m) > 1e9 else 16)  # 1.7B + 16 KV caches ran out of memory
    ok = [run_test(pr + g + "\n\n" + p["test"]) for pr, p, g in zip(prompts, probs, gens)]
    res = dict(name=name, ckpt=str(ckpt) if ckpt else None, params=nparams(m))
    for key, sel in (("humaneval", lambda p: p["src"] == "humaneval"), ("mbpp", lambda p: p["src"] == "mbpp"),
                     ("all", lambda p: True), ("unseen", lambda p: not p["build"])):
        o = [k for k, p in zip(ok, probs) if sel(p)]
        res[f"pass1_{key}"] = sum(o) / len(o)
        res[f"n_{key}"] = len(o)
    _, va = tokens()
    res["val_ce"] = val_loss(m, va)
    items = [it for it in load_items() if it.split == "heldout"]
    tok.padding_side = "left"
    lp, acc = score(tok, m, items)
    ht = np.array([it.task for it in items])
    res["battery"] = {t: [float(lp[ht == t].mean()), float(acc[ht == t].mean())] for t in TASKS}
    RUNS.mkdir(parents=True, exist_ok=True)
    tag = name + ("" if ckpt is None else "-" + Path(ckpt).stem)
    (RUNS / f"eval_{tag}.json").write_text(json.dumps(res, indent=1))
    (RUNS / f"gens_{tag}.json").write_text(json.dumps(
        [dict(id=p["id"], ok=k, gen=g) for p, k, g in zip(probs, ok, gens)], indent=0))
    print(json.dumps({k: v for k, v in res.items() if k != "battery"}), flush=True)
    print(" ".join(f"{t}:{v[0]:+.2f}/{v[1]:.0%}" for t, v in res["battery"].items()), flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "data":
        data(int(sys.argv[2]) if len(sys.argv) > 2 else 40_000_000)
    elif cmd == "teacher":
        teacher()
    elif cmd == "train":
        train(sys.argv[2], steps=int(sys.argv[3]) if len(sys.argv) > 3 else None)
    elif cmd == "eval":
        evaluate(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
