"""Draw the README figures from the files in results/ (no GPU needed).

python -m atlas.figures  ->  results/fig_*.png
"""
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = Path(__file__).resolve().parent.parent / "results"
MODELS = [("olmo2-1b", "OLMo-2 1B"), ("smollm2-1.7b", "SmolLM2-1.7B"),
          ("qwen2.5-1.5b", "Qwen2.5-1.5B"), ("falcon3-1b", "Falcon3-1B")]
TASKS = ["code", "arithmetic", "german", "facts", "poetry", "english", "mmlu"]

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9c9c9c"
TEXT, TEXT2 = "#191919", "#666666"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.titlesize": 10.5,
    "legend.frameon": False,
})


def own_vs_others(model, frac="1.00"):
    """Parse the 'own vs others' column of the specific-set table."""
    md = (RES / f"battery_{model}.md").read_text()
    sec = md.split(f"## Ablate each task's specific {frac}% of neurons")[1].split("\n## ")[0]
    out = {}
    for m in re.finditer(r"^\| (\w+) \|.*\| ([-+]\d\.\d+) vs ([-+]\d\.\d+) \|$", sec, re.M):
        out[m.group(1)] = (float(m.group(2)), float(m.group(3)))
    return out


def fig_ablation():
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.4), sharey=True)
    w = 0.38
    for ax, (m, name) in zip(axes, MODELS):
        d = own_vs_others(m)
        xs = range(len(TASKS))
        own = [d[t][0] for t in TASKS]
        oth = [d[t][1] for t in TASKS]
        ax.bar([x - w / 2 - 0.01 for x in xs], own, w, color=BLUE, label="that task")
        ax.bar([x + w / 2 + 0.01 for x in xs], oth, w, color=GRAY, label="the other six (mean)")
        ax.axhline(0, color=TEXT2, lw=0.8)
        ax.set_xticks(list(xs), TASKS, rotation=45, ha="right")
        ax.set_title(name, color=TEXT)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("change in held-out log-prob")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=2, fontsize=9)
    fig.suptitle("Removing each task's most specific 1% of MLP neurons: damage to that task vs the others",
                 color=TEXT, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(RES / "fig_ablation.png", dpi=150)


def fig_agreement():
    md = (RES / "xmodel_battery.md").read_text()
    sec = md.split("## Within-task structure")[1]
    rows = {m.group(1): (float(m.group(3)), float(m.group(4)))
            for m in re.finditer(r"^\| (\w+) \| ([-\d.]+) \| ([-\d.]+) \| ([-\d.]+) \|$", sec, re.M)}
    tasks = sorted(rows, key=lambda t: -rows[t][0])
    fig, ax = plt.subplots(figsize=(7, 3.4))
    w = 0.38
    xs = range(len(tasks))
    ax.bar([x - w / 2 - 0.01 for x in xs], [rows[t][0] for t in tasks], w, color=BLUE,
           label="model vs model, wording and length partialled out")
    ax.bar([x + w / 2 + 0.01 for x in xs], [rows[t][1] for t in tasks], w, color=GRAY,
           label="model vs text embedding")
    ax.axhline(0, color=TEXT2, lw=0.8)
    ax.set_xticks(list(xs), tasks)
    ax.set_ylabel("RSA (Spearman), mean over 6 pairs")
    ax.set_ylim(0, 0.7)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", fontsize=9)
    ax.set_title("Within one task, do four model families agree on which items are alike?\n"
                 "(shuffled baseline: 0.00)", color=TEXT, loc="left")
    fig.tight_layout()
    fig.savefig(RES / "fig_agreement.png", dpi=150)


def fig_experts():
    k = json.loads((RES / "keeponly_smollm2-1.7b.json").read_text())
    dense = {n: json.loads((RES / f"baseline_smollm2-{n}.json").read_text()) for n in ("360m", "135m")}
    # SmolLM2-1.7B: MLP 1.208B parameters, the rest (attention, embeddings) 0.503B.
    size = lambda f: 1.208 * f + 0.503
    runs = {}
    for r in k["runs"]:
        runs.setdefault(r["set"], {})[r["frac"]] = r
    shown = ["code", "arithmetic", "german"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
    for ax, t in zip(axes, shown):
        fr = sorted(runs[t])
        xs = [size(f) for f in fr] + [size(1.0)]
        ax.plot(xs, [runs[t][f]["per"][t][1] for f in fr] + [k["full"][t][1]],
                "-o", color=BLUE, lw=2, ms=6, label="pruned")
        ax.plot(xs, [runs["global"][f]["per"][t][1] for f in fr] + [k["full"][t][1]],
                "--o", color=GRAY, lw=2, ms=5, label="1.7B pruned to globally important neurons")
        for n, d in dense.items():
            p = d["params"] / 1e9
            ax.plot([p], [d["full"][t][1]], "D", color=ORANGE, ms=8,
                    label="dense SmolLM2 (135M, 360M)" if n == "360m" else None)
            ax.annotate(n.upper(), (p, d["full"][t][1]), textcoords="offset points",
                        xytext=(7, -3), color=TEXT2, fontsize=8.5)
        ax.set_title(t, color=TEXT)
        ax.set_xlabel("parameters (billions)")
        ax.set_xlim(0, 1.8)
    axes[0].set_ylabel("held-out next-token accuracy")
    axes[0].set_ylim(0, 0.85)
    h, l = axes[0].get_legend_handles_labels()
    l[0] = "1.7B pruned to that task's neurons"
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=9)
    fig.suptitle("Pruned task experts (no retraining) vs dense small models of the same family",
                 color=TEXT, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(RES / "fig_experts.png", dpi=150)


def fig_steer():
    d = json.loads((RES / "steer_summary.json").read_text())
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.2), sharex=True, sharey="row")
    styles = {"specific": (BLUE, "-o", "German-specific 1%"),
              "random-norm": (ORANGE, "--D", "random 1%, same push size"),
              "random": (GRAY, ":o", "random 1%, own push")}
    for j, (m, name) in enumerate(MODELS):
        rows = [r for r in d[m] if r["dir"] == "en->de"]
        base = next(r for r in rows if r["alpha"] == 0)
        for sname, (c, fmt, lab) in styles.items():
            rs = [base] + sorted((r for r in rows if r["set"] == sname and r["alpha"] > 0), key=lambda r: r["alpha"])
            xs = list(range(len(rs)))
            axes[0, j].plot(xs, [r["success"] for r in rs], fmt, color=c, lw=2, ms=5, label=lab)
            axes[1, j].plot(xs, [r["distinct2"] for r in rs], fmt, color=c, lw=2, ms=5)
        axes[0, j].set_title(name, color=TEXT)
        axes[1, j].set_xticks(range(5), ["0", "0.5", "1", "2", "4"])
        axes[1, j].set_xlabel("steering strength")
    axes[0, 0].set_ylabel("output in German")
    axes[1, 0].set_ylabel("distinct word pairs\n(low = looping)")
    axes[0, 0].set_ylim(-0.03, 1.03)
    axes[1, 0].set_ylim(0, 1)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=9)
    fig.suptitle("Steering English text toward German by shifting 1% of MLP neurons",
                 color=TEXT, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(RES / "fig_steer.png", dpi=150)


if __name__ == "__main__":
    fig_steer()
    fig_ablation()
    fig_agreement()
    fig_experts()
    print("wrote", *sorted(p.name for p in RES.glob("fig_*.png")))
