"""Figures from runs/*.json.

    python -m atlas.plot matrix runs/matrix_k8_n6553.json
    python -m atlas.plot sweep runs/sweep_k8.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def matrix(path: Path):
    d = json.loads(path.read_text())
    k, n = d["k"], d["n"]
    rows = [f"c{c}" for c in range(k)] + ["global", "random", "full"]
    fig, axes = plt.subplots(1, 2, figsize=(2 + 1.1 * k * 2, 1 + 0.5 * len(rows)))
    for ax, j, title in [(axes[0], 0, "accuracy (chance 25%)"), (axes[1], 1, "agreement with full model")]:
        M = np.array([[d["scores"][r][str(c)][j] for c in range(k)] for r in rows])
        im = ax.imshow(M, cmap="viridis", vmin=0.2 if j == 0 else 0, vmax=M.max())
        for i in range(len(rows)):
            for c in range(k):
                ax.text(c, i, f"{M[i, c]:.0%}", ha="center", va="center",
                        color="white" if M[i, c] < (M.max() + 0.2) / 2 else "black", fontsize=8,
                        fontweight="bold" if rows[i] == f"c{c}" else "normal")
        ax.set_xticks(range(k), [f"q{c}" for c in range(k)])
        ax.set_yticks(range(len(rows)), [r if r.startswith(("g", "r", "f")) else f"keep {r}" for r in rows])
        ax.set_xlabel("held-out questions of cluster")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, shrink=0.7)
    fig.suptitle(f"Model reduced to {n:,} of 131,072 MLP neurons ({n/131072:.0%})")
    fig.tight_layout()
    out = path.with_suffix(".png")
    fig.savefig(out, dpi=130)
    print("wrote", out)


def sweep(path: Path):
    rows = json.loads(path.read_text())
    full = next(r for r in rows if r["set"] == "full")["acc_agree"]
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, style in [("global", "o-"), ("random", "s--")]:
        rs = [r for r in rows if r["set"] == name]
        ax.plot([r["frac"] for r in rs], [r["acc_agree"][0] for r in rs], style, label=f"{name} top-N (accuracy)")
    ax.axhline(full[0], color="k", lw=0.8, label="full model")
    ax.axhline(0.25, color="grey", ls=":", label="chance")
    ax.set_xscale("log")
    ax.set_xlabel("fraction of MLP neurons kept")
    ax.set_ylabel("held-out accuracy")
    ax.legend()
    fig.tight_layout()
    out = path.with_suffix(".png")
    fig.savefig(out, dpi=130)
    print("wrote", out)


if __name__ == "__main__":
    {"matrix": matrix, "sweep": sweep}[sys.argv[1]](Path(sys.argv[2]))
