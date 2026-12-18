#!/usr/bin/env python3
"""Paper figures for GreenVLM v4 (static PDF + PNG). Reads the tables written by final_analysis_v4.py.

Usage: python3 src/make_figures_v4.py --final results/v4/final
"""
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# reference palette (light mode), fixed categorical order
SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, GRAY = "#191919", "#666666", "#e3e3e3", "#9c9c9c"
MODELS = ["InternVL3-8B", "Gemma4-12B", "MiniCPM-V-8B", "Ministral-3-8B", "LLaVA-7B",
          "Qwen3-VL-2B", "Qwen3-VL-4B", "Qwen3-VL-8B"]
MCOL = dict(zip(MODELS, SLOT))
RES = ["224x224", "448x448", "896x896"]

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.edgecolor": GRAY,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "font.family": "DejaVu Sans"})


def grid(ax, axis="x"):
    ax.grid(axis=axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", default="results/v4/final")
    a = ap.parse_args()
    T, F = os.path.join(a.final, "tables"), os.path.join(a.final, "figures")
    os.makedirs(F, exist_ok=True)
    mc = pd.read_csv(os.path.join(T, "main_cells.csv"))
    cap = mc[mc.phase == "capped"]

    # ---------------- Fig 1: seeing share at 896 px, per model and task
    tasks = [("DocVQA", "DocVQA", SLOT[0], "o"), ("ChartQA", "ChartQA", SLOT[1], "s"),
             ("POPE (3 splits)", "POPE", SLOT[2], "D"), ("COCO", "COCO captions", GRAY, "^")]
    fig, ax = plt.subplots(figsize=(3.4, 2.9))
    ys = np.arange(len(MODELS))[::-1]
    for t, lab, col, mk in tasks:
        v = [cap[(cap.model == m) & (cap.task == t) & (cap.resolution == "896x896")].seeing_pct.values[0]
             for m in MODELS]
        ax.scatter(v, ys, s=26, marker=mk, color=col if t != "COCO" else "white",
                   edgecolor=col if t != "COCO" else INK2, linewidth=1.0, label=lab, zorder=3)
    ax.axvline(50, color=INK2, linewidth=0.8, linestyle=(0, (3, 3)), zorder=1)
    ax.text(51, len(MODELS) - 0.35, "50%", color=INK2, fontsize=7, va="bottom")
    ax.axhspan(-0.5, 2.5, color="#f4f4f4", zorder=0)
    ax.text(99, 0.0, "reasoning\nmodels", ha="right", va="center", fontsize=7, color=INK2)
    ax.set_yticks(ys, MODELS)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Seeing (prefill) share of energy at 896 px (%)")
    grid(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=4, frameon=False, handletextpad=0.2,
              columnspacing=0.8)
    save(fig, F, "fig1_seeing_share")

    # ---------------- Fig 2: seeing share vs visual tokens (short-answer tasks pooled)
    short = cap[cap.task.isin(["DocVQA", "ChartQA", "POPE (3 splits)"])].copy()
    short["Esee"] = short.seeing_pct / 100 * short.E_mean * short.n
    short["Etot"] = short.E_mean * short.n
    agg = short.groupby(["model", "resolution", "visual_tokens"])[["Esee", "Etot"]].sum().reset_index()
    agg["share"] = 100 * agg.Esee / agg.Etot
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for m in MODELS:
        g = agg[agg.model == m].set_index("resolution").loc[RES]
        ax.plot(g.visual_tokens, g.share, color=MCOL[m], linewidth=1.6, marker="o", markersize=4.5,
                markeredgecolor="white", markeredgewidth=0.8, label=m, zorder=3)
    ax.axhline(50, color=INK2, linewidth=0.8, linestyle=(0, (3, 3)))
    ax.set_xscale("log")
    ax.set_xticks([60, 100, 300, 1000], ["60", "100", "300", "1,000"])
    ax.set_xlabel("Visual tokens received by the model (log scale)")
    ax.set_ylabel("Seeing share, short-answer tasks (%)")
    ax.set_ylim(0, 100)
    grid(ax, "y")
    ax.annotate("Qwen3-VL (reasoning):\n1,026 tokens at\nevery resolution", xy=(1026, 38), xytext=(110, 14),
                fontsize=7, color=INK2, arrowprops=dict(arrowstyle="-", color=INK2, linewidth=0.7))
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, handlelength=1.6, numpoints=1)
    save(fig, F, "fig2_tokens_vs_share")

    # ---------------- Fig 3: energy-accuracy Pareto, 3 panels
    panels = [("DocVQA", "ANLS"), ("ChartQA", "Relaxed accuracy (format-robust, %)"),
              ("POPE (3 splits)", "Accuracy (%)")]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5))
    for ax, (t, ylab) in zip(axes, panels):
        for m in MODELS:
            g = cap[(cap.model == m) & (cap.task == t)].set_index("resolution").loc[RES]
            ax.plot(g.E_mean, g.acc, color=MCOL[m], linewidth=1.4, zorder=2)
            ax.scatter(g.E_mean, g.acc, s=[10, 18, 30], color=MCOL[m], edgecolor="white", linewidth=0.6,
                       zorder=3, label=m if t == "DocVQA" else None)
        ax.set_xscale("log")
        ax.set_xticks([10, 30, 100, 300], ["10", "30", "100", "300"])
        ax.set_title(t, loc="left", fontweight="bold")
        ax.set_xlabel("Energy per answer (J, log scale)")
        ax.set_ylabel(ylab)
        grid(ax, "both")
    axes[2].set_ylim(70, 100)
    fig.legend(loc="lower center", bbox_to_anchor=(0.5, -0.12), ncol=8, frameon=False, handletextpad=0.1,
               columnspacing=0.8, markerscale=1.6)
    fig.tight_layout()
    fig.text(0.5, -0.17, "Each line joins one model's 224 \u2192 448 \u2192 896 px results (marker size grows with resolution).",
             ha="center", fontsize=7, color=INK2)
    save(fig, F, "fig3_pareto")

    # ---------------- Fig 4: pixels != tokens (DocVQA, 224 vs 448, same-token models)
    same = ["InternVL3-8B", "Gemma4-12B", "MiniCPM-V-8B", "LLaVA-7B", "Qwen3-VL-2B", "Qwen3-VL-4B",
            "Qwen3-VL-8B"]
    d = cap[cap.task == "DocVQA"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3), sharey=True)
    ys = np.arange(len(same))[::-1]
    for ax, col, xlab in [(axes[0], "E_mean", "Energy per answer (J)"), (axes[1], "acc", "DocVQA ANLS")]:
        for y, m in zip(ys, same):
            v224 = d[(d.model == m) & (d.resolution == "224x224")][col].values[0]
            v448 = d[(d.model == m) & (d.resolution == "448x448")][col].values[0]
            ax.plot([v224, v448], [y, y], color=GRID, linewidth=2.5, zorder=1, solid_capstyle="round")
            ax.scatter([v224], [y], s=30, color="white", edgecolor=INK2, linewidth=1.1, zorder=3,
                       label="224 px" if y == ys[0] else None)
            ax.scatter([v448], [y], s=30, color=SLOT[0], edgecolor="white", linewidth=0.6, zorder=4,
                       label="448 px" if y == ys[0] else None)
        ax.set_xlabel(xlab)
        grid(ax)
    axes[0].set_xscale("log")
    axes[0].set_xticks([10, 30, 100, 300], ["10", "30", "100", "300"])
    axes[0].set_yticks(ys, same)
    axes[0].set_title("224 px saves no energy vs 448 px ...", loc="left", fontweight="bold")
    axes[1].set_title("... but lower accuracy at 224 px", loc="left", fontweight="bold")
    fig.tight_layout()
    axes[1].legend(loc="upper center", bbox_to_anchor=(-0.1, -0.22), ncol=2, frameon=False)
    save(fig, F, "fig4_pixels_not_tokens")

    # ---------------- Fig 5: runaway tail
    run = pd.read_csv(os.path.join(T, "table4_runaway.csv"))
    run = run[run["Energy share %"] >= 30].copy()
    run["label"] = run.Model + " · " + run.Task.str.replace("_", " ")
    run = run.sort_values("Energy share %")
    fig, ax = plt.subplots(figsize=(3.4, 2.9))
    y = np.arange(len(run))
    h = 0.36
    ax.barh(y + h / 2 + 0.02, run["Looping %"], height=h, color=GRAY, label="share of answers that loop")
    ax.barh(y - h / 2 - 0.02, run["Energy share %"], height=h, color=SLOT[1], label="share of energy they use")
    for yy, v in zip(y, run["Energy share %"]):
        ax.text(v + 1.5, yy - h / 2 - 0.02, f"{v:.0f}%", va="center", fontsize=6.8, color=INK)
    for yy, v in zip(y, run["Looping %"]):
        ax.text(v + 1.5, yy + h / 2 + 0.02, f"{v:.1f}%", va="center", fontsize=6.8, color=INK2)
    ax.set_yticks(y, run.label)
    ax.set_xlim(0, 100)
    ax.set_xlabel("% (uncapped decoding)")
    grid(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.3, -0.18), ncol=1, frameon=False)
    save(fig, F, "fig5_runaway_tail")

    # ---------------- Fig 6: energy saved by lower resolution on POPE vs oracle
    pol = pd.read_csv(os.path.join(T, "table6_policy.csv"))
    pp = pol[pol.Task == "POPE"].set_index("Model").loc[MODELS].reset_index()
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    ys = np.arange(len(pp))[::-1]
    ax.barh(ys, pp["448: saving %"], height=0.55, color=SLOT[0], label="POPE at 448 px instead of 896 px")
    ax.scatter(pp["Oracle saving %"], ys, marker="D", s=22, color=INK, zorder=3,
               label="oracle router (upper bound)")
    for y, dacc in zip(ys, pp["448: Δ acc"]):
        ax.text(118, y, f"{dacc:+.1f}", va="center", ha="right", fontsize=7, color=INK)
    ax.text(118, ys[0] + 0.75, "Δ acc (pt)", va="bottom", ha="right", fontsize=7, color=INK2)
    ax.axvline(0, color=INK2, linewidth=0.8)
    ax.set_yticks(ys, pp.Model)
    ax.set_xlim(-10, 120)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Energy saved vs 896 px (%)")
    grid(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.35, -0.18), frameon=False)
    save(fig, F, "fig6_policy_pope")
    print("[✓] figures written to", F)


if __name__ == "__main__":
    main()
