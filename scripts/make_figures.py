"""Figures for the report from results/ (all_metrics.csv, gate_weights.jsonl, n_curve.csv)."""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
ORDER = ["random", "sem", "phys", "zsum", "global", "rg_fuse", "rg_res", "oracle"]
LAB = {"random": "N=1", "sem": "Sem.", "phys": "Phys.", "zsum": "Fixed\nfusion", "global": "Global\nweights",
       "rg_fuse": "RG-Fuse", "rg_res": "RG-Fuse-R", "oracle": "Oracle", "heur": "Heur.", "rg_obs": "A2", "rg_text": "A3", "rg_disp": "A4"}
COL = {"random": "#9aa0a6", "sem": "#4e79a7", "phys": "#f28e2b", "zsum": "#76b7b2", "global": "#59a14f",
       "rg_fuse": "#e15759", "rg_res": "#9c2f3a", "oracle": "#bab0ac", "heur": "#b07aa1"}
VARS = ["clean", "typo", "dropout", "conflict"]
CONDS = ["normal", "text_missing", "phys_missing", "noisy"]


def fig_main(df, out):
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.8))
    d = df[df.cond == "normal"]
    for ax, metric, title in zip(axes, ["guo_dist", "jerk", "skate"],
                                 ["Held-out MM-Dist ↓ (official evaluator)", "Jerk ↓ (m/s³)", "Foot skating ↓ (m/s)"]):
        w = 0.8 / len(VARS)
        for k, v in enumerate(VARS):
            g = d[d.variant == v].groupby("method")[metric]
            m, s = g.mean().reindex(ORDER), g.std().reindex(ORDER).fillna(0)
            ax.bar(np.arange(len(ORDER)) + (k - 1.5) * w, m, w, yerr=s, label=v, alpha=.85,
                   color=plt.cm.Set2(k), capsize=1.5, linewidth=0)
        ax.set_xticks(range(len(ORDER))); ax.set_xticklabels([LAB[o] for o in ORDER], fontsize=7, rotation=35, ha="right")
        ax.set_title(title, fontsize=9)
        ax.set_ylim(2.0 if metric == "guo_dist" else 0, None)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, title="text variant", fontsize=7, title_fontsize=7, ncol=4, loc="upper center",
               bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(os.path.join(out, "fig_main.pdf")); fig.savefig(os.path.join(out, "fig_main.png"))


def fig_conditions(df, out):
    fig, axes = plt.subplots(1, 4, figsize=(10, 2.6), sharey=True)
    meths = ["random", "sem", "phys", "zsum", "heur", "global", "rg_fuse", "rg_res", "oracle"]
    for ax, c in zip(axes, CONDS):
        d = df[df.cond == c].groupby(["rep", "method"]).regret.mean().reset_index()
        g = d.groupby("method").regret
        m, s = g.mean().reindex(meths), g.std().reindex(meths).fillna(0)
        ax.bar(range(len(meths)), m, yerr=s, color=[COL[x] for x in meths], capsize=2)
        ax.set_xticks(range(len(meths))); ax.set_xticklabels([LAB[x] for x in meths], fontsize=6.5, rotation=35, ha="right")
        ax.set_title(c.replace("_", " "), fontsize=9)
    axes[0].set_ylabel("regret to oracle ↓\n(held-out utility)")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_conditions.pdf")); fig.savefig(os.path.join(out, "fig_conditions.png"))


def fig_gate(gw, out):
    gw = gw[gw.method == "rg_fuse"].copy() if "method" in gw else gw.copy()
    W = np.array(gw.w.tolist())
    gw["sem_share"] = W[:, 0] / (W.sum(1) + 1e-9)
    fig, ax = plt.subplots(figsize=(7, 2.6))
    pos, labels, data = [], [], []
    k = 0
    for c in CONDS:
        for v in VARS:
            data.append(gw[(gw.cond == c) & (gw.variant == v)].sem_share.values)
            pos.append(k); labels.append({"clean":"clean","typo":"typo","dropout":"drop","conflict":"confl"}[v]); k += 1
        k += 1
    bp = ax.boxplot(data, positions=pos, widths=.7, showfliers=False, patch_artist=True)
    for i, b in enumerate(bp["boxes"]):
        b.set_facecolor(plt.cm.Set2(i % 4)); b.set_alpha(.8)
    ax.set_xticks(pos); ax.set_xticklabels(labels, fontsize=6.5, rotation=0)
    for j, c in enumerate(CONDS):
        ax.text(j * 5 + 1.5, ax.get_ylim()[1] * 0.98, c.replace("_", " "), ha="center", va="top", fontsize=8)
    ax.set_ylabel("semantic weight share\nw_sem / Σw")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_gate.pdf")); fig.savefig(os.path.join(out, "fig_gate.png"))


def fig_n(curve, out, variant="clean"):
    curve = curve[curve.variant == variant]          # caption: clean text, condition normal
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.6))
    base = curve[curve.N == 1]
    for ax, metric, t in zip(axes, ["guo_dist", "jerk"], ["held-out MM-Dist ↓", "jerk ↓"]):
        for m in ["sem", "phys", "zsum", "rg_fuse", "rg_res", "oracle"]:
            d = curve[curve.method == m]
            if d.empty:
                continue
            g = pd.concat([base.assign(method=m), d]).groupby("N")[metric]
            ax.errorbar(g.mean().index, g.mean().values, yerr=g.std().values, label=LAB[m].replace("\n", " "),
                        color=COL[m], marker="o", ms=3, capsize=2)
        ax.set_xscale("log", base=2); ax.set_xticks([1, 2, 4, 8]); ax.set_xticklabels([1, 2, 4, 8])
        ax.set_xlabel("candidates N (generation cost ∝ N)"); ax.set_title(t, fontsize=9)
    axes[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_n_curve.pdf")); fig.savefig(os.path.join(out, "fig_n_curve.png"))


def fig_lambda(sw, df, out):
    """Clean-text cost vs conflicting-text gain of the residual gate as its deviation penalty varies."""
    d = sw[sw.cond == "normal"].groupby(["lam", "variant", "rep"]).regret.mean().groupby(["lam", "variant"]).mean()
    d = d.unstack()
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    ax.plot(d["clean"], d["conflict"], "-o", color=COL["rg_res"], ms=3, label="RG-Fuse-R, fixed λ")
    for lam, (x, y) in d[["clean", "conflict"]].iterrows():
        if lam in (0.0, 0.1, 1.0, 100.0):
            ax.annotate(f"λ={lam:g}", (x, y), textcoords="offset points", xytext=(4, 2), fontsize=6.5)
    n = df[df.cond == "normal"].groupby(["method", "variant", "rep"]).regret.mean().groupby(["method", "variant"]).mean()
    for m, mk in [("zsum", "s"), ("rg_fuse", "^"), ("rg_res", "*"), ("heur", "D")]:
        ax.plot(n[(m, "clean")], n[(m, "conflict")], mk, color=COL[m], ms=7 if m == "rg_res" else 5,
                label={"zsum": "fixed fusion", "rg_fuse": "RG-Fuse", "rg_res": "RG-Fuse-R (λ tuned)",
                       "heur": "heuristic"}[m])
    ax.set_xlabel("regret, clean text ↓"); ax.set_ylabel("regret, conflicting text ↓")
    ax.legend(fontsize=6.5, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_lambda.pdf")); fig.savefig(os.path.join(out, "fig_lambda.png"))


def fig_rewrite(tab, out):
    """Prompt repair (rewrite) vs. verifier-side selection: held-out MM-Dist and foot skating per text variant."""
    variants = ["clean", "typo", "dropout", "conflict"]
    combos = [("typed", "random", "typed, N=1", "#9aa0a6", None), ("typed", "rg_res", "typed + RG-Fuse-R", "#9c2f3a", None),
              ("rewrite", "random", "rewritten, N=1", "#9aa0a6", "//"),
              ("rewrite", "rg_res", "rewritten + RG-Fuse-R", "#9c2f3a", "//")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    x = np.arange(len(variants)); w = 0.2
    for ax, met, ttl in [(axes[0], "guo_dist", "held-out MM-Dist ↓"), (axes[1], "skate", "foot skating ↓")]:
        for k, (pipe, sel, lab, col, hatch) in enumerate(combos):
            d = tab[(tab.pipeline == pipe) & (tab.selector == sel)].set_index("variant").loc[variants]
            ax.bar(x + (k - 1.5) * w, d[met], w, yerr=d[met + "_std"], color=col, hatch=hatch, edgecolor="white",
                   linewidth=0.5, label=lab, error_kw=dict(lw=0.6, capsize=1.5))
        ax.set_xticks(x); ax.set_xticklabels(variants); ax.set_title(ttl, fontsize=9)
        if met == "guo_dist":
            ax.set_ylim(2.5, 6.2)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7, frameon=False, loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(os.path.join(out, "fig_rewrite.pdf")); fig.savefig(os.path.join(out, "fig_rewrite.png"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = pd.read_csv(os.path.join(a.results, "all_metrics.csv"))
    fig_main(df, a.out)
    fig_conditions(df, a.out)
    fig_gate(pd.read_json(os.path.join(a.results, "gate_weights.jsonl"), lines=True), a.out)
    if os.path.exists(os.path.join(a.results, "n_curve.csv")):
        fig_n(pd.read_csv(os.path.join(a.results, "n_curve.csv")), a.out)
    if os.path.exists(os.path.join(a.results, "lambda_sweep.csv")):
        fig_lambda(pd.read_csv(os.path.join(a.results, "lambda_sweep.csv")), df, a.out)
    rw = os.path.join(a.results, "rewrite", "rewrite_table.csv")
    if os.path.exists(rw):
        fig_rewrite(pd.read_csv(rw), a.out)
    print("figures written to", a.out)
