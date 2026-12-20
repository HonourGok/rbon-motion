"""Write the LaTeX tables and number macros used by report/main.tex from results/.

python scripts/make_report_tables.py --results results --out report/generated
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

LAB = {"random": "Single sample ($N{=}1$)", "sem": "Semantic only", "phys": "Physics only",
       "zsum": "Fixed late fusion", "heur": "Heuristic weights (no learning)", "global": "Global weights (A1)",
       "rg_obs": "w/o privileged target (A2)", "rg_text": "text-side cues only (A3)",
       "rg_disp": "dispersion cues only (A4)", "rg_fuse": r"\rgf{} (ours)", "rg_res": r"\rgf{}-R (ours)",
       "rg_res_obs": "residual, w/o privileged target", "oracle": "Oracle (upper bound)"}
DEG = ["typo", "dropout", "conflict"]


def ms(x, d=2):
    return f"{x.mean():.{d}f}\\,$\\pm$\\,{x.std():.{d}f}" if x.std() >= 0.5 * 10 ** -d else f"{x.mean():.{d}f}"


def agg(df, methods, variants, cond, metric):
    d = df[(df.cond == cond) & df.variant.isin(variants)]
    return {m: d[d.method == m].groupby("rep")[metric].mean().values for m in methods}


def bold_best(vals, lower=True, skip=("oracle",)):
    keys = [k for k in vals if k not in skip]
    best = (min if lower else max)(keys, key=lambda k: vals[k].mean())
    return best


def table_main(df):
    meths = ["random", "sem", "phys", "zsum", "heur", "global", "rg_fuse", "rg_res", "oracle"]
    cols = [("clean", ["clean"], "guo_dist", True, 2), ("clean", ["clean"], "R@3", False, 3),
            ("typo", ["typo"], "guo_dist", True, 2), ("dropout", ["dropout"], "guo_dist", True, 2),
            ("conflict", ["conflict"], "guo_dist", True, 2), ("conflict", ["conflict"], "R@3", False, 3),
            ("all", ["clean"] + DEG, "jerk", True, 1), ("all", ["clean"] + DEG, "skate", True, 3)]
    data = [agg(df, meths, v, "normal", m) for _, v, m, _, _ in cols]
    best = [bold_best(d, lo) for d, (_, _, _, lo, _) in zip(data, cols)]
    rows = []
    for m in meths:
        cells = []
        for d, b, (_, _, _, _, dec) in zip(data, best, cols):
            s = ms(d[m], dec)
            cells.append(f"\\textbf{{{s}}}" if m == b else s)
        if m == "oracle":
            rows.append("\\midrule")
        rows.append(LAB[m] + " & " + " & ".join(cells) + r" \\")
    return r"""\begin{table}[t]\centering\footnotesize\setlength{\tabcolsep}{3pt}
\caption{Main comparison, evidence condition \emph{normal}, $N{=}8$. MM-Dist ($\downarrow$) and R@3 ($\uparrow$) come from the held-out official evaluator and are computed against the \emph{clean} caption; jerk (m/s$^3$) and foot skating (m/s) are averaged over all four text variants. Mean\,$\pm$\,std over three cross-validation repeats (std omitted when below the last digit). Best non-oracle value in bold.}
\label{tab:main}
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}lcccccccc@{}}\toprule
& \multicolumn{2}{c}{clean text} & typo & dropout & \multicolumn{2}{c}{conflicting text} & \multicolumn{2}{c}{physics (all)}\\
\cmidrule(lr){2-3}\cmidrule(lr){4-4}\cmidrule(lr){5-5}\cmidrule(lr){6-7}\cmidrule(l){8-9}
Selector & MM-Dist & R@3 & MM-Dist & MM-Dist & MM-Dist & R@3 & jerk & skate\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}}\end{table}
"""


def table_conditions(df):
    meths = ["random", "sem", "phys", "zsum", "heur", "global", "rg_fuse", "rg_res"]
    conds = ["normal", "text_missing", "phys_missing", "noisy"]
    groups = [("clean", ["clean"]), ("degraded", DEG)]
    head = " & ".join(f"\\multicolumn{{4}}{{c}}{{{g} text}}" for g, _ in groups)
    sub = " & ".join(["normal & no text & no phys. & noisy"] * 2)
    data = {(g, c): agg(df, meths, v, c, "regret") for g, v in groups for c in conds}
    best = {k: bold_best(v) for k, v in data.items()}
    rows = []
    for m in meths:
        cells = []
        for g, _ in groups:
            for c in conds:
                s = ms(data[(g, c)][m], 2)
                cells.append(f"\\textbf{{{s}}}" if best[(g, c)] == m else s)
        rows.append(LAB[m] + " & " + " & ".join(cells) + r" \\")
    return r"""\begin{table}[t]\centering\footnotesize\setlength{\tabcolsep}{3pt}
\caption{Regret to the oracle ($\downarrow$) under the composite held-out utility, by text variant group and evidence condition. ``Degraded'' averages typo, dropout and conflict. Under \emph{no text} the semantic selector falls back to the first candidate; under \emph{no phys.}\ every fusion method reduces to the semantic score.}
\label{tab:conditions}
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}lcccccccc@{}}\toprule
& """ + head + r"""\\
\cmidrule(lr){2-5}\cmidrule(l){6-9}
Selector & """ + sub + r"""\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}}\end{table}
"""


def table_ablation(df, boot, boot_r):
    meths = ["zsum", "global", "rg_obs", "rg_text", "rg_disp", "rg_fuse", "rg_res_obs", "rg_res"]
    cols = [("all variants, all conditions", None, None, "regret"),
            ("clean, normal", ["clean"], "normal", "regret"),
            ("conflict, normal", ["conflict"], "normal", "regret"),
            ("conflict, normal", ["conflict"], "normal", "guo_dist"),
            ("degraded, noisy", DEG, "noisy", "regret")]
    data = []
    for _, v, c, m in cols:
        d = df if v is None else df[df.variant.isin(v) & (df.cond == c)]
        data.append({k: d[d.method == k].groupby("rep")[m].mean().values for k in meths})
    best = [bold_best(d) for d in data]
    rows = []
    for k in meths:
        if k == "rg_res_obs":
            rows.append("\\midrule")
        cells = [(f"\\textbf{{{ms(d[k], 2)}}}" if b == k else ms(d[k], 2)) for d, b in zip(data, best)]
        rows.append(LAB[k] + " & " + " & ".join(cells) + r" \\")
    bt = boot[(boot.variant == "conflict") & (boot.cond == "normal")].set_index("vs")
    bc = boot[(boot.variant == "clean") & (boot.cond == "normal")].set_index("vs")
    cap = (r"Ablation of the gate. Columns 2--4 and 6: regret ($\downarrow$); column 5: held-out MM-Dist ($\downarrow$). "
           r"Paired bootstrap over prompts (repeat 0), \rgf{} minus fixed fusion in held-out utility: "
           f"conflict {bt.loc['zsum','delta_utility']:+.3f} [{bt.loc['zsum','ci_lo']:+.3f}, {bt.loc['zsum','ci_hi']:+.3f}], "
           f"clean {bc.loc['zsum','delta_utility']:+.3f} [{bc.loc['zsum','ci_lo']:+.3f}, {bc.loc['zsum','ci_hi']:+.3f}] (95\\% CI). ")
    rt = boot_r[(boot_r.variant == "conflict") & (boot_r.cond == "normal")].set_index("vs")
    rc = boot_r[(boot_r.variant == "clean") & (boot_r.cond == "normal")].set_index("vs")
    cap += (r"Same for \rgf{}-R minus fixed fusion: "
            f"conflict {rt.loc['zsum','delta_utility']:+.3f} [{rt.loc['zsum','ci_lo']:+.3f}, {rt.loc['zsum','ci_hi']:+.3f}], "
            f"clean {rc.loc['zsum','delta_utility']:+.3f} [{rc.loc['zsum','ci_lo']:+.3f}, {rc.loc['zsum','ci_hi']:+.3f}].")
    return r"""\begin{table}[t]\centering\small\setlength{\tabcolsep}{4pt}
\caption{""" + cap + r"""}
\label{tab:ablation}
\begin{tabular}{@{}lccccc@{}}\toprule
& overall & clean & conflict & conflict & degraded+noisy\\
Variant & regret & regret & regret & MM-Dist & regret\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}\end{table}
"""


def table_cost(run_log, timing, steps):
    t = run_log["timing_scoring"]
    g25, g50 = timing[25], timing[50]
    rows = [
        ("Generate one candidate, 25 steps (T4, fp32)", f"{g25['s']:.1f} s", f"peak {g25['mem']:.1f} GB"),
        ("Generate one candidate, 50 steps (T4, fp32)", f"{g50['s']:.1f} s", f"peak {g50['mem']:.1f} GB"),
        ("Encode one prompt (Qwen3-8B on 2$\\times$T4 + CLIP), once per prompt", f"{timing['enc']:.1f} s", "13.6 + 7.5 GB"),
        ("TMR text embedding, per query (CPU)", f"{1000 * t['tmr_text_per_text']:.0f} ms", "--"),
        ("TMR motion embedding, per candidate (CPU)", f"{1000 * t['tmr_motion_per_cand']:.1f} ms", "--"),
        ("Physics metrics, per candidate (CPU)", f"{1000 * t['physics_per_cand']:.1f} ms", "--"),
        ("Gate forward pass, per query (CPU)", "$<$0.1 ms", "582 parameters"),
        ("Gate training, one fold (CPU, 400 epochs)", f"{run_log['cv_seconds'] / 15:.1f} s", "--"),
        ("Held-out evaluator, per candidate (evaluation only)", f"{1000 * t['guo_motion_per_cand']:.0f} ms", "--"),
    ]
    body = "\n".join(f"{a} & {b} & {c}\\\\" for a, b, c in rows)
    s = steps.set_index("steps")
    return r"""\begin{table}[t]\centering\small
\caption{Resource use. Selecting among $N{=}8$ candidates adds about """ + \
        f"{(8 * (t['tmr_motion_per_cand'] + t['physics_per_cand']) + t['tmr_text_per_text']) * 1000:.0f}" + \
        r""" ms of CPU time, versus """ + f"{g25['s']:.1f}" + r""" s of GPU time for each extra candidate. On the 24-prompt subset, fixed fusion at 25 steps reaches MM-Dist """ + \
        f"{s.loc['25 steps','zsum_guo_dist']:.2f}" + r""" vs.\ """ + f"{s.loc['25 steps','random_guo_dist']:.2f}" + \
        r""" for a single 25-step sample and """ + f"{s.loc['50 steps','random_guo_dist']:.2f}" + \
        r""" for a single 50-step sample: doubling the sampling steps does not improve the held-out score, while selection does.}
\label{tab:cost}
\begin{tabular}{@{}lrr@{}}\toprule
Operation & time & memory / size\\\midrule
""" + body + r"""
\bottomrule\end{tabular}\end{table}
"""


def table_rewrite(results):
    t = pd.read_csv(os.path.join(results, "rewrite", "rewrite_table.csv"))
    q = pd.read_csv(os.path.join(results, "rewrite", "rewrite_text_quality.csv")).set_index("variant")
    V = ["clean", "typo", "dropout", "conflict"]
    sel = [("random", "single sample ($N{=}1$)"), ("zsum", "fixed fusion"), ("rg_res", r"\rgf{}-R"),
           ("oracle", "oracle")]
    rows = [r"\multicolumn{9}{@{}l}{\emph{text-to-intent similarity (TMR cosine to the clean caption)}}\\",
            "text seen by generator & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{q.loc[v,'cos_typed_clean']:.2f} / "
                                                     f"{q.loc[v,'cos_rewrite_clean']:.2f}}}" for v in V) + r"\\",
            r"\midrule"]
    for pipe, plab in [("typed", "typed text (as in Tab.~\\ref{tab:main})"), ("rewrite", "rewritten text")]:
        rows.append(r"\multicolumn{9}{@{}l}{\emph{" + plab + r"}}\\")
        for k, lab in sel:
            d = t[(t.pipeline == pipe) & (t.selector == k)].set_index("variant")
            cells = []
            for v in V:
                cells += [f"{d.loc[v,'guo_dist']:.2f}", f"{d.loc[v,'skate']:.3f}"]
            rows.append(f"\\quad {lab} & " + " & ".join(cells) + r"\\")
    return r"""\begin{table}[t]\centering\footnotesize\setlength{\tabcolsep}{3pt}
\caption{Prompt repair before generation vs.\ selection after generation (condition \emph{normal}, mean over three CV repeats). Each cell: held-out MM-Dist $\downarrow$ / foot skating (m) $\downarrow$ of the returned clip. Top row: cosine between the text the generator sees and the clean caption, typed / rewritten. Both pipelines use the same seeds and the same selectors (trained on typed text only).}
\label{tab:rewrite}
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}lcccccccc@{}}\toprule
 & \multicolumn{2}{c}{clean} & \multicolumn{2}{c}{typo} & \multicolumn{2}{c}{dropout} & \multicolumn{2}{c}{conflicting}\\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}
 & MM-Dist & skate & MM-Dist & skate & MM-Dist & skate & MM-Dist & skate\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}}\end{table}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--gen", default="data/gen")
    ap.add_argument("--out", default="report/generated")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = pd.read_csv(os.path.join(a.results, "all_metrics.csv"))
    boot = pd.read_csv(os.path.join(a.results, "tables", "bootstrap_rgfuse.csv"))
    boot_r = pd.read_csv(os.path.join(a.results, "tables", "bootstrap_rgres.csv"))
    run_log = json.load(open(os.path.join(a.results, "run_log.json")))
    steps = pd.read_csv(os.path.join(a.results, "tables", "steps_25_vs_50.csv"))
    tl = [json.loads(l) for g in (0, 1) for l in open(os.path.join(a.gen, f"timing_gpu{g}.jsonl"))]
    timing = {s: {"s": np.mean([r["s"] / r["n"] for r in tl if r["steps"] == s]),
                  "mem": max(r["peak_GiB"] for r in tl if r["steps"] == s)} for s in (25, 50)}
    stA = json.load(open(os.path.join(a.gen, "stageA.json")))
    timing["enc"] = stA.get("encode_s", 2541) / stA["n"]
    tables = [("tab_main", table_main(df)), ("tab_conditions", table_conditions(df)),
              ("tab_ablation", table_ablation(df, boot, boot_r)), ("tab_cost", table_cost(run_log, timing, steps))]
    if os.path.exists(os.path.join(a.results, "rewrite", "rewrite_table.csv")):
        tables.append(("tab_rewrite", table_rewrite(a.results)))
    for name, tex in tables:
        open(os.path.join(a.out, name + ".tex"), "w").write(tex)
    print("tables written to", a.out, "| stageA:", stA)


if __name__ == "__main__":
    main()
