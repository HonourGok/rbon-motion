"""Run every experiment of the report from `scores.npz` and write tables (CSV/LaTeX) and figures.

python scripts/run_experiments.py --scores results/scores.npz --gen_meta results/gen_meta --out results
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rbon.evaluate import METHODS, held_out_utility, paired_bootstrap, run_cv, summarise  # noqa: E402
from rbon.select import R_NAMES  # noqa: E402

VARIANTS = ["clean", "typo", "dropout", "conflict"]
CONDS = ["normal", "text_missing", "phys_missing", "noisy"]
COLS = ["guo_dist", "R@1", "R@3", "skate", "penetration", "float", "jerk", "bone_cv", "tmr_clean", "regret"]
NAMES = {"random": "Single sample (N=1)", "sem": "Semantic only (TMR)", "phys": "Physics only",
         "zsum": "Fixed late fusion (equal z)", "heur": "Heuristic reliability weights (no learning)", "global": "Learned global weights (A1)",
         "rg_obs": "RG-Fuse w/o privileged target (A2)", "rg_text": "RG-Fuse text cues only (A3)",
         "rg_disp": "RG-Fuse dispersion cues only (A4)", "rg_fuse": "RG-Fuse (ours)",
         "rg_res": "RG-Fuse-R, residual gate (ours)", "rg_res_obs": "RG-Fuse-R w/o privileged target",
         "oracle": "Oracle (upper bound)"}


def sub_n(S, n, rng):
    """Keep a random subset of n candidates per (prompt, variant)."""
    S2 = dict(S)
    P, V, N = S["guo_m"].shape[:3]
    idx = np.stack([[rng.choice(N, n, replace=False) for _ in range(V)] for _ in range(P)])
    for k in ["tmr_m", "tmr_m_noisy", "guo_m", "phys", "phys_noisy"]:
        S2[k] = np.take_along_axis(S[k], idx.reshape(P, V, n, *([1] * (S[k].ndim - 3))), axis=2)
    return S2


def mean_std(df, by):
    g = df.groupby(by)[COLS]
    m, s = g.mean(), g.std().fillna(0)
    return m, s


def fmt_table(m, s, methods, cols, lower_better):
    rows = []
    for meth in methods:
        r = {"Method": NAMES[meth]}
        for c in cols:
            r[c] = f"{m.loc[meth, c]:.3f} ± {s.loc[meth, c]:.3f}"
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--skip_n_curve", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(os.path.join(a.out, "tables"), exist_ok=True)
    raw = dict(np.load(a.scores, allow_pickle=True))
    variants_all = [str(v) for v in raw["variants"]]
    vi_main = [variants_all.index(v) for v in VARIANTS]
    S = {k: (v[:, vi_main] if k in ("tmr_m", "tmr_m_noisy", "guo_m", "phys", "phys_noisy", "tmr_t_obs",
                                    "wp_ratio", "n_words") else v) for k, v in raw.items()}
    log = {"timing_scoring": json.loads(str(raw["timing"]))}

    # ---------------- main CV run (all methods, variants, conditions) ----------------
    t0 = time.time()
    sets, results, gate_w = run_cv(S, VARIANTS, repeats=a.repeats, epochs=a.epochs, verbose=False)
    log["cv_seconds"] = time.time() - t0
    rows = summarise(S, VARIANTS, results, CONDS)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "all_metrics.csv"), index=False)
    json.dump(run_cv.lam_log, open(os.path.join(a.out, "lambda_selection.json"), "w"), indent=1)
    pd.DataFrame(gate_w).to_json(os.path.join(a.out, "gate_weights.jsonl"), orient="records", lines=True)
    json.dump({f"{m}|{v}|{c}": {str(p): i for p, i in ch.items()} for (m, v, c), ch in results[0].items()},
              open(os.path.join(a.out, "choices_rep0.json"), "w"))

    # Table A: clean prompts, normal evidence (what does each modality contribute?)
    for v in VARIANTS:
        for c in CONDS:
            d = df[(df.variant == v) & (df.cond == c)]
            m, s = mean_std(d, "method")
            fmt_table(m, s, METHODS, COLS, None).to_csv(os.path.join(a.out, "tables", f"{v}_{c}.csv"), index=False)
    # Table B: averaged over degraded text variants, per condition
    d = df[df.variant != "clean"].groupby(["rep", "method", "cond"])[COLS].mean().reset_index()
    for c in CONDS:
        m, s = mean_std(d[d.cond == c], "method")
        fmt_table(m, s, METHODS, COLS, None).to_csv(os.path.join(a.out, "tables", f"degraded_{c}.csv"), index=False)
    # overall table: mean over all 16 variant x condition cells
    d = df.groupby(["rep", "method"])[COLS].mean().reset_index()
    m, s = mean_std(d, "method")
    fmt_table(m, s, METHODS, COLS, None).to_csv(os.path.join(a.out, "tables", "overall.csv"), index=False)

    # paired bootstrap of RG-Fuse vs strongest fixed baselines, per variant/cond (repeat 0)
    bs = []
    for v in VARIANTS:
        for c in CONDS:
            for b in ["zsum", "heur", "global", "sem", "phys", "rg_obs"]:
                mean, lo, hi = paired_bootstrap(S, VARIANTS, results[0], "rg_fuse", b, v, c)
                bs.append({"variant": v, "cond": c, "vs": b, "delta_utility": mean, "ci_lo": lo, "ci_hi": hi})
    pd.DataFrame(bs).to_csv(os.path.join(a.out, "tables", "bootstrap_rgfuse.csv"), index=False)
    bs = []
    for v in VARIANTS:
        for c in CONDS:
            for b in ["zsum", "heur", "rg_fuse", "rg_res_obs", "sem", "phys"]:
                mean, lo, hi = paired_bootstrap(S, VARIANTS, results[0], "rg_res", b, v, c)
                bs.append({"variant": v, "cond": c, "vs": b, "delta_utility": mean, "ci_lo": lo, "ci_hi": hi})
    pd.DataFrame(bs).to_csv(os.path.join(a.out, "tables", "bootstrap_rgres.csv"), index=False)

    # ---------------- quality vs N (resource trade-off) ----------------
    if not a.skip_n_curve:
        curve = []
        for n in [1, 2, 4, 8]:
            for rep in range(a.repeats):
                rng = np.random.default_rng(1000 + rep)
                Sn = sub_n(S, n, rng) if n < S["guo_m"].shape[2] else S
                if n == 1:
                    for v in VARIANTS:
                        vi = VARIANTS.index(v)
                        d = np.linalg.norm(Sn["guo_m"][:, vi, 0] - Sn["guo_t_clean"], axis=-1).mean()
                        curve.append({"N": 1, "rep": rep, "method": "any", "variant": v, "guo_dist": float(d),
                                      "jerk": float(Sn["phys"][:, vi, 0, 3].mean()),
                                      "skate": float(Sn["phys"][:, vi, 0, 0].mean())})
                    continue
                _, res_n, _ = run_cv(Sn, VARIANTS, repeats=1, epochs=a.epochs, verbose=False)
                rows_n = summarise(Sn, VARIANTS, res_n, ["normal"])
                for r in rows_n:
                    if r["method"] in ("sem", "phys", "zsum", "rg_fuse", "rg_res", "oracle"):
                        curve.append({"N": n, "rep": rep, "method": r["method"], "variant": r["variant"],
                                      "guo_dist": r["guo_dist"], "jerk": r["jerk"], "skate": r["skate"]})
        pd.DataFrame(curve).to_csv(os.path.join(a.out, "n_curve.csv"), index=False)

    # ---------------- 25 vs 50 sampling steps subset ----------------
    if "clean_s50" in variants_all:
        vi50, vi25 = variants_all.index("clean_s50"), variants_all.index("clean")
        have = ~np.isnan(raw["guo_m"][:, vi50, 0, 0])
        pids = np.where(have)[0]
        rec = []
        for name, vi in [("25 steps", vi25), ("50 steps", vi50)]:
            g = raw["guo_m"][pids, vi]; t = raw["guo_t_clean"][pids]
            d = np.linalg.norm(g - t[:, None], axis=-1)
            ph = raw["phys"][pids, vi]
            sem = np.einsum("pnd,pd->pn", raw["tmr_m"][pids, vi] / np.linalg.norm(raw["tmr_m"][pids, vi], axis=-1,
                                                                                    keepdims=True),
                            raw["tmr_t_clean"][pids] / np.linalg.norm(raw["tmr_t_clean"][pids], axis=-1,
                                                                      keepdims=True))
            zs = (sem - sem.mean(1, keepdims=True)) / (sem.std(1, keepdims=True) + 1e-6)
            lp = np.log1p(ph); zp = ((lp - lp.mean(1, keepdims=True)) / (lp.std(1, keepdims=True) + 1e-6)).mean(-1)
            pick = np.argmax(zs - zp, 1)
            rec.append({"steps": name, "random_guo_dist": float(d.mean()),
                        "zsum_guo_dist": float(d[np.arange(len(pids)), pick].mean()),
                        "random_jerk": float(ph[..., 3].mean()),
                        "zsum_jerk": float(ph[np.arange(len(pids)), pick, 3].mean()),
                        "random_skate": float(ph[..., 0].mean()),
                        "zsum_skate": float(ph[np.arange(len(pids)), pick, 0].mean()), "n_prompts": int(len(pids))})
        pd.DataFrame(rec).to_csv(os.path.join(a.out, "tables", "steps_25_vs_50.csv"), index=False)

    json.dump(log, open(os.path.join(a.out, "run_log.json"), "w"), indent=1)
    print("done", json.dumps(log)[:500])


if __name__ == "__main__":
    main()
