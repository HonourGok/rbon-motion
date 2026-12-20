"""Prompt-rewrite baseline vs verifier-side selection (and their combination).

Pipelines, for every text variant v the user may type:
  orig  : generator sees the typed text v;            selector scores against v
  rw    : generator sees LLM-rewritten text rw(v);    selector scores against rw(v)
Selectors: single sample (N=1), semantic, physics, fixed fusion, RG-Fuse, RG-Fuse-R, oracle.
The gates are the ones of the main experiment: trained in the same 5-fold CV on the *original* variants only,
then applied to the held-out prompts of both pools. Evidence condition: normal.

Candidate pools differ between pipelines, so pools are compared on absolute held-out metrics
(MM-Dist / R-precision to the clean caption, physics), not on within-pool regret.

python scripts/rewrite_analysis.py --scores results/scores.npz --scores_rw results/scores_rw.npz \
    --prompts_rw results/prompts_rw.json --gen_rw data/gen_rw --out results/rewrite
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rbon.evaluate import LAM_GRID, held_out_utility, metrics_for  # noqa: E402
from rbon.select import GatedFusion, build_sets, cos, pick_fixed  # noqa: E402

VARIANTS = ["clean", "typo", "dropout", "conflict"]
PER_VARIANT = ("tmr_m", "tmr_m_noisy", "guo_m", "phys", "phys_noisy", "tmr_t_obs", "wp_ratio", "n_words")
SELECTORS = ["random", "sem", "phys", "zsum", "rg_fuse", "rg_res", "oracle"]


def load(scores, names):
    raw = dict(np.load(scores, allow_pickle=True))
    va = [str(v) for v in raw["variants"]]
    idx = [va.index(v) for v in names]
    return {k: (v[:, idx] if k in PER_VARIANT else v) for k, v in raw.items()}


def merged(S, R):
    out = dict(S)
    for k in PER_VARIANT:
        out[k] = np.concatenate([S[k], R[k]], axis=1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--scores_rw", required=True)
    ap.add_argument("--prompts_rw", required=True)
    ap.add_argument("--gen_rw", default=None, help="for rewrite/generation timing logs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=400)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rwv = [f"{v}_rw" for v in VARIANTS]
    ALLV = VARIANTS + rwv
    S = merged(load(a.scores, VARIANTS), load(a.scores_rw, rwv))
    sets = build_sets(S, ALLV, conds=("normal",))
    P = S["tmr_t_clean"].shape[0]

    train_sets = build_sets(S, VARIANTS, conds=("normal", "text_missing", "phys_missing", "noisy"))
    rows, choices = [], []
    for rep in range(a.repeats):
        rng = np.random.default_rng(100 + rep)                       # same folds as run_cv
        folds = np.array_split(rng.permutation(P), 5)
        choice = defaultdict(dict)
        for f, test_p in enumerate(folds):
            test_p = set(test_p.tolist())
            tr = [q for q in train_sets if q.pid not in test_p]
            te = [q for q in sets if q.pid in test_p]
            models = {"rg_fuse": GatedFusion(epochs=a.epochs, seed=rep * 10 + f).fit(tr),
                      "rg_res": GatedFusion(epochs=a.epochs, seed=rep * 10 + f, residual=True,
                                            lam_grid=LAM_GRID).fit(tr)}
            for m, mdl in models.items():
                idx, _ = mdl.pick(te)
                for q, i in zip(te, idx):
                    choice[(m, q.variant)][q.pid] = int(i)
            for q in te:
                for m in ["sem", "phys", "zsum"]:
                    choice[(m, q.variant)][q.pid] = pick_fixed(q, m)
                u, _ = held_out_utility(S, q.pid, ALLV.index(q.variant))
                choice[("oracle", q.variant)][q.pid] = int(np.argmax(u))
                choice[("first", q.variant)][q.pid] = 0
            print(f"rep {rep} fold {f}", flush=True)
        choices.append(choice)
        for vi, v in enumerate(ALLV):
            for m in SELECTORS:
                if m == "random":
                    mt = metrics_for(S, ALLV, choice[("first", v)], vi, random_draws=10, seed=rep)
                else:
                    mt = metrics_for(S, ALLV, choice[(m, v)], vi, seed=rep)
                base = v.replace("_rw", "")
                rows.append({"rep": rep, "pipeline": "rewrite" if v.endswith("_rw") else "typed", "variant": base,
                             "selector": m, **mt})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "rewrite_metrics.csv"), index=False)
    cols = ["guo_dist", "R@1", "R@3", "skate", "jerk"]
    g = df.groupby(["pipeline", "variant", "selector"])[cols]
    tab = g.mean().round(4).join(g.std().round(4), rsuffix="_std").reset_index()
    tab.to_csv(os.path.join(a.out, "rewrite_table.csv"), index=False)

    # paired bootstrap on per-prompt MM-Dist (repeat 0): lower is better, report b - a (positive = a better)
    def dist(v, m, ch):
        vi = ALLV.index(v)
        pids = sorted(ch[(m, v)])
        c = np.array([ch[(m, v)][p] for p in pids])
        return np.linalg.norm(S["guo_m"][pids, vi][np.arange(len(pids)), c] - S["guo_t_clean"][pids], axis=-1)

    def exp_dist(v):                                                   # N=1: expectation over candidates
        vi = ALLV.index(v)
        return np.linalg.norm(S["guo_m"][:, vi] - S["guo_t_clean"][:, None], axis=-1).mean(1)

    comps = [("rewrite+rg_res", "typed+rg_res"), ("rewrite+N1", "typed+rg_res"), ("rewrite+rg_res", "rewrite+N1"),
             ("rewrite+zsum", "typed+zsum"), ("typed+rg_res", "typed+N1"), ("rewrite+N1", "typed+N1")]
    bs, rng = [], np.random.default_rng(0)
    ch = choices[0]
    for v in VARIANTS:
        def get(spec):
            pipe, m = spec.split("+")
            vv = f"{v}_rw" if pipe == "rewrite" else v
            return exp_dist(vv) if m == "N1" else dist(vv, m, ch)
        for A, B in comps:
            d = get(B) - get(A)
            boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
            bs.append({"variant": v, "a": A, "b": B, "mmdist_gain_a_over_b": float(d.mean()),
                       "ci_lo": float(np.percentile(boot, 2.5)), "ci_hi": float(np.percentile(boot, 97.5))})
    pd.DataFrame(bs).to_csv(os.path.join(a.out, "rewrite_bootstrap.csv"), index=False)

    # how much of the intent does the rewrite recover? (selector-side TMR text space)
    ps = json.load(open(a.prompts_rw))
    tq = []
    for vi, v in enumerate(VARIANTS):
        t_obs = S["tmr_t_obs"][:, vi]; t_rw = S["tmr_t_obs"][:, len(VARIANTS) + vi]; t_c = S["tmr_t_clean"]
        c_obs = np.array([cos(t_obs[p][None], t_c[p][None])[0, 0] for p in range(P)])
        c_rw = np.array([cos(t_rw[p][None], t_c[p][None])[0, 0] for p in range(P)])
        row = {"variant": v, "cos_typed_clean": float(c_obs.mean()), "cos_rewrite_clean": float(c_rw.mean()),
               "parse_ok": float(np.mean([p["rewrite_ok"][v] for p in ps])),
               "unchanged": float(np.mean([p["texts"][f"{v}_rw"].strip().lower().rstrip(".") ==
                                           p["texts"][v].strip().lower().rstrip(".") for p in ps])),
               "words_typed": float(np.mean([len(p["texts"][v].split()) for p in ps])),
               "words_rewrite": float(np.mean([len(p["texts"][f"{v}_rw"].split()) for p in ps]))}
        if v == "conflict":                                           # is the contradictory clause still there?
            part = np.array([cos(t_rw[p][None], t_c[ps[p]["conflict_partner"]][None])[0, 0] for p in range(P)])
            row["cos_rewrite_partner"] = float(part.mean())
            row["closer_to_partner"] = float(np.mean(part > c_rw))
        tq.append(row)
    pd.DataFrame(tq).to_csv(os.path.join(a.out, "rewrite_text_quality.csv"), index=False)

    # surface-form sensitivity: rewrites that keep exactly the same words (only case / punctuation change)
    import re
    norm = lambda t: re.sub(r"[^a-z ]", "", t.lower()).split()
    sf, rng2 = [], np.random.default_rng(1)
    for vi, v in enumerate(VARIANTS):
        ri = len(VARIANTS) + vi
        groups = {"identical": [p["pid"] for p in ps if p["texts"][f"{v}_rw"] == p["texts"][v]],
                  "case_punct_only": [p["pid"] for p in ps if p["texts"][f"{v}_rw"] != p["texts"][v]
                                      and norm(p["texts"][f"{v}_rw"]) == norm(p["texts"][v])],
                  "reworded": [p["pid"] for p in ps if norm(p["texts"][f"{v}_rw"]) != norm(p["texts"][v])]}
        for gname, ids in groups.items():
            if len(ids) < 2:
                continue
            ids = np.array(ids)
            for k, key in [(0, "skate"), (3, "jerk")]:
                d = S["phys"][ids, ri, :, k].mean(1) - S["phys"][ids, vi, :, k].mean(1)   # per prompt, N=1 expectation
                boot = [d[rng2.integers(0, len(d), len(d))].mean() for _ in range(2000)]
                sf.append({"variant": v, "group": gname, "n_prompts": len(ids), "metric": key,
                           "typed": float(S["phys"][ids, vi, :, k].mean()), "rewrite": float(S["phys"][ids, ri, :, k].mean()),
                           "diff": float(d.mean()), "ci_lo": float(np.percentile(boot, 2.5)),
                           "ci_hi": float(np.percentile(boot, 97.5))})
            g_t = np.linalg.norm(S["guo_m"][ids, vi] - S["guo_t_clean"][ids][:, None], axis=-1).mean(1)
            g_r = np.linalg.norm(S["guo_m"][ids, ri] - S["guo_t_clean"][ids][:, None], axis=-1).mean(1)
            d = g_r - g_t
            boot = [d[rng2.integers(0, len(d), len(d))].mean() for _ in range(2000)]
            sf.append({"variant": v, "group": gname, "n_prompts": len(ids), "metric": "guo_dist",
                       "typed": float(g_t.mean()), "rewrite": float(g_r.mean()), "diff": float(d.mean()),
                       "ci_lo": float(np.percentile(boot, 2.5)), "ci_hi": float(np.percentile(boot, 97.5))})
    pd.DataFrame(sf).to_csv(os.path.join(a.out, "rewrite_surface_form.csv"), index=False)
    print(pd.DataFrame(sf).round(3).to_string())

    # cost of the rewrite stage (Kaggle log)
    if a.gen_rw and os.path.exists(os.path.join(a.gen_rw, "rewrites.json")):
        st = json.load(open(os.path.join(a.gen_rw, "rewrites.json")))["stats"]
        log = json.load(open(os.path.join(a.gen_rw, "run_log.json"))) if os.path.exists(
            os.path.join(a.gen_rw, "run_log.json")) else {}
        json.dump({"rewrite": st, "rewrite_s_per_prompt_2xT4": st["gen_s"] / st["n"], "run_log": log},
                  open(os.path.join(a.out, "rewrite_cost.json"), "w"), indent=1)
    print(tab[tab.selector.isin(["random", "zsum", "rg_res", "oracle"])].pivot_table(
        index=["pipeline", "selector"], columns="variant", values="guo_dist").round(3))
    print(pd.DataFrame(bs).round(3).to_string())
    print(pd.DataFrame(tq).round(3).to_string())


if __name__ == "__main__":
    main()
