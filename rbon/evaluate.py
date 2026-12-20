"""Cross-validated evaluation of all selectors under every text variant and evidence condition.

Held-out metrics are computed on the *selected* candidate against the *clean* intent caption:
  guo_dist  Euclidean text-motion distance in the official HumanML3D evaluator space (MM-Dist, lower=better)
  R@1, R@3  HumanML3D R-precision (batches of 32 prompts, averaged over shuffles; higher=better)
  physics   skate / penetration / float / jerk / bone_cv on clean joints (lower=better)
  tmr_clean in-loop semantic score (selector-side model, reported separately; not a held-out metric)
  regret    gap to the per-set oracle under the held-out utility z(-guo_dist) - mean z(log1p phys)
"""
from __future__ import annotations

import json
from collections import defaultdict
from typing import Dict, List

import numpy as np

from .motion import PHYS_KEYS
from .select import R_DISP, R_TEXT, GatedFusion, build_sets, cos, pick_fixed, zscore

LAM_GRID = [3.0, 1.0, 0.3, 0.1, 0.03, 0.0]     # descending: ties go to the stronger pull towards fixed fusion
METHODS = ["random", "sem", "phys", "zsum", "heur", "global", "rg_obs", "rg_text", "rg_disp", "rg_fuse",
           "rg_res_obs", "rg_res", "oracle"]
LEARNED = {"global": dict(conditional=False), "rg_obs": dict(target="obs"), "rg_text": dict(feat_idx=R_TEXT),
           "rg_disp": dict(feat_idx=R_DISP), "rg_fuse": dict(),
           "rg_res": dict(residual=True, lam_grid=LAM_GRID),
           "rg_res_obs": dict(residual=True, lam_grid=LAM_GRID, target="obs")}


def held_out_utility(S, p, vi):
    d = np.linalg.norm(S["guo_m"][p, vi] - S["guo_t_clean"][p][None], axis=-1)
    return zscore(-d) - zscore(np.log1p(S["phys"][p, vi])).mean(1), d


def r_precision(T, M, batch=32, top_k=3, n_shuffle=20, seed=0):
    rng = np.random.default_rng(seed)
    hits, cnt = np.zeros(top_k), 0
    for _ in range(n_shuffle):
        order = rng.permutation(len(T))
        for i in range(0, len(T) - batch + 1, batch):
            idx = order[i:i + batch]
            d = np.linalg.norm(M[idx][:, None] - T[idx][None], axis=-1)
            rank = (d < np.diag(d)[:, None]).sum(1)
            hits += [(rank <= k).sum() for k in range(top_k)]
            cnt += len(idx)
    return hits / cnt


def run_cv(S: Dict[str, np.ndarray], variants: List[str], n_folds=5, repeats=3, epochs=400, verbose=True):
    sets = build_sets(S, variants)
    P = S["tmr_t_clean"].shape[0]
    results = []           # one dict per repeat: (method, variant, cond) -> chosen index per prompt
    gate_w = []
    lam_log = []
    for rep in range(repeats):
        rng = np.random.default_rng(100 + rep)
        folds = np.array_split(rng.permutation(P), n_folds)
        choice = defaultdict(dict)
        for f, test_p in enumerate(folds):
            test_p = set(test_p.tolist())
            tr = [q for q in sets if q.pid not in test_p]
            te = [q for q in sets if q.pid in test_p]
            models = {m: GatedFusion(epochs=epochs, seed=rep * 10 + f, **kw).fit(tr) for m, kw in LEARNED.items()}
            for m in ("rg_res", "rg_res_obs"):
                lam_log.append({"rep": rep, "fold": f, "method": m, "lam": models[m].lam,
                                "inner_val": {str(k): v for k, v in models[m].lam_scores.items()}})
            for m, mdl in models.items():
                idx, W = mdl.pick(te)
                for q, i, w in zip(te, idx, W):
                    choice[(m, q.variant, q.cond)][q.pid] = int(i)
                    if m in ("rg_fuse", "rg_res"):
                        gate_w.append({"rep": rep, "method": m, "pid": q.pid, "variant": q.variant,
                                       "cond": q.cond, "w": w.round(4).tolist()})
            # hand-crafted reliability heuristic (QMF-style, no learning): semantic weight = text typicality
            # rescaled with training-fold quantiles; physics weight fixed; missing channels drop out
            typ = np.array([q.r[3] for q in tr if q.r[9] == 0])
            lo, hi = np.percentile(typ, 10), np.percentile(typ, 90)
            for q in te:
                for m in ["sem", "phys", "zsum"]:
                    choice[(m, q.variant, q.cond)][q.pid] = pick_fixed(q, m)
                w0 = 0.0 if q.r[9] else float(np.clip((q.r[3] - lo) / (hi - lo + 1e-9), 0, 1))
                choice[("heur", q.variant, q.cond)][q.pid] = pick_fixed(q, "weights", np.array([w0] + [0.2] * 5))
                u, _ = held_out_utility(S, q.pid, variants.index(q.variant))
                choice[("oracle", q.variant, q.cond)][q.pid] = int(np.argmax(u))
            if verbose:
                print(f"rep {rep} fold {f}: rg_fuse loss {models['rg_fuse'].final_loss:.3f}", flush=True)
        results.append(choice)
    run_cv.lam_log = lam_log
    return sets, results, gate_w


def metrics_for(S, variants, choice_m: Dict[int, int], vi: int, random_draws=0, seed=0):
    """Metrics of one (method, variant, cond) selection over all prompts."""
    pids = sorted(choice_m)
    T = S["guo_t_clean"][pids]
    if random_draws:  # exact expectation for per-prompt metrics, Monte-Carlo for R-precision
        N = S["guo_m"].shape[2]
        rng = np.random.default_rng(seed)
        out = {}
        d = np.linalg.norm(S["guo_m"][pids, vi] - T[:, None], axis=-1)
        out["guo_dist"] = float(d.mean())
        rp = np.mean([r_precision(T, S["guo_m"][pids, vi][np.arange(len(pids)), rng.integers(0, N, len(pids))],
                                  n_shuffle=2, seed=k) for k in range(random_draws)], 0)
        out["R@1"], out["R@3"] = float(rp[0]), float(rp[2])
        for k, name in enumerate(PHYS_KEYS):
            out[name] = float(S["phys"][pids, vi, :, k].mean())
        out["tmr_clean"] = float(np.mean([cos(S["tmr_t_clean"][p][None], S["tmr_m"][p, vi])[0].mean() for p in pids]))
        out["regret"] = float(np.mean([held_out_utility(S, p, vi)[0].max() - held_out_utility(S, p, vi)[0].mean()
                                       for p in pids]))
        return out
    c = np.array([choice_m[p] for p in pids])
    M = S["guo_m"][pids, vi][np.arange(len(pids)), c]
    out = {"guo_dist": float(np.linalg.norm(M - T, axis=-1).mean())}
    rp = r_precision(T, M, seed=seed)
    out["R@1"], out["R@3"] = float(rp[0]), float(rp[2])
    ph = S["phys"][pids, vi][np.arange(len(pids)), c]
    for k, name in enumerate(PHYS_KEYS):
        out[name] = float(ph[:, k].mean())
    out["tmr_clean"] = float(np.mean([cos(S["tmr_t_clean"][p][None], S["tmr_m"][p, vi][ci][None])[0, 0]
                                      for p, ci in zip(pids, c)]))
    out["regret"] = float(np.mean([held_out_utility(S, p, vi)[0].max() - held_out_utility(S, p, vi)[0][ci]
                                   for p, ci in zip(pids, c)]))
    return out


def summarise(S, variants, results, conds=("normal", "text_missing", "phys_missing", "noisy")):
    rows = []
    for rep, choice in enumerate(results):
        for vi, v in enumerate(variants):
            for c in conds:
                for m in METHODS:
                    if m == "random":
                        any_key = next(k for k in choice if k[1] == v and k[2] == c)
                        mt = metrics_for(S, variants, choice[any_key], vi, random_draws=10, seed=rep)
                    else:
                        mt = metrics_for(S, variants, choice[(m, v, c)], vi, seed=rep)
                    rows.append({"rep": rep, "method": m, "variant": v, "cond": c, **mt})
    return rows


def paired_bootstrap(S, variants, choice, a, b, v, c, n=2000, seed=0):
    """95% CI of the per-prompt held-out-utility difference (method a - method b)."""
    vi = variants.index(v)
    pids = sorted(choice[(a, v, c)])
    diff = np.array([held_out_utility(S, p, vi)[0][choice[(a, v, c)][p]] -
                     held_out_utility(S, p, vi)[0][choice[(b, v, c)][p]] for p in pids])
    rng = np.random.default_rng(seed)
    bs = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n)]
    return float(diff.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
