"""Sensitivity of the residual gate (RG-Fuse-R) to its deviation penalty lambda.

lambda -> infinity recovers fixed late fusion exactly; lambda = 0 is an unregularised residual gate.
Same 5-fold x repeats protocol and folds as run_experiments.py; lambda is fixed (not tuned) per run.

python scripts/lambda_sweep.py --scores results/scores.npz --out results
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rbon.evaluate import held_out_utility  # noqa: E402
from rbon.select import GatedFusion, build_sets  # noqa: E402

VARIANTS = ["clean", "typo", "dropout", "conflict"]
LAMS = [0.0, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=400)
    a = ap.parse_args()
    raw = dict(np.load(a.scores, allow_pickle=True))
    va = [str(v) for v in raw["variants"]]
    vi = [va.index(v) for v in VARIANTS]
    S = {k: (v[:, vi] if k in ("tmr_m", "tmr_m_noisy", "guo_m", "phys", "phys_noisy", "tmr_t_obs", "wp_ratio",
                               "n_words") else v) for k, v in raw.items()}
    sets = build_sets(S, VARIANTS)
    P = S["tmr_t_clean"].shape[0]
    U = {(p, v): held_out_utility(S, p, VARIANTS.index(v)) for p in range(P) for v in VARIANTS}
    rows = []
    for rep in range(a.repeats):
        rng = np.random.default_rng(100 + rep)                      # identical folds to run_cv
        folds = np.array_split(rng.permutation(P), 5)
        for f, test_p in enumerate(folds):
            test_p = set(test_p.tolist())
            tr = [q for q in sets if q.pid not in test_p]
            te = [q for q in sets if q.pid in test_p]
            for lam in LAMS:
                m = GatedFusion(residual=True, lam=lam, epochs=a.epochs, seed=rep * 10 + f).fit(tr)
                idx, _ = m.pick(te)
                for q, i in zip(te, idx):
                    u, d = U[(q.pid, q.variant)]
                    rows.append({"rep": rep, "lam": lam, "variant": q.variant, "cond": q.cond, "pid": q.pid,
                                 "regret": float(u.max() - u[i]), "guo_dist": float(d[i])})
            print(f"rep {rep} fold {f} done", flush=True)
    df = pd.DataFrame(rows)
    out = (df.groupby(["rep", "lam", "variant", "cond"])[["regret", "guo_dist"]].mean().reset_index())
    out.to_csv(os.path.join(a.out, "lambda_sweep.csv"), index=False)
    print(out[out.cond == "normal"].groupby(["lam", "variant"]).regret.mean().unstack().round(3))


if __name__ == "__main__":
    main()
