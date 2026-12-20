"""Failure analysis: where does RG-Fuse lose, and why?

Outputs (results/failure/):
  per_category.csv   regret of each selector by motion category x text variant
  worst_cases.csv    queries where RG-Fuse is furthest from the oracle, with evidence summary
  loss_vs_fixed.csv  queries where RG-Fuse picks a worse clip than fixed fusion (held-out utility)
  pool_quality.csv   whether failures come from the selector or from the candidate pool
"""
import argparse
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rbon.evaluate import held_out_utility  # noqa: E402
from rbon.select import cos  # noqa: E402

CATS = [("locomotion", r"\b(walk|walks|walking|run|runs|running|jog|jogs|step|steps|stroll|march|forward|backward|circle)\b"),
        ("object", r"\b(pick|picks|throw|throws|lift|lifts|ball|chair|box|object|something|carry|carries|place|places)\b"),
        ("dance/acrobatic", r"\b(dance|dances|dancing|spin|spins|jump|jumps|kick|kicks|cartwheel|hop|hops|flip)\b"),
        ("ground/sit", r"\b(sit|sits|sitting|kneel|kneels|crawl|crawls|lie|lies|lying|squat|squats|floor)\b"),
        ("arms/gesture", r"\b(wave|waves|waving|clap|claps|raise|raises|arm|arms|hand|hands|point|points|stretch)\b")]
VARIANTS = ["clean", "typo", "dropout", "conflict"]


def category(text):
    for name, pat in CATS:
        if re.search(pat, text.lower()):
            return name
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--gen_prompts", required=True)
    ap.add_argument("--results", required=True)
    a = ap.parse_args()
    out = os.path.join(a.results, "failure"); os.makedirs(out, exist_ok=True)
    S = dict(np.load(a.scores, allow_pickle=True))
    va = [str(v) for v in S["variants"]]
    ch = json.load(open(os.path.join(a.results, "choices_rep0.json")))
    ps = {p["pid"]: p for p in json.load(open(a.gen_prompts))}
    rows = []
    for key, picks in ch.items():
        m, v, c = key.split("|")
        vi = va.index(v)
        for pid, i in picks.items():
            pid = int(pid)
            u, d = held_out_utility(S, pid, vi)
            rows.append({"method": m, "variant": v, "cond": c, "pid": pid, "pick": i, "u": u[i], "regret": u.max() - u[i],
                         "guo_dist": d[i], "pool_best_dist": d.min(), "pool_mean_dist": d.mean(),
                         "category": category(ps[pid]["texts"]["clean"])})
    df = pd.DataFrame(rows)
    df.groupby(["category", "variant", "method"]).regret.mean().unstack("method").round(3).to_csv(
        os.path.join(out, "per_category.csv"))
    df.groupby("category").pid.nunique().to_csv(os.path.join(out, "category_counts.csv"))
    rg = df[(df.method == "rg_fuse") & (df.cond == "normal")].copy()
    zs = df[(df.method == "zsum") & (df.cond == "normal")].set_index(["variant", "pid"])
    rg["u_fixed"] = [zs.loc[(v, p), "u"] for v, p in zip(rg.variant, rg.pid)]
    rg["delta_vs_fixed"] = rg.u - rg.u_fixed
    gw = pd.read_json(os.path.join(a.results, "gate_weights.jsonl"), lines=True)
    if "method" in gw:
        gw = gw[gw.method == "rg_fuse"]
    gw = gw[(gw.rep == 0) & (gw.cond == "normal")].set_index(["variant", "pid"])
    rg["w_sem_share"] = [np.array(gw.loc[(v, p), "w"])[0] / np.sum(gw.loc[(v, p), "w"]) for v, p in zip(rg.variant, rg.pid)]
    rg["observed"] = [ps[p]["texts"][v] for v, p in zip(rg.variant, rg.pid)]
    rg["clean"] = [ps[p]["texts"]["clean"] for p in rg.pid]
    rg["sem_spread"] = [float(cos(S["tmr_t_obs"][p, va.index(v)][None], S["tmr_m"][p, va.index(v)])[0].std())
                        for v, p in zip(rg.variant, rg.pid)]
    cols = ["variant", "pid", "category", "regret", "delta_vs_fixed", "w_sem_share", "sem_spread", "guo_dist",
            "pool_best_dist", "pool_mean_dist", "observed", "clean"]
    rg.sort_values("regret", ascending=False)[cols].head(25).to_csv(os.path.join(out, "worst_cases.csv"), index=False)
    rg.sort_values("delta_vs_fixed")[cols].head(25).to_csv(os.path.join(out, "loss_vs_fixed.csv"), index=False)
    # is the failure the selector's fault or the pool's? pool is 'bad' if even the best candidate is far
    thr = df[(df.method == "oracle")].guo_dist.median()
    rg["pool_bad"] = rg.pool_best_dist > thr
    rg.groupby(["variant", "pool_bad"]).agg(n=("pid", "size"), regret=("regret", "mean"),
                                            delta_vs_fixed=("delta_vs_fixed", "mean")).round(3).to_csv(
        os.path.join(out, "pool_quality.csv"))
    print(open(os.path.join(out, "per_category.csv")).read()[:2000])


if __name__ == "__main__":
    main()
