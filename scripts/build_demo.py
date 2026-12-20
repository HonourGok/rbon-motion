"""Build a self-contained interactive demo page (results/demo.html).

For a handful of showcase queries it shows all N candidates as animated skeletons, which
candidate each selector picks, the gate's channel weights, and per-candidate evidence.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rbon.motion import PHYS_KEYS  # noqa: E402
from rbon.select import cos, zscore  # noqa: E402

PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
SHOW = ["random", "sem", "phys", "zsum", "rg_fuse"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--queries", required=True, help="pid:variant:cond,... ")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=15.0)
    a = ap.parse_args()
    S = dict(np.load(a.scores, allow_pickle=True))
    variants = [str(v) for v in S["variants"]]
    ch = json.load(open(os.path.join(a.results, "choices_rep0.json")))
    gw = {}
    for line in open(os.path.join(a.results, "gate_weights.jsonl")):
        r = json.loads(line)
        if r["rep"] == 0:
            gw[(r["pid"], r["variant"], r["cond"])] = r["w"]
    ps = {p["pid"]: p for p in json.load(open(os.path.join(a.gen, "prompts.json")))}
    queries = []
    step = max(1, int(round(30.0 / a.fps)))
    for q in a.queries.split(","):
        pid, v, c = q.split(":")
        pid = int(pid)
        vi = variants.index(v)
        J = np.load(os.path.join(a.gen, f"p{pid:03d}_{v}.npz"))["joints"][:, ::step, :22]
        d = np.linalg.norm(S["guo_m"][pid, vi] - S["guo_t_clean"][pid][None], axis=-1)
        sem_obs = cos(S["tmr_t_obs"][pid, vi][None], S["tmr_m"][pid, vi])[0]
        phys = S["phys"][pid, vi]
        picks = {m: ch.get(f"{m}|{v}|{c}", {}).get(str(pid)) for m in SHOW}
        picks["random"] = 0
        queries.append({
            "pid": pid, "variant": v, "cond": c, "clean": ps[pid]["texts"]["clean"], "observed": ps[pid]["texts"][v],
            "joints": np.round(J * 100).astype(int).tolist(),  # centimetres, int -> compact
            "guo_dist": np.round(d, 3).tolist(), "sem_obs": np.round(sem_obs, 3).tolist(),
            "z_phys": np.round(zscore(np.log1p(phys)).mean(1), 2).tolist(),
            "phys": {k: np.round(phys[:, i], 3).tolist() for i, k in enumerate(PHYS_KEYS)},
            "picks": picks, "gate": gw.get((pid, v, c)),
        })
    data = {"fps": a.fps, "parents": PARENTS, "queries": queries}
    json.dump(data, open(os.path.splitext(a.out)[0] + "_data.json", "w"))
    html = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo_template.html")).read()
    html = html.replace("/*DATA*/null", json.dumps(data))
    open(a.out, "w").write(html)
    print("wrote", a.out, f"{os.path.getsize(a.out) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
