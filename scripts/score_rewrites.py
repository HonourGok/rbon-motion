"""Score the prompt-rewrite candidates into a separate file (results/scores_rw.npz).

The main `scores.npz` is left untouched. For a variant `v_rw` the selector's "observed" text is the
*rewritten* text (what the generator saw); the clean caption stays the held-out evaluation target.

python scripts/score_rewrites.py --gen_rw data/gen_rw --gen data/gen --out results/scores_rw.npz \
    --texts data/h3d/texts --all_split data/h3d/all.txt --test_split data/h3d/test.txt
"""
import argparse
import json
import os
import shutil
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rbon.score import score_all  # noqa: E402

VARIANTS = ["clean", "typo", "dropout", "conflict"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen_rw", required=True)
    ap.add_argument("--gen", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--texts", required=True)
    ap.add_argument("--all_split", required=True)
    ap.add_argument("--test_split", required=True)
    a = ap.parse_args()
    torch.set_num_threads(os.cpu_count())
    ps = json.load(open(os.path.join(a.gen, "prompts.json")))
    rw = json.load(open(os.path.join(a.gen_rw, "rewrites.json")))
    m = {it["input"]: it for it in rw["items"]}
    tmp = tempfile.mkdtemp()
    for p in ps:
        for v in VARIANTS:
            it = m[p["texts"][v]]
            p["texts"][f"{v}_rw"] = it["rewrite"]
            p.setdefault("rewrite_ok", {})[v] = it["ok"]
            src = os.path.join(os.path.abspath(a.gen_rw), f"p{p['pid']:03d}_{v}_rw.npz")
            if os.path.exists(src):
                os.symlink(src, os.path.join(tmp, os.path.basename(src)))
    json.dump(ps, open(os.path.join(tmp, "prompts.json"), "w"))
    json.dump(ps, open(os.path.join(os.path.dirname(a.out), "prompts_rw.json"), "w"), indent=1)
    from rbon.guo_eval import GuoEvaluator
    from rbon.tmr import TMRScorer
    _, timing = score_all(tmp, a.out, TMRScorer(None), GuoEvaluator(None), [f"{v}_rw" for v in VARIANTS], a.texts,
                          a.all_split, a.test_split)
    shutil.rmtree(tmp)
    print(json.dumps(timing, indent=1))


if __name__ == "__main__":
    main()
