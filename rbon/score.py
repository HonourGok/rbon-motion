"""Score every generated candidate once (CPU is enough).

Produces a single `scores.npz` with arrays indexed [prompt, condition, candidate]:
  tmr_m        (P, V, N, 256) TMR motion embeddings (selector side)
  tmr_m_noisy  (P, V, N, 256) same, from joints with sensor-like noise (robustness test)
  guo_m        (P, V, N, 512) Guo motion embeddings (held-out evaluator side, clean joints)
  phys         (P, V, N, 5)   physics metrics on clean joints
  phys_noisy   (P, V, N, 5)   physics metrics on noisy joints
  tmr_t_obs    (P, V, 256)    TMR embedding of the text the user typed (variant)
  tmr_t_clean  (P, 256)       TMR embedding of the clean caption (privileged)
  guo_t_clean  (P, 512)       Guo embedding of the clean caption (evaluation only)
  wp_ratio     (P, V)         word-piece tokens per word of the observed text
  n_words      (P, V)
plus the TMR embedding bank of HumanML3D non-test captions (text typicality).
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from .motion import PHYS_KEYS, canonicalize_tmr, physics_metrics

NOISE_STD = 0.02  # metres, i.i.d. per joint/frame: degraded export / capture-like jitter


def load_candidates(gen_dir: str, variants):
    ps = json.load(open(os.path.join(gen_dir, "prompts.json")))
    J = {}
    for p in ps:
        for v in variants:
            fn = os.path.join(gen_dir, f"p{p['pid']:03d}_{v}.npz")
            if os.path.exists(fn):
                J[(p["pid"], v)] = np.load(fn)["joints"][:, :, :22]
    return ps, J


def text_bank(tmr, texts_dir: str, all_file: str, test_file: str, n: int = 3000, seed: int = 0):
    test = set(l.strip() for l in open(test_file))
    ids = [l.strip() for l in open(all_file) if l.strip() and l.strip() not in test and not l.startswith("M")]
    rng = np.random.default_rng(seed)
    caps = []
    for mid in rng.permutation(ids):
        try:
            caps.append(open(f"{texts_dir}/{mid}.txt").readline().split("#")[0].strip())
        except FileNotFoundError:
            continue
        if len(caps) >= n:
            break
    return tmr.encode_text(caps).numpy(), caps


def score_all(gen_dir, out, tmr, guo, variants, texts_dir, all_file, test_file, fps=30.0, seed=0):
    ps, J = load_candidates(gen_dir, variants)
    P, V = len(ps), len(variants)
    N = max(len(x) for x in J.values())
    rng = np.random.default_rng(seed)
    A = {k: np.full(s, np.nan, np.float32) for k, s in {
        "tmr_m": (P, V, N, 256), "tmr_m_noisy": (P, V, N, 256), "guo_m": (P, V, N, 512),
        "phys": (P, V, N, 5), "phys_noisy": (P, V, N, 5)}.items()}
    timing = {"tmr_motion": 0.0, "guo_motion": 0.0, "physics": 0.0, "n": 0}
    for (pid, v), joints in J.items():
        vi = variants.index(v)
        noisy = joints + rng.normal(0, NOISE_STD, joints.shape).astype(np.float32)
        t0 = time.time()
        A["tmr_m"][pid, vi] = tmr.encode_motion([canonicalize_tmr(j) for j in joints]).numpy()
        A["tmr_m_noisy"][pid, vi] = tmr.encode_motion([canonicalize_tmr(j) for j in noisy]).numpy()
        t1 = time.time()
        A["guo_m"][pid, vi] = guo.encode_joints(list(joints), fps=fps).numpy()
        t2 = time.time()
        A["phys"][pid, vi] = [[physics_metrics(j, fps)[k] for k in PHYS_KEYS] for j in joints]
        A["phys_noisy"][pid, vi] = [[physics_metrics(j, fps)[k] for k in PHYS_KEYS] for j in noisy]
        t3 = time.time()
        timing["tmr_motion"] += (t1 - t0) / 2; timing["guo_motion"] += t2 - t1; timing["physics"] += (t3 - t2) / 2
        timing["n"] += len(joints)
    obs = [[p["texts"].get(v, p["texts"]["clean"]) for v in variants] for p in ps]
    flat = [t for row in obs for t in row]
    t0 = time.time()
    A["tmr_t_obs"] = tmr.encode_text(flat).numpy().reshape(P, V, -1)
    timing["tmr_text_per_text"] = (time.time() - t0) / len(flat)
    A["tmr_t_clean"] = tmr.encode_text([p["texts"]["clean"] for p in ps]).numpy()
    A["guo_t_clean"] = guo.encode_text([p["tokens"] for p in ps]).numpy()
    enc = tmr.tokenizer(flat, add_special_tokens=False)["input_ids"]
    A["wp_ratio"] = np.array([len(e) / max(len(t.split()), 1) for e, t in zip(enc, flat)], np.float32).reshape(P, V)
    A["n_words"] = np.array([len(t.split()) for t in flat], np.float32).reshape(P, V)
    A["bank"], _ = text_bank(tmr, texts_dir, all_file, test_file)
    for k in ["tmr_motion", "guo_motion", "physics"]:
        timing[k + "_per_cand"] = timing[k] / max(timing["n"], 1)
    np.savez_compressed(out, **A, variants=np.array(variants), timing=json.dumps(timing))
    return A, timing


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tmr", default=None)
    ap.add_argument("--guo", default=None)
    ap.add_argument("--texts", required=True)
    ap.add_argument("--all_split", required=True)
    ap.add_argument("--test_split", required=True)
    ap.add_argument("--variants", default="clean,typo,dropout,conflict,clean_s50")
    a = ap.parse_args()
    torch.set_num_threads(os.cpu_count())
    from .guo_eval import GuoEvaluator
    from .tmr import TMRScorer
    _, timing = score_all(a.gen, a.out, TMRScorer(a.tmr), GuoEvaluator(a.guo), a.variants.split(","), a.texts,
                          a.all_split, a.test_split)
    print(json.dumps(timing, indent=1))
