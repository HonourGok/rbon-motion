"""Candidate generation with frozen HY-Motion-1.0-Lite (one worker per GPU).

Stage A (encode_texts): Qwen3-8B + CLIP-L encode every unique text once, split
across GPUs with accelerate, cached to disk, then freed.
Stage B (worker): DiT only, on one GPU, reads cached embeddings and writes
N candidates per (prompt, variant). Seeds are shared across variants of the
same prompt so variants differ only by the text the generator saw.

Run from inside the HY-Motion-1.0 repository root.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

MP = "ckpts/tencent/HY-Motion-1.0-Lite"


def text_key(t: str) -> str:
    return hashlib.sha1(t.encode()).hexdigest()[:16]


def encode_texts(texts, cache_dir, batch=8):
    from accelerate import dispatch_model, infer_auto_device_map
    from hymotion.network.text_encoders.text_encoder import HYTextModel
    os.makedirs(cache_dir, exist_ok=True)
    todo = [t for t in dict.fromkeys(texts) if not os.path.exists(f"{cache_dir}/{text_key(t)}.pt")]
    print(f"[encode] {len(todo)} new texts")
    if not todo:
        return {}
    t0 = time.time()
    tm = HYTextModel(llm_type="qwen3", max_length_llm=512, sentence_emb_type="clipl")
    tm.sentence_emb_text_encoder.to("cuda:0")
    dm = infer_auto_device_map(tm.llm_text_encoder, max_memory={0: "11GiB", 1: "14GiB"},
                               no_split_module_classes=["Qwen3DecoderLayer"])
    tm.llm_text_encoder = dispatch_model(tm.llm_text_encoder, device_map=dm)
    t_load = time.time() - t0
    t1 = time.time()
    with torch.inference_mode():
        for i in range(0, len(todo), batch):
            chunk = todo[i:i + batch]
            v, c, l = tm.encode(chunk)
            for k, t in enumerate(chunk):
                torch.save({"text_vec_raw": v[k:k + 1].float().cpu(), "text_ctxt_raw": c[k:k + 1].float().cpu(),
                            "text_ctxt_raw_length": l[k:k + 1].cpu()}, f"{cache_dir}/{text_key(t)}.pt")
            if i % (batch * 10) == 0:
                print(f"[encode] {i + len(chunk)}/{len(todo)} {time.time() - t1:.0f}s", flush=True)
    stats = {"load_s": t_load, "encode_s": time.time() - t1, "n": len(todo),
             "peak_GiB": [torch.cuda.max_memory_allocated(i) / 2**30 for i in range(torch.cuda.device_count())]}
    del tm
    gc.collect()
    torch.cuda.empty_cache()
    return stats


def load_pipe(device="cuda:0"):
    import yaml
    from hymotion.utils.loaders import load_object
    cfg = yaml.load(open(f"{MP}/config.yml"), Loader=yaml.FullLoader)
    pipe = load_object(cfg["train_pipeline"], cfg["train_pipeline_args"], network_module=cfg["network_module"],
                       network_module_args=cfg["network_module_args"])
    pipe.load_in_demo(f"{MP}/latest.ckpt", build_text_encoder=False)
    return pipe.to(device).eval()


def expand(h, n, dev):
    v, c, l = h["text_vec_raw"], h["text_ctxt_raw"], h["text_ctxt_raw_length"]
    if v.dim() == 2:
        v = v[:, None]
    return {"text_vec_raw": v.repeat(n, 1, 1).to(dev), "text_ctxt_raw": c.repeat(n, 1, 1).to(dev),
            "text_ctxt_raw_length": l.repeat(n).to(dev)}


def world_joints(out):
    """keypoints3d lacks root translation in HY-Motion; add it back and re-ground."""
    k = out["keypoints3d"].float() + out["transl"].float()[:, :, None, :]
    k[..., 1] -= k[..., 1].amin(dim=(1, 2), keepdim=True)
    return k.numpy()


def make_jobs(prompts, variants, n_seeds, steps, s50_subset):
    jobs = []
    for p in prompts:  # prompt-major order: an interrupted run still has complete prompts
        for v in variants:
            jobs.append({"pid": p["pid"], "variant": v, "text": p["texts"][v], "steps": steps,
                         "seeds": [1000 * p["pid"] + k for k in range(n_seeds)]})
    for p in prompts[:s50_subset]:
        jobs.append({"pid": p["pid"], "variant": "clean_s50", "text": p["texts"]["clean"], "steps": 50,
                     "seeds": [1000 * p["pid"] + k for k in range(n_seeds)]})
    return jobs


def worker(gpu, n_workers, jobs, cache_dir, out_dir, duration, cfg_scale):
    dev = "cuda:0"  # CUDA_VISIBLE_DEVICES selects the physical GPU
    pipe = load_pipe(dev)
    os.makedirs(out_dir, exist_ok=True)
    log = open(f"{out_dir}/timing_gpu{gpu}.jsonl", "a")
    mine = [j for i, j in enumerate(jobs) if i % n_workers == gpu]
    for j in mine:
        fn = f"{out_dir}/p{j['pid']:03d}_{j['variant']}.npz"
        if os.path.exists(fn):
            continue
        h = torch.load(f"{cache_dir}/{text_key(j['text'])}.pt")
        pipe.validation_steps = j["steps"]
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(0); t0 = time.time()
        with torch.inference_mode():
            out = pipe.generate(j["text"], j["seeds"], duration, cfg_scale=cfg_scale,
                                hidden_state_dict=expand(h, len(j["seeds"]), dev))
        torch.cuda.synchronize(); dt = time.time() - t0
        W = world_joints(out)
        extra = {"rot6d": out["rot6d"].float().numpy().astype(np.float16)} if j["variant"] == "clean" else {}
        np.savez_compressed(fn, joints=W[:, :, :22].astype(np.float32), transl=out["transl"].float().numpy(),
                            seeds=np.array(j["seeds"]), text=j["text"], steps=j["steps"], **extra)
        log.write(json.dumps({"pid": j["pid"], "variant": j["variant"], "s": dt, "n": len(j["seeds"]),
                              "steps": j["steps"], "peak_GiB": torch.cuda.max_memory_allocated(0) / 2**30,
                              "nan": bool(np.isnan(W).any())}) + "\n")
        log.flush()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--n_workers", type=int, default=2)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--duration", type=float, default=4.0)
    ap.add_argument("--cfg", type=float, default=5.0)
    a = ap.parse_args()
    sys.path.insert(0, os.getcwd())
    worker(a.gpu, a.n_workers, json.load(open(a.jobs)), a.cache, a.out, a.duration, a.cfg)
