"""Kaggle driver (GPU T4 x2, Internet on) for the prompt-rewrite baseline.

  1. HY-Motion-1.0 at the pinned commit + the same dependencies/weights as notebook 02;
  2. the same 160-prompt set (hash 15c4637c276f) and its four text variants;
  3. every observed text (clean, typo, dropout, conflict) is rewritten with HY-Motion's rewrite instruction
     executed by Qwen3-8B (rbon/rewrite.py);
  4. the rewritten texts are encoded and N=8 candidates per (prompt, variant) are generated with the *same seeds*,
     25 steps, 4 s, cfg 5.0 as the main experiment. Output: /kaggle/working/gen_rw/p{pid:03d}_{variant}_rw.npz.

Usage inside a Kaggle notebook cell:
  !wget -q https://raw.githubusercontent.com/HonourGok/rbon-motion/<SHA>/scripts/kaggle_rewrite_baseline.py -O run.py
  !python run.py --rbon_sha <SHA>
"""
import argparse
import glob
import json
import os
import pathlib
import subprocess
import sys
import time
import urllib.request
import zipfile

HYMO_COMMIT = "c71ea6c694d8f221c742ff435d9447fa88f91707"
W = "/kaggle/working"
REPO = f"{W}/HY-Motion-1.0"


def sh(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


def setup(rbon_sha):
    if not os.path.isdir(REPO):
        sh(f"cd {W} && git clone -q https://github.com/Tencent-Hunyuan/HY-Motion-1.0.git")
    sh(f"cd {REPO} && git checkout -q {HYMO_COMMIT}")
    sh('pip install -q "transformers==4.53.3" "accelerate>=0.30.1" "torchdiffeq==0.2.5" "einops==0.8.1" '
       '"omegaconf==2.3.0" "transforms3d==0.4.2" "PyYAML>=6.0" "safetensors>=0.5.3" 2>&1 | grep -v -i warn | tail -2')
    import requests
    lfs = ["stats/Mean.npy", "stats/Std.npy"] + [f"scripts/gradio/static/assets/dump_wooden/{f}" for f in
           ["kintree.bin", "faces.bin", "skinWeights.bin", "uvs.bin", "v_template.bin", "keypoints.bin",
            "j_template.bin", "skinIndice.bin"]]
    for f in lfs:                                   # Kaggle cannot fetch Git-LFS objects
        p = pathlib.Path(REPO) / f
        if p.read_bytes()[:40].startswith(b"version https://git-lfs"):
            r = requests.get(f"https://media.githubusercontent.com/media/Tencent-Hunyuan/HY-Motion-1.0/"
                             f"{HYMO_COMMIT}/{f}", timeout=120)
            r.raise_for_status(); p.write_bytes(r.content)
    for f, dst in [("rbon/prompts.py", "rbon_prompts.py"), ("rbon/hymotion_gen.py", "hymotion_gen.py"),
                   ("rbon/rewrite.py", "rbon_rewrite.py")]:
        urllib.request.urlretrieve(f"https://raw.githubusercontent.com/HonourGok/rbon-motion/{rbon_sha}/{f}",
                                   f"{W}/{dst}")
    from huggingface_hub import snapshot_download
    os.chdir(REPO)
    snapshot_download("tencent/HY-Motion-1.0", allow_patterns=["HY-Motion-1.0-Lite/*"], local_dir="ckpts/tencent")
    snapshot_download("openai/clip-vit-large-patch14", allow_patterns=["*.json", "*.txt", "*.safetensors"])
    snapshot_download("Qwen/Qwen3-8B", allow_patterns=["*.json", "*.txt", "*.safetensors"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rbon_sha", required=True)
    ap.add_argument("--smoke", action="store_true", help="2 prompts x 2 seeds, quick check")
    ap.add_argument("--variants", default="clean,typo,dropout,conflict")
    a = ap.parse_args()
    os.environ["HF_HOME"] = "/kaggle/tmp/hf"
    os.environ["USE_HF_MODELS"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    t_all = time.time()
    setup(a.rbon_sha)
    os.chdir(REPO)
    sys.path[:0] = [REPO, W]
    out = f"{W}/gen_rw_smoke" if a.smoke else f"{W}/gen_rw"
    os.makedirs(out, exist_ok=True)
    log = {"rbon_sha": a.rbon_sha, "hymotion_commit": HYMO_COMMIT, "setup_s": time.time() - t_all}

    h3d = "https://raw.githubusercontent.com/EricGuo5513/HumanML3D/main/HumanML3D"
    os.makedirs("/kaggle/tmp/h3d", exist_ok=True)
    for f in ["texts.zip", "test.txt"]:
        if not os.path.exists(f"/kaggle/tmp/h3d/{f}"):
            urllib.request.urlretrieve(f"{h3d}/{f}", f"/kaggle/tmp/h3d/{f}")
    zipfile.ZipFile("/kaggle/tmp/h3d/texts.zip").extractall("/kaggle/tmp/h3d")
    from rbon_prompts import build_prompt_set, prompt_set_hash
    ps = build_prompt_set("/kaggle/tmp/h3d/texts", "/kaggle/tmp/h3d/test.txt", n=160, seed=2026)
    log["prompt_hash"] = prompt_set_hash(ps)
    print("prompt set", len(ps), log["prompt_hash"], "(expected 15c4637c276f)", flush=True)
    assert log["prompt_hash"] == "15c4637c276f"
    variants = a.variants.split(",")
    if a.smoke:
        ps = ps[:2]

    # ---- stage R: rewrite every observed text
    import rbon_rewrite
    assert rbon_rewrite.check_template()
    rw_file = f"{out}/rewrites.json"
    if os.path.exists(rw_file):
        rw = json.load(open(rw_file))
    else:
        texts = list(dict.fromkeys(p["texts"][v] for p in ps for v in variants))
        mem = {0: "13GiB", 1: "14GiB"}
        dtype = "float16"                           # as HY-Motion's local rewriter; bf16 if fp16 breaks on T4
        probe, _ = rbon_rewrite.rewrite_texts(texts[:16], "Qwen/Qwen3-8B", batch=16, dtype=dtype, max_memory=mem)
        if sum(o["ok"] for o in probe) < 0.75 * len(probe):
            print("fp16 probe failed -> bfloat16", [o["raw"][:80] for o in probe[:3]], flush=True)
            dtype = "bfloat16"
        res, st = rbon_rewrite.rewrite_texts(texts, "Qwen/Qwen3-8B", batch=16, dtype=dtype, max_memory=mem)
        rw = {"stats": st, "items": res}
        json.dump(rw, open(rw_file, "w"), indent=1)
    log["rewrite"] = rw["stats"]
    print("stage R", rw["stats"], flush=True)
    m = {it["input"]: it["rewrite"] for it in rw["items"]}

    # ---- stage A + B: encode rewritten texts, generate with the main experiment's seeds
    from hymotion_gen import encode_texts
    jobs = [{"pid": p["pid"], "variant": f"{v}_rw", "text": m[p["texts"][v]], "observed": p["texts"][v],
             "steps": 25, "seeds": [1000 * p["pid"] + k for k in range(2 if a.smoke else 8)]}
            for p in ps for v in variants]
    json.dump(jobs, open(f"{out}/jobs.json", "w"))
    cache = "/kaggle/tmp/textcache_rw"
    log["stageA"] = encode_texts([j["text"] for j in jobs], cache, batch=8)
    print("stage A", log["stageA"], flush=True)
    t0, procs = time.time(), []
    for g in range(2):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTHONPATH=f"{REPO}:{W}")
        procs.append(subprocess.Popen([sys.executable, f"{W}/hymotion_gen.py", "--gpu", str(g), "--n_workers", "2",
                                       "--jobs", f"{out}/jobs.json", "--cache", cache, "--out", out], env=env,
                                      stdout=open(f"{out}/worker{g}.log", "w"), stderr=subprocess.STDOUT))
    while any(p.poll() is None for p in procs):
        time.sleep(20 if a.smoke else 300)
        print(f"{(time.time() - t0) / 60:.0f} min: {len(glob.glob(f'{out}/p*.npz'))}/{len(jobs)} jobs", flush=True)
    log["stageB_s"] = time.time() - t0
    log["exit_codes"] = [p.returncode for p in procs]
    log["total_h"] = (time.time() - t_all) / 3600
    json.dump(log, open(f"{out}/run_log.json", "w"), indent=1)
    for g in range(2):
        print(open(f"{out}/worker{g}.log").read()[-1500:])
    print("done", json.dumps(log)[:800])


if __name__ == "__main__":
    main()
