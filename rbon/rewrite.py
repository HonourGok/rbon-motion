"""Prompt-rewrite baseline: repair the user's text with an LLM *before* generation.

This mirrors HY-Motion's own "Duration Prediction & Prompt Rewrite Module"
(hymotion/prompt_engineering/prompt_rewrite.py, local branch, pinned commit c71ea6c): the same
instruction template, chat template, greedy decoding, JSON extraction with a regex, and fallback to
the original text when no valid JSON is produced.

Difference (documented in the report): HY-Motion's fine-tuned prompter (Text2MotionPrompter,
Qwen3-30B-A3B MoE, ~60 GB in 16-bit) does not fit 2x T4 (32 GB), so the instruction is executed by
Qwen/Qwen3-8B (thinking disabled), the same LLM that HY-Motion already uses as its text encoder.
The predicted duration is recorded but not used: every candidate keeps the fixed 4 s duration of the
main experiment, so only the text the generator sees changes.
"""
from __future__ import annotations

import json
import re
import time
from typing import Dict, List

# Verbatim copy of hymotion/prompt_engineering/model_constants.py @ c71ea6c (asserted equal at runtime when
# the HY-Motion repository is importable, see `check_template`).
REWRITE_AND_INFER_TIME_PROMPT_FORMAT = ' \n    # Role\n    You are an expert in 3D motion analysis, animation timing, and choreography. Your task is to analyze textual action descriptions to estimate execution time and standardize the language for motion generation systems.\n\n    # Task\n    Analyze the user-provided [Input Action] and generate a structured JSON response containing a duration estimate and a refined caption.\n\n    # Instructions\n\n    ### 1. Duration Estimation (frame_count)\n    - Analyze the complexity, speed, and physical constraints of the described action.\n    - Estimate the time required to perform the action in a **smooth, natural, and realistic manner**.\n    - Calculate the total duration in frames based on a **30 fps** (frames per second) standard.\n    - Output strictly as an Integer.\n\n    ### 2. Caption Refinement (short_caption)\n    - Generate a refined, grammatically correct version of the input description in **English**.\n    - **Strict Constraints**:\n        - You must **PRESERVE** the original sequence of events (chronological order).\n        - You must **RETAIN** all original spatial modifiers (e.g., "left," "upward," "quickly").\n        - **DO NOT** add new sub-actions or hallucinate details not present in the input.\n        - **DO NOT** delete any specific movements.\n    - The goal is to improve clarity and flow while maintaining 100% semantic fidelity to the original request.\n\n    ### 3. Output Format\n    - Return **ONLY** a raw JSON object.\n    - Do not use Markdown formatting (i.e., do not use ```json ... ```).\n    - Ensure the JSON is valid and parsable.\n\n    # JSON Structure\n    {{\n        "duration": <Integer, frames at 30fps>,\n        "short_caption": "<String, the refined English description>"\n    }}\n\n    # Input\n    {}\n'


def check_template():
    """Assert our copy equals HY-Motion's template (call from inside the HY-Motion repo root)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("mc", "hymotion/prompt_engineering/model_constants.py")
    mc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mc)
    assert mc.REWRITE_AND_INFER_TIME_PROMPT_FORMAT == REWRITE_AND_INFER_TIME_PROMPT_FORMAT
    return True


def parse(response: str, original: str) -> Dict:
    """Same rule as HY-Motion: first {...} block, needs 'short_caption'; otherwise keep the input."""
    try:
        res = json.loads(re.search(r"\{.*\}", response, re.DOTALL).group())
        cap = str(res["short_caption"]).strip()
        if not cap:
            raise ValueError
        return {"rewrite": cap, "duration_frames": res.get("duration"), "ok": True}
    except Exception:
        return {"rewrite": original, "duration_frames": None, "ok": False}


def rewrite_texts(texts: List[str], model_id: str = "Qwen/Qwen3-8B", batch: int = 16, max_new_tokens: int = 256,
                  dtype: str = "float16", max_memory=None, log_every: int = 4) -> List[Dict]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    import transformers
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    dkw = "dtype" if (major, minor) >= (4, 56) else "torch_dtype"     # Kaggle pins 4.53.3 for HY-Motion
    model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto", max_memory=max_memory,
                                                 **{dkw: getattr(torch, dtype)}).eval()
    t_load = time.time() - t0
    out, t1 = [], time.time()
    for i in range(0, len(texts), batch):
        chunk = texts[i:i + batch]
        prompts = [tok.apply_chat_template([{"role": "user", "content": REWRITE_AND_INFER_TIME_PROMPT_FORMAT.format(t)}],
                                           tokenize=False, add_generation_prompt=True, enable_thinking=False)
                   for t in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
        with torch.inference_mode():
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None,
                                 top_k=None, pad_token_id=tok.pad_token_id)
        for t, g in zip(chunk, gen[:, enc["input_ids"].shape[1]:]):
            resp = tok.decode(g.tolist(), skip_special_tokens=True)
            out.append({"input": t, "raw": resp, **parse(resp, t)})
        if (i // batch) % log_every == 0:
            print(f"[rewrite] {i + len(chunk)}/{len(texts)} {time.time() - t1:.0f}s", flush=True)
    stats = {"load_s": t_load, "gen_s": time.time() - t1, "n": len(texts), "model": model_id, "dtype": dtype,
             "parse_ok": sum(o["ok"] for o in out)}
    if torch.cuda.is_available():
        stats["peak_GiB"] = [torch.cuda.max_memory_allocated(i) / 2**30 for i in range(torch.cuda.device_count())]
    del model
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out, stats
