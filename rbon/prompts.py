"""Deterministic prompt set + text-degradation variants (no external deps beyond numpy).

Clean prompts come from the HumanML3D *test* split captions (Guo et al. 2022).
Each prompt gets three degraded variants that model what a real user may type:
  typo      - character-level noise (swap / drop / duplicate / neighbour key)
  dropout   - under-specified prompt: ~50% of the content words removed
  conflict  - a second, contradictory instruction appended (copy-paste error)
The *clean* caption is the user's true intent; it is privileged information that
is available for training/evaluation but never shown to the selector at
deployment for degraded variants.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Dict, List

import numpy as np

VARIANTS = ["clean", "typo", "dropout", "conflict"]
_KEYB = "qwertyuiop asdfghjkl zxcvbnm".split()
_SUBJ = re.compile(r"^(a|the)\s+(person|man|woman|figure|human|guy|individual)\s+|^(person|someone|somebody)\s+",
                   re.I)


def _neighbour(c: str, rng) -> str:
    for row in _KEYB:
        i = row.find(c.lower())
        if i >= 0:
            cand = [row[j] for j in (i - 1, i + 1) if 0 <= j < len(row)]
            return cand[rng.integers(len(cand))]
    return c


def typo(text: str, rng, p: float = 0.35) -> str:
    out = []
    for w in text.split():
        if len(w) > 3 and rng.random() < p:
            i = int(rng.integers(1, len(w) - 1))
            op = int(rng.integers(4))
            if op == 0:
                w = w[:i] + w[i + 1] + w[i] + w[i + 2:]
            elif op == 1:
                w = w[:i] + w[i + 1:]
            elif op == 2:
                w = w[:i] + w[i] + w[i:]
            else:
                w = w[:i] + _neighbour(w[i], rng) + w[i + 1:]
        out.append(w)
    return " ".join(out)


def dropout(text: str, rng, keep: float = 0.5) -> str:
    words = text.split()
    head, rest = words[:2], words[2:]
    kept = [w for w in rest if rng.random() < keep]
    if not kept and rest:
        kept = [rest[int(rng.integers(len(rest)))]]
    return " ".join(head + kept)


def conflict(text: str, partner: str) -> str:
    clause = _SUBJ.sub("", partner.strip().rstrip(".")).strip()
    return f"{text.strip().rstrip('.')}, and at the same time the person {clause}."


def _first_verb(tagged: str) -> str:
    for tok in tagged.split(" "):
        if tok.endswith("/VERB"):
            return tok.split("/")[0]
    return ""


def load_captions(texts_dir: str, split_file: str) -> List[Dict]:
    ids = [l.strip() for l in open(split_file) if l.strip()]
    rows = []
    for mid in ids:
        try:
            lines = open(f"{texts_dir}/{mid}.txt", encoding="utf-8").read().strip().split("\n")
        except FileNotFoundError:
            continue
        for ln in lines:
            parts = ln.strip().split("#")
            if len(parts) < 4:
                continue
            cap, tags, s, e = parts[0].strip(), parts[1].strip(), float(parts[2]), float(parts[3])
            if s == 0.0 and e == 0.0 and 6 <= len(cap.split()) <= 20 and cap.isascii():
                rows.append({"motion_id": mid, "caption": cap, "tokens": tags})
                break  # first full-sequence caption only
    return rows


def build_prompt_set(texts_dir: str, split_file: str, n: int = 160, seed: int = 2026) -> List[Dict]:
    rows = load_captions(texts_dir, split_file)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(rows))[:n]
    chosen = [rows[i] for i in sorted(order)]
    verbs = [_first_verb(r["tokens"]) for r in chosen]
    out = []
    for i, r in enumerate(chosen):
        prng = np.random.default_rng(seed * 1000 + i)
        # partner = next prompt (cyclic) whose first verb differs -> contradictory instruction
        j = (i + 1) % len(chosen)
        while verbs[j] == verbs[i] and j != i:
            j = (j + 1) % len(chosen)
        cap = r["caption"]
        out.append({
            "pid": i, "motion_id": r["motion_id"], "tokens": r["tokens"],
            "texts": {"clean": cap, "typo": typo(cap, prng), "dropout": dropout(cap, prng),
                      "conflict": conflict(cap, chosen[j]["caption"])},
            "conflict_partner": j,
        })
    return out


def prompt_set_hash(ps: List[Dict]) -> str:
    return hashlib.sha256(json.dumps(ps, sort_keys=True).encode()).hexdigest()[:12]


if __name__ == "__main__":
    import sys
    ps = build_prompt_set(sys.argv[1], sys.argv[2])
    print(len(ps), prompt_set_hash(ps))
    for p in ps[:4]:
        print(json.dumps(p["texts"], indent=1))
