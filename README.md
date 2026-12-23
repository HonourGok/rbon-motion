# RG-Fuse — Reliability-Gated Multimodal Verification for Best-of-N Text-to-Motion

YZM5110 Multimodal Learning, practical project. Report: `report/Gokdogan_YZM5110_Practical.pdf` (Onur Gökdoğan).

A frozen text-to-motion generator (Tencent **HY-Motion-1.0-Lite**) samples *N* candidate animations for a prompt.
RG-Fuse picks one by fusing two verifier modalities:

* **semantic (text × motion)**: cosine in a TMR-architecture text–motion space;
* **physical (motion only)**: foot skating, ground penetration, floating, jerk, bone-length variation;

with **per-query channel weights** predicted by a small gate (582 parameters) from deployment-time
reliability cues (text typicality, word-piece fragmentation, score dispersion, candidate diversity,
noise level, missing-channel flags). The gate is trained with **privileged supervision** from the clean
intent caption, which is available only at training time. Selection is evaluated with the **official
HumanML3D evaluator**, which the selector never sees.

```
observed text ──► HY-Motion-1.0-Lite (frozen) ──► N candidates ──► TMR scorer ─► z_sem ─┐
      │                                                    └────► physics ─────► z_phys ┤─► σ = w0·z_sem − Σ wk·z_phys,k ─► argmax
      └─► reliability cues r ──► gate g_θ (learned) ──► w = softplus(g_θ(r)) ─────────────┘
                                       ▲ training only: clean intent caption (privileged ListNet target)
```

## Results

160 HumanML3D test prompts, N = 8 candidates, 5-fold cross-validation × 3 repeats, all evidence channels available
(`results/tables/clean_normal.csv`, `conflict_normal.csv`). MM-Dist comes from the held-out official evaluator and is
measured against the clean caption; regret is the gap to the
best candidate in the pool under a held-out utility that combines MM-Dist and the physics metrics. Lower is better for both.

| Selector | MM-Dist, clean prompts | Regret, clean prompts | MM-Dist, conflicting prompts | Regret, conflicting prompts |
|---|---|---|---|---|
| Single sample (N=1) | 3.03 | 1.67 | 5.45 | 1.69 |
| Semantic only | 2.90 | 1.49 | 5.44 | 1.63 |
| Physics only | 3.02 | 1.12 | 5.28 | 0.93 |
| Fixed late fusion | 2.90 | 1.30 | 5.34 | 1.40 |
| **RG-Fuse** | 2.92 | 1.38 | 5.29 | 1.17 |
| **RG-Fuse-R** (residual gate) | 2.91 | 1.35 | 5.30 | 1.26 |
| Oracle (upper bound) | 2.34 | 0.00 | 4.33 | 0.00 |

* **Best-of-8 selection helps:** MM-Dist on clean prompts drops from 3.03 (one sample) to 2.90 (semantic only or fixed fusion).
* **RG-Fuse helps on self-contradictory prompts:** regret falls from 1.40 to 1.17 against fixed fusion (paired bootstrap
  gain +0.21, 95% CI [0.10, 0.34]). Without the privileged target this gain disappears.
* **It costs a little on clean prompts:** RG-Fuse is slightly worse than fixed fusion there (−0.08, CI [−0.16, −0.02]).
  RG-Fuse-R removes the significant loss (−0.04, CI [−0.09, 0.00]) and keeps part of the gain on conflicting prompts (1.40 → 1.26).
* **Limits:** physics-only selection has the lowest non-oracle regret in both columns, RG-Fuse does not handle noisy joints
  better than a fixed rule, and a large gap to the oracle remains.

Full tables are in `results/tables/`, figures in `results/figures/`, and the discussion is in the report.

## Repository layout

| Path | Content |
|---|---|
| `rbon/prompts.py` | deterministic prompt set (160 HumanML3D test captions, seed 2026) + typo / dropout / conflict variants |
| `rbon/hymotion_gen.py` | generation: Qwen3-8B text encoding split over 2 GPUs + cached, one DiT worker per GPU |
| `rbon/tmr.py` | TMR-architecture scorer loader (selector side), no closed-source deps |
| `rbon/guo_eval.py` | official HumanML3D evaluator loader (held-out evaluation) |
| `rbon/guofeats/` | joints → HumanML3D-263 features (vendored from Mathux/TMR, MIT) |
| `rbon/motion.py` | canonicalisation, resampling, physics metrics |
| `rbon/score.py` | scores every candidate once → `scores.npz` |
| `rbon/select.py` | selectors: unimodal, fixed fusion, learned global, **RG-Fuse** |
| `rbon/evaluate.py` | 5-fold CV × repeats, R-precision, regret, bootstrap |
| `scripts/` | `run_experiments.py`, `make_figures.py`, `failure_analysis.py`, `build_demo.py`, `render_video.py` |
| `notebooks/` | exact copies of the Kaggle notebooks (smoke test, candidate generation) |
| `results/` | saved scores, metrics, tables, figures, demo page and recording |
| `report/` | LaTeX source of the report |
| `tests/` | synthetic-data pipeline test |

## 1. Setup (analysis stage, CPU)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # Python 3.13; versions pinned in requirements.txt
```
Model weights are downloaded from the Hugging Face Hub on first use:
`ZeyuLing/motius-evaluator-universal-smplh-joints66` (selector scorer) and
`ZeyuLing/motius-evaluator-humanml3d-official` (held-out evaluator).

## 2. Data access

* **Prompts**: HumanML3D captions are public: `https://github.com/EricGuo5513/HumanML3D` (`HumanML3D/texts.zip`,
  `test.txt`, `all.txt`). No motion-capture data (AMASS) is required.
* **Generator**: `tencent/HY-Motion-1.0` (Lite variant), `Qwen/Qwen3-8B`, `openai/clip-vit-large-patch14` from the HF Hub;
  code `Tencent-Hunyuan/HY-Motion-1.0` pinned at commit `c71ea6c694d8f221c742ff435d9447fa88f91707`.

```bash
mkdir -p data/h3d && cd data/h3d
for f in texts.zip test.txt all.txt; do curl -LO https://raw.githubusercontent.com/EricGuo5513/HumanML3D/main/HumanML3D/$f; done
unzip -q texts.zip && cd ../..
```

## 3. Candidate generation (GPU; Kaggle 2×T4 used)

Open `notebooks/02_generate_candidates_kaggle.ipynb` on Kaggle (Accelerator **GPU T4 x2**, Internet **on**) and run
*Save & Run All*. It writes `gen/p{pid:03d}_{variant}.npz` (8 candidates × 120 frames × 22 joints, world coordinates),
`prompts.json`, `jobs.json`, timing logs. Measured cost: ~8.9 s per candidate per T4 at 25 steps (2 GPUs in parallel),
~16.4 s at 50 steps; the full set (5 312 candidates) took 6.4 h on 2×T4. Download the output to `data/gen/`.

**The exact candidates used in the report are committed in `data/gen/` (189 MB, 664 `.npz` files + logs), so steps 4–5 run without a GPU.**

Notes: HY-Motion-Lite needs ~24 GB on one GPU because of its Qwen3-8B text encoder; we split the encoder over both T4s,
cache embeddings and free it before running the 0.46 B DiT (~3.7 GB). fp16 autocast produces NaNs; fp32 is used.
Kaggle cannot fetch Git-LFS objects, so the notebook downloads them from the pinned commit.

## 4. Scoring, experiments, figures (CPU, minutes)

```bash
python -m rbon.score --gen data/gen --out results/scores.npz \
  --texts data/h3d/texts --all_split data/h3d/all.txt --test_split data/h3d/test.txt
python scripts/run_experiments.py --scores results/scores.npz --out results --repeats 3
python scripts/make_figures.py --results results --out results/figures
python scripts/failure_analysis.py --scores results/scores.npz --gen_prompts data/gen/prompts.json --results results
python scripts/make_report_tables.py --results results --out report/generated   # LaTeX tables
(cd report && latexmk -pdf main.tex)                                                 # report PDF
python scripts/build_demo.py --gen data/gen --scores results/scores.npz --results results \
  --queries "<pid:variant:cond,...>" --out results/demo.html
python scripts/render_video.py --demo_json results/demo_data.json --out results/demo.mp4
```
Seeds: prompt set 2026; generation seeds `1000*pid + k`; noise 0; CV folds `100 + repeat`; gate init `10*repeat + fold`.

### 4b. Residual gate (RG-Fuse-R) and λ sweep (CPU)

`run_experiments.py` already includes `rg_res` (residual gate, λ chosen per training fold on an inner 80/20 split from
{3, 1, 0.3, 0.1, 0.03, 0}) and `rg_res_obs` (same without the privileged target); the chosen λ per fold is logged in
`results/lambda_selection.json`. The fixed-λ sensitivity curve (Fig. `fig_lambda`):

```bash
python scripts/lambda_sweep.py --scores results/scores.npz --out results      # ~2 min, writes results/lambda_sweep.csv
```

### 4c. Prompt-repair baseline (LLM rewrite before generation)

HY-Motion's rewrite instruction (byte-identical copy in `rbon/rewrite.py`, asserted against the pinned commit) run by
Qwen3-8B, then generation with the same seeds/steps/duration as `data/gen`. GPU part on Kaggle (2×T4, Internet on,
~6.9 h), one notebook cell:

```bash
!wget -q https://raw.githubusercontent.com/HonourGok/rbon-motion/bc4545cf89b8eaa2b501253b0aaedd3ab7393e2b/scripts/kaggle_rewrite_baseline.py -O run.py
!python -u run.py --rbon_sha bc4545cf89b8eaa2b501253b0aaedd3ab7393e2b
```

The outputs used in the report are committed in `data/gen_rw/` (rewrites, 640 `.npz`, logs). CPU part:

```bash
python scripts/score_rewrites.py --gen_rw data/gen_rw --gen data/gen --out results/scores_rw.npz   --texts data/h3d/texts --all_split data/h3d/all.txt --test_split data/h3d/test.txt     # ~5 min
python scripts/rewrite_analysis.py --scores results/scores.npz --scores_rw results/scores_rw.npz   --prompts_rw results/prompts_rw.json --gen_rw data/gen_rw --out results/rewrite         # ~2 min
```

`results/scores.npz` is not touched by this step (the rewrite candidates are scored into a separate file).

**Small runnable example (no GPU, ~3 min):** `python tests/make_fake_gen.py /tmp/fakegen 40` builds synthetic candidate
sets from TMR's VAE decoder with injected artefacts, then run the commands above with `--gen /tmp/fakegen`.

## 5. Reproducibility limits

* The generator, scorers and evaluator are pulled from the HF Hub by name; if a repository changes, results can change.
  The pinned HY-Motion commit and the SHA-256 hashes in each scorer's `artifact_manifest.json` identify the versions used.
* Kaggle's container image (torch 2.11/cu130 at the time of the run) may change; generation on other GPUs gives
  numerically different but statistically equivalent candidates.
* The joints66 TMR scorer is a third-party re-training of the TMR architecture (motius); its training code is not public.

## Licences

Our code: MIT. Vendored `rbon/guofeats` from Mathux/TMR: MIT (see `rbon/guofeats/LICENSE_TMR`). HY-Motion weights:
Tencent HY-Motion community licence (not redistributed). HumanML3D annotations: original terms.
