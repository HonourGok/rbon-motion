"""Best-of-N selectors, including the proposed reliability-gated multimodal fusion.

Evidence per candidate c of a query set:
  semantic  (text x motion): cos(TMR(text_observed), TMR(motion_c))
  physical  (motion only)  : 5 kinematic plausibility metrics (lower = better)
Both are standardised *within the candidate set* so the selector compares
candidates of the same query, never absolute scores across queries.

Proposed selector (RG-Fuse): a small gate g(r) maps query-level reliability cues r
(computable at deployment, see `reliability_features`) to non-negative weights
for each evidence channel; score_c = w_sem * z_sem_c - sum_k w_k * z_phys_ck.
It is trained with *privileged* supervision: the target ranking uses the clean
intent caption, which is not available at deployment for degraded prompts.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

EPS = 1e-6
R_NAMES = ["sem_mean", "sem_std", "sem_margin", "text_typicality", "wp_ratio", "log_n_words", "cand_diversity",
           "phys_disp", "log_med_jerk", "text_missing", "phys_missing"]
R_TEXT = [3, 4, 5, 9]                      # text-side cues only
R_DISP = [0, 1, 2, 6, 7, 8, 10]           # evidence-dispersion cues only


def zscore(x: np.ndarray, axis=0) -> np.ndarray:
    return (x - x.mean(axis, keepdims=True)) / (x.std(axis, keepdims=True) + EPS)


def cos(a, b):
    a = a / (np.linalg.norm(a, axis=-1, keepdims=True) + EPS)
    b = b / (np.linalg.norm(b, axis=-1, keepdims=True) + EPS)
    return a @ b.T


@dataclass
class QuerySet:
    """One query (prompt x text variant x evidence condition) with N candidates."""
    pid: int
    variant: str
    cond: str
    z_sem: np.ndarray          # (N,)  0 if text evidence missing
    z_phys: np.ndarray         # (N,5) 0 if physics evidence missing
    r: np.ndarray              # (R,)
    u_target: np.ndarray       # (N,)  privileged training utility (clean intent + physics)
    u_target_obs: np.ndarray   # (N,)  non-privileged variant (observed text + physics) for ablation A2


def build_sets(S: Dict[str, np.ndarray], variants: List[str], conds=("normal", "text_missing", "phys_missing",
                                                                        "noisy")) -> List[QuerySet]:
    bank = S["bank"]
    out = []
    P = S["tmr_t_clean"].shape[0]
    for p in range(P):
        for vi, v in enumerate(variants):
            if np.isnan(S["tmr_m"][p, vi]).all():
                continue
            m_clean, phys_clean = S["tmr_m"][p, vi], S["phys"][p, vi]
            zp_clean = zscore(np.log1p(phys_clean))
            sem_clean_int = cos(S["tmr_t_clean"][p][None], m_clean)[0]
            sem_obs_clean = cos(S["tmr_t_obs"][p, vi][None], m_clean)[0]
            u_t = zscore(sem_clean_int) - zp_clean.mean(1)
            u_o = zscore(sem_obs_clean) - zp_clean.mean(1)
            for c in conds:
                m = S["tmr_m_noisy"][p, vi] if c == "noisy" else m_clean
                ph = S["phys_noisy"][p, vi] if c == "noisy" else phys_clean
                sem = cos(S["tmr_t_obs"][p, vi][None], m)[0]
                z_sem, z_phys = zscore(sem), zscore(np.log1p(ph))
                srt = np.sort(sem)[::-1]
                pair = cos(m, m)[np.triu_indices(len(m), 1)]
                r = np.array([sem.mean(), sem.std(), srt[0] - srt[1],
                              cos(S["tmr_t_obs"][p, vi][None], bank).max(), S["wp_ratio"][p, vi],
                              np.log(S["n_words"][p, vi]), 1 - pair.mean(),
                              np.log1p(ph).std(0).mean(), np.log(np.median(ph[:, 3]) + EPS), 0.0, 0.0], np.float32)
                if c == "text_missing":
                    z_sem = np.zeros_like(z_sem); r[[0, 1, 2, 3, 4, 5]] = 0; r[9] = 1
                if c == "phys_missing":
                    z_phys = np.zeros_like(z_phys); r[[7, 8]] = 0; r[10] = 1
                out.append(QuerySet(p, v, c, z_sem.astype(np.float32), z_phys.astype(np.float32), r,
                                    u_t.astype(np.float32), u_o.astype(np.float32)))
    return out


# ----------------------------------------------------------------------------- fixed selectors
def pick_fixed(q: QuerySet, method: str, w: Optional[np.ndarray] = None) -> int:
    if method == "sem":
        s = q.z_sem
    elif method == "phys":
        s = -q.z_phys.mean(1)
    elif method == "zsum":                          # hand-set equal-weight late fusion
        s = q.z_sem - q.z_phys.mean(1)
    elif method == "weights":                       # learned global weights (A1)
        s = w[0] * q.z_sem - q.z_phys @ w[1:]
    else:
        raise ValueError(method)
    if np.allclose(s, s[0]):                        # no usable evidence: fall back to the first sample
        return 0
    return int(np.argmax(s))


# ----------------------------------------------------------------------------- learned gate
class Gate(nn.Module):
    def __init__(self, n_in: int, hidden: int = 32, n_out: int = 6, conditional: bool = True):
        super().__init__()
        self.conditional = conditional
        if conditional:
            self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.GELU(), nn.Linear(hidden, n_out))
        else:
            self.w = nn.Parameter(torch.zeros(n_out))

    def forward(self, r):
        raw = self.net(r) if self.conditional else self.w.expand(len(r), -1)
        return nn.functional.softplus(raw)


class ResidualGate(nn.Module):
    """w = w_base * exp(delta(r)). The last layer starts at zero, so an untrained gate *is* the fixed
    late fusion (w_base); training only learns where to deviate from it."""

    def __init__(self, n_in: int, w_base, hidden: int = 32):
        super().__init__()
        self.register_buffer("w_base", torch.as_tensor(w_base, dtype=torch.float32))
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.GELU(), nn.Linear(hidden, len(w_base)))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def delta(self, r):
        return self.net(r)

    def forward(self, r):
        return self.w_base * torch.exp(self.delta(r))


W_ZSUM = np.array([1.0] + [0.2] * 5, np.float32)   # = z_sem - mean_k z_phys,k (fixed late fusion)


class GatedFusion:
    """RG-Fuse. `feat_idx` selects which reliability cues the gate may see (ablations);
    conditional=False learns one global weight vector (ablation A1);
    target='obs' trains on the observed-text utility instead of the privileged one (A2)."""

    def __init__(self, feat_idx=None, conditional=True, target="clean", hidden=32, epochs=400, lr=1e-2,
                 wd=1e-3, tau=0.5, seed=0, residual=False, lam=0.0, lam_grid=None):
        """residual=True: RG-Fuse-R, the gate predicts a log-deviation from the fixed-fusion weights with
        penalty lam * mean(delta^2). If lam_grid is given, lam is chosen on an inner 80/20 split of the
        *training* prompts by the privileged training utility of the selected candidate (no evaluator)."""
        self.feat_idx = list(range(len(R_NAMES))) if feat_idx is None else list(feat_idx)
        self.conditional, self.target, self.hidden = conditional, target, hidden
        self.epochs, self.lr, self.wd, self.tau, self.seed = epochs, lr, wd, tau, seed
        self.residual, self.lam, self.lam_grid = residual, lam, lam_grid

    def _tensors(self, sets):
        R = np.stack([q.r[self.feat_idx] for q in sets])
        Zs = np.stack([q.z_sem for q in sets]); Zp = np.stack([q.z_phys for q in sets])
        U = np.stack([q.u_target if self.target == "clean" else q.u_target_obs for q in sets])
        return R, Zs, Zp, U

    def fit(self, sets: List[QuerySet]):
        if self.lam_grid is not None:
            self.lam = self._select_lam(sets)
        torch.manual_seed(self.seed)
        R, Zs, Zp, U = self._tensors(sets)
        self.mu, self.sd = R.mean(0), R.std(0) + EPS
        R = torch.tensor((R - self.mu) / self.sd); Zs = torch.tensor(Zs); Zp = torch.tensor(Zp); U = torch.tensor(U)
        if self.residual:
            self.model = ResidualGate(R.shape[1], W_ZSUM, self.hidden)
        else:
            self.model = Gate(R.shape[1], self.hidden, conditional=self.conditional)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=self.wd)
        tgt = torch.softmax(U / self.tau, dim=1)
        for _ in range(self.epochs):                      # ListNet: cross-entropy between rankings
            w = self.model(R)
            s = w[:, :1] * Zs - (Zp * w[:, None, 1:]).sum(-1)
            loss = -(tgt * torch.log_softmax(s, dim=1)).sum(1).mean()
            if self.residual and self.lam > 0:
                loss = loss + self.lam * self.model.delta(R).pow(2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        self.final_loss = float(loss)
        return self

    def _select_lam(self, sets):
        pids = np.array(sorted({q.pid for q in sets}))
        rng = np.random.default_rng(self.seed + 7)
        val = set(rng.choice(pids, max(1, len(pids) // 5), replace=False).tolist())
        tr = [q for q in sets if q.pid not in val]
        va = [q for q in sets if q.pid in val]
        best, best_u = None, -np.inf
        self.lam_scores = {}
        for lam in self.lam_grid:
            m = GatedFusion(feat_idx=self.feat_idx, target=self.target, hidden=self.hidden, epochs=self.epochs,
                            lr=self.lr, wd=self.wd, tau=self.tau, seed=self.seed, residual=True, lam=lam).fit(tr)
            idx, _ = m.pick(va)
            u = float(np.mean([(q.u_target if self.target == "clean" else q.u_target_obs)[i]
                               for q, i in zip(va, idx)]))
            self.lam_scores[lam] = u
            if u > best_u + 1e-9:
                best, best_u = lam, u
        return best

    @torch.no_grad()
    def weights(self, sets):
        R = np.stack([q.r[self.feat_idx] for q in sets])
        return self.model(torch.tensor((R - self.mu) / self.sd, dtype=torch.float32)).numpy()

    def pick(self, sets):
        W = self.weights(sets)
        idx = []
        for q, w in zip(sets, W):
            s = w[0] * q.z_sem - q.z_phys @ w[1:]
            idx.append(0 if np.allclose(s, s[0]) else int(np.argmax(s)))
        return np.array(idx), W
