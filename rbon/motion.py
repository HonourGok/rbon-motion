"""Motion utilities: resampling, canonicalisation, and motion-only physical-plausibility evidence.

All functions take Y-up world joints (T, J, 3) in metres with SMPL joint order
(0 pelvis, 1 L_hip, 2 R_hip, 7 L_ankle, 8 R_ankle, 10 L_foot, 11 R_foot,
16 L_shoulder, 17 R_shoulder, 20/21 wrists).
"""
from __future__ import annotations

from typing import Dict

import numpy as np

FEET = (7, 8, 10, 11)
L_HIP, R_HIP, L_SH, R_SH = 1, 2, 16, 17


def resample(j: np.ndarray, src_fps: float, dst_fps: float) -> np.ndarray:
    if abs(src_fps - dst_fps) < 1e-6:
        return j
    T = len(j)
    t_src = np.arange(T) / src_fps
    t_dst = np.arange(0, t_src[-1] + 1e-9, 1.0 / dst_fps)
    flat = j.reshape(T, -1)
    out = np.stack([np.interp(t_dst, t_src, flat[:, k]) for k in range(flat.shape[1])], 1)
    return out.reshape(len(t_dst), *j.shape[1:]).astype(np.float32)


def forward_dir(frame: np.ndarray) -> np.ndarray:
    """Facing direction on the ground plane: up x (right - left), averaged over hips and shoulders."""
    across = (frame[R_HIP] - frame[L_HIP]) + (frame[R_SH] - frame[L_SH])
    f = np.cross(np.array([0.0, 1.0, 0.0]), across)
    f[1] = 0
    return f / (np.linalg.norm(f) + 1e-8)


def canonicalize_tmr(j: np.ndarray) -> np.ndarray:
    """Canonical frame of the joints66 TMR scorer (verified with its own VAE decoder):
    first-frame pelvis at x=z=0, initial facing -Z, lowest joint over the clip at y=0."""
    j = np.asarray(j[:, :22], dtype=np.float64).copy()
    j[..., 1] -= j[..., 1].min()
    j[..., [0, 2]] -= j[0, 0, [0, 2]]
    f = forward_dir(j[0])
    ang = np.arctan2(f[0], f[2])          # angle of f from +Z around Y
    target = np.pi                        # -Z
    a = target - ang
    c, s = np.cos(a), np.sin(a)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])  # rotation about +Y
    return (j @ R.T).astype(np.float32)


# ---------------- physical plausibility (motion-only modality) ----------------

def contact_mask(j: np.ndarray, fps: float, h_thr: float = 0.05, v_thr: float = 0.25) -> np.ndarray:
    """Foot joints considered in ground contact: low AND slow (HumanML3D-style detector)."""
    f = j[:, FEET]
    v = np.linalg.norm(np.diff(f, axis=0), axis=-1) * fps
    return (f[1:, :, 1] < h_thr) & (v < v_thr)


def physics_metrics(j: np.ndarray, fps: float = 30.0) -> Dict[str, float]:
    """Kinematic plausibility indicators (lower = better), all computed from joints alone.

    skate        mean horizontal speed (m/s) of feet while close to the ground (foot sliding)
    penetration  mean depth (m) of joints below the clip's ground estimate (foot floor height)
    float        fraction of frames where no foot is near the ground while the pelvis is not
                 rising (sustained floating, excludes ballistic jumps poorly -> kept mild)
    jerk         mean |d^3 x / dt^3| over body joints (m/s^3), high-frequency jitter
    bone_cv      coefficient of variation of bone lengths over time (rigidity violation)
    """
    j = np.asarray(j[:, :22], dtype=np.float64)
    T = len(j)
    feet = j[:, FEET]
    toes = j[:, [10, 11]]
    ground = np.percentile(feet[..., 1].min(1), 5)  # robust ground estimate
    h = feet[..., 1] - ground
    # foot skating (Yuan et al. PhysDiff / GMD convention): toe horizontal speed weighted by
    # (2 - 2^(h/H)) for toes below H = 5 cm; 0 when the toe is above H
    H = 0.05
    ht = toes[1:, :, 1] - ground
    vt = np.linalg.norm(np.diff(toes[..., [0, 2]], axis=0), axis=-1) * fps
    w = np.clip(2 - 2 ** (np.clip(ht, 0, None) / H), 0, None) * (ht < H)
    skate = float((vt * w).sum() / max((ht < H).sum(), 1))
    pen = float(np.clip(ground - j[..., 1].min(1), 0, None).mean())  # per-frame depth of lowest joint
    no_contact = h.min(1) > 0.10
    pel_vy = np.gradient(j[:, 0, 1]) * fps
    floating = float((no_contact & (np.abs(pel_vy) < 0.2)).mean())
    jerk = float(np.abs(np.diff(j, n=3, axis=0)).mean() * fps ** 3) if T > 3 else 0.0
    from .guofeats.paramUtil import t2m_kinematic_chain
    bones = [(c[k], c[k + 1]) for c in t2m_kinematic_chain for k in range(len(c) - 1)]
    bl = np.stack([np.linalg.norm(j[:, a] - j[:, b], axis=-1) for a, b in bones], 1)
    bone_cv = float((bl.std(0) / (bl.mean(0) + 1e-8)).mean())
    return {"skate": skate, "penetration": pen, "float": floating, "jerk": jerk, "bone_cv": bone_cv}


PHYS_KEYS = ["skate", "penetration", "float", "jerk", "bone_cv"]
