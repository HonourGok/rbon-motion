"""Render the demo as an MP4 (fallback recording for the presentation).

For each showcase query: 8 candidate skeletons side by side (2x4), the typed text and the clean
intent on top, a badge on the clip each selector picks, and the RG-Fuse channel weights.
Frames are drawn with matplotlib and encoded once with ffmpeg (H.264, CRF 23, veryfast).
"""
import argparse
import json
import os
import subprocess
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
LEFT = {1, 4, 7, 10, 13, 16, 18, 20}
RIGHT = {2, 5, 8, 11, 14, 17, 19, 21}
BADGE = {"rg_fuse": ("RG-Fuse", "#e15759"), "zsum": ("Fixed", "#76b7b2"), "sem": ("Sem", "#4e79a7"),
         "phys": ("Phys", "#f28e2b")}
GNAME = ["sem", "skate", "pen", "float", "jerk", "bone"]


def project(P, cx, cz):
    a, e = np.radians(35), np.radians(18)
    x, y, z = P[..., 0] - cx, P[..., 1], P[..., 2] - cz
    xr = x * np.cos(a) - z * np.sin(a)
    zr = x * np.sin(a) + z * np.cos(a)
    return np.stack([xr, y * np.cos(e) - zr * np.sin(e)], -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo_json", required=True, help="the DATA json extracted by build_demo (results/demo_data.json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seconds_per_query", type=float, default=8.0)
    a = ap.parse_args()
    D = json.load(open(a.demo_json))
    fps = D["fps"]
    tmp = tempfile.mkdtemp()
    k = 0
    for q in D["queries"]:
        J = np.array(q["joints"], dtype=np.float32) / 100.0      # (N, T, 22, 3) metres
        N, T = J.shape[:2]
        n_frames = int(a.seconds_per_query * fps)
        fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
        for f in range(n_frames):
            fig.clf()
            t = f % T
            fig.text(0.02, 0.955, f"Typed ({q['variant']}, evidence: {q['cond'].replace('_', ' ')}): {q['observed']}",
                     fontsize=11, weight="bold")
            fig.text(0.02, 0.925, f"Clean intent (evaluation only): {q['clean']}", fontsize=10, color="#555")
            if q.get("gate"):
                w = np.array(q["gate"]); w = w / w.sum()
                fig.text(0.02, 0.895, "RG-Fuse weights: " + "  ".join(f"{n} {v:.0%}" for n, v in zip(GNAME, w)),
                         fontsize=9.5, color="#e15759")
            best = int(np.argmin(q["guo_dist"]))
            for c in range(N):
                ax = fig.add_axes([0.02 + (c % 4) * 0.245, 0.46 - (c // 4) * 0.43, 0.23, 0.40])
                root = J[c, :, 0]
                cx, cz = (root[:, 0].min() + root[:, 0].max()) / 2, (root[:, 2].min() + root[:, 2].max()) / 2
                P = project(J[c, t], cx, cz)
                tr = project(np.stack([root[: t + 1, 0], 0 * root[: t + 1, 1], root[: t + 1, 2]], -1), cx, cz)
                for g in np.linspace(-3, 3, 13):
                    for seg in (np.array([[g, 0, -3], [g, 0, 3]]), np.array([[-3, 0, g], [3, 0, g]])):
                        s = project(seg + [cx, 0, cz], cx, cz); ax.plot(s[:, 0], s[:, 1], color="#ebebe7", lw=.6)
                ax.plot(tr[:, 0], tr[:, 1], color="#e15759", alpha=.35, lw=1.5)
                for j, p in enumerate(PARENTS):
                    if p >= 0:
                        col = "#4e79a7" if j in LEFT else "#e15759" if j in RIGHT else "#2b2d31"
                        ax.plot(P[[p, j], 0], P[[p, j], 1], color=col, lw=2.4, solid_capstyle="round")
                ax.scatter(P[15, 0], P[15, 1], s=40, color="#2b2d31", zorder=5)
                ext = max(np.ptp(root[:, 0]), np.ptp(root[:, 2]), 1.5) / 2 + 0.8
                ax.set_xlim(-ext, ext); ax.set_ylim(-0.6, 2 * ext - 0.6); ax.set_aspect("equal"); ax.axis("off")
                tags = [BADGE[m] for m in BADGE if q["picks"].get(m) == c]
                for i, (lab, colr) in enumerate(tags):
                    ax.text(0.02 + 0.22 * i, 0.97, lab, transform=ax.transAxes, fontsize=9, color="white", va="top",
                            bbox=dict(boxstyle="round,pad=0.25", fc=colr, ec="none"))
                ax.text(0.98, 0.97, f"cand {c}" + (" · best" if c == best else ""), transform=ax.transAxes,
                        ha="right", va="top", fontsize=8.5, color="#666")
                ax.text(0.5, -0.02, f"held-out dist {q['guo_dist'][c]:.2f}   sem {q['sem_obs'][c]:.2f}   "
                        f"phys z {q['z_phys'][c]:+.2f}", transform=ax.transAxes, ha="center", fontsize=8.5,
                        color="#333")
                if q["picks"].get("rg_fuse") == c:
                    for sp in ax.spines.values():
                        sp.set_visible(True); sp.set_color("#e15759"); sp.set_linewidth(2)
                    ax.axis("on"); ax.set_xticks([]); ax.set_yticks([])
            fig.savefig(f"{tmp}/f{k:05d}.jpg", dpi=100, pil_kwargs={"quality": 88})
            k += 1
        plt.close(fig)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", f"{tmp}/f%05d.jpg",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", a.out], check=True)
    print("wrote", a.out, f"{os.path.getsize(a.out) / 1e6:.1f} MB", k, "frames")


if __name__ == "__main__":
    main()
