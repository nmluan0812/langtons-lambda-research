"""Visualise rules.
  python viz.py gallery --nbhd 1d3 --K 64 --lam 0.1 0.3 0.5 0.7 1.0 --out g.png
  python viz.py anim --nbhd moore --K 16 --lam 0.5 --out a.gif
--lam values are lam_rel in [0, 1]. Colours are a random palette (state 0 = black).
"""
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from lambdaca import NBHD, Rule


def palette(K):
    p = np.random.default_rng(0).integers(40, 256, (K, 3), dtype=np.uint8)
    p[0] = 0
    return p


def evolve(a, lam_rel):
    rule = Rule(a.K, lam_rel * (1 - 1 / a.K), a.nbhd, a.seed, a.dist)
    g = np.random.default_rng(a.seed).integers(0, a.K, (a.size,) * rule.dim).astype(np.uint16)
    frames = [g]
    for _ in range(a.T):
        frames.append(rule(frames[-1]))
    return frames


def gallery(a):
    pal, dim = palette(a.K), len(NBHD[a.nbhd][0])
    times = [0, a.T // 8, a.T // 2, a.T]
    if dim == 1:
        fig, axs = plt.subplots(1, len(a.lam), figsize=(3 * len(a.lam), 4), squeeze=False)
        for ax, l in zip(axs[0], a.lam):
            ax.imshow(pal[np.stack(evolve(a, l))], interpolation="nearest", aspect="auto")
            ax.set_title(f"λ_rel={l}"); ax.set_xticks([]); ax.set_ylabel("time ↓")
    else:
        fig, axs = plt.subplots(len(a.lam), len(times), figsize=(2.6 * len(times), 2.6 * len(a.lam)), squeeze=False)
        for row, l in zip(axs, a.lam):
            fr = evolve(a, l)
            for ax, t in zip(row, times):
                ax.imshow(pal[fr[t]], interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([])
                ax.set_title(f"λ_rel={l}, t={t}", fontsize=8)
    fig.suptitle(f"{a.nbhd}, K={a.K}, {a.dist}")
    fig.tight_layout(); fig.savefig(a.out, dpi=110)


def anim(a):
    assert len(NBHD[a.nbhd][0]) == 2, "anim is for 2D neighbourhoods"
    pal, fr = palette(a.K), evolve(a, a.lam[0])
    fig, ax = plt.subplots(figsize=(4, 4)); ax.axis("off")
    im = ax.imshow(pal[fr[0]], interpolation="nearest")
    FuncAnimation(fig, lambda i: im.set_data(pal[fr[i]]) or [im], frames=len(fr)).save(
        a.out, writer=PillowWriter(fps=10))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["gallery", "anim"])
    p.add_argument("--nbhd", default="1d3", choices=list(NBHD))
    p.add_argument("--K", type=int, default=16)
    p.add_argument("--lam", type=float, nargs="+", default=[0.1, 0.3, 0.5, 0.7, 1.0])
    p.add_argument("--size", type=int, default=None)
    p.add_argument("--T", type=int, default=150)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dist", default="uniform", choices=["uniform", "skew"])
    p.add_argument("--out", default="out.png")
    a = p.parse_args()
    a.size = a.size or (150 if len(NBHD[a.nbhd][0]) == 1 else 64)
    {"gallery": gallery, "anim": anim}[a.mode](a)
