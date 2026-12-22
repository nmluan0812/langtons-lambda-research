"""CA reservoir probe, readout-free (Legenstein & Maass style), 1D rules.
m input streams are injected into 8 cells. Kernel quality KQ = rank of final-state matrix for
independent random streams (separation); generalisation rank GR = rank when streams differ
only by 2% bit-flip noise (should be low). Capability score = (KQ - GR)/m.
(A linear readout does not work here: hashed rules scramble state labels pseudo-randomly.)
  python reservoir.py --nbhd 1d3 --K 2 16 256 --rules 6 --out reservoir.csv
Dotted line = mean-field lam_c = 1/N (compare with spread_analyze lam_c).
"""
import argparse, csv, os
from multiprocessing import Pool
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from lambdaca import NBHD, Rule

C = 4  # cell classes: quiescent + three bins of non-quiescent state


def probe(K, lam, nbhd, seed, L=200, n=20, m=100, sub=2, nin=8, noise=0.02):
    rng = np.random.default_rng(seed)
    rule, pos = Rule(K, lam, nbhd, seed), rng.choice(L, nin, replace=False)
    g0 = rng.integers(0, K, L).astype(np.uint16)

    def final_rank(U):  # U: (m, n, nin) input bits
        G = np.tile(g0, (m, 1))
        for t in range(n):
            G[:, pos] = 1 + U[:, t] if K > 2 else U[:, t]
            for _ in range(sub):
                G = rule.lookup([np.roll(G, -o[0], axis=-1) for o in rule.offs])
        F = (np.where(G == 0, 0, 1 + G % 3)[..., None] == np.arange(C)).reshape(m, -1)
        return np.linalg.matrix_rank(F.astype(float))

    kq = final_rank(rng.integers(0, 2, (m, n, nin)))
    base = rng.integers(0, 2, (1, n, nin))
    gr = final_rank(base ^ (rng.random((m, n, nin)) < noise))
    return dict(nbhd=nbhd, K=K, lam=lam, rule=seed, kq=kq / m, gr=gr / m, score=(kq - gr) / m)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--nbhd", default="1d3", choices=[k for k in NBHD if len(NBHD[k][0]) == 1])
    p.add_argument("--K", nargs="+", type=int, default=[2, 16, 256])
    p.add_argument("--lam", nargs=3, type=float, default=[0.1, 0.9, 9], metavar=("LO", "HI", "N"))
    p.add_argument("--rules", type=int, default=6)
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--out", default="reservoir.csv")
    a = p.parse_args()
    jobs = [(K, float(l), a.nbhd, r) for K in a.K for l in np.linspace(a.lam[0], a.lam[1], int(a.lam[2]))
            for r in range(a.rules)]
    with Pool(a.workers) as pool:
        rows = pool.starmap(probe, jobs)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
    import pandas as pd
    df = pd.DataFrame(rows)
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    for ax, col, t in zip(axs, ["kq", "gr", "score"], ["kernel quality", "generalisation rank", "KQ - GR"]):
        for K, g in df.groupby("K"):
            s = g.groupby("lam")[col].agg(["mean", "sem"])
            ax.errorbar(s.index, s["mean"], s["sem"], marker="o", ms=3, capsize=2, label=f"K={K}")
        ax.axvline(1 / len(NBHD[a.nbhd]), color="k", ls=":")
        ax.set_xlabel("λ"); ax.set_title(t)
    axs[0].legend(); fig.suptitle(a.nbhd); fig.tight_layout()
    fig.savefig(a.out.replace(".csv", ".png"), dpi=110)


if __name__ == "__main__":
    main()
