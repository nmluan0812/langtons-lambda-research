"""Width, period and speed of surviving gliders (1D radius 1, hashed rules, lambda = 0.40, T = 300).
  python src/glider_stats.py --out data/glider_stats.csv"""
import argparse
import numpy as np
import pandas as pd
from structures import run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam", type=float, default=0.40)
    ap.add_argument("--K", nargs="+", type=int, default=[4, 64, 256])
    ap.add_argument("--trials", type=int, default=400)
    ap.add_argument("--T", type=int, default=300)
    ap.add_argument("--out", default="data/glider_stats.csv")
    a = ap.parse_args()
    rows = []
    for K in a.K:
        rng = np.random.default_rng([K, 7])
        seeds, s0s = rng.integers(0, 2**32, a.trials), rng.integers(1, K, a.trials)
        W, S, P = [], [], []
        for sd, s0 in zip(seeds, s0s):
            h = run(K, a.lam, int(sd), int(s0), a.T)
            if h is None:
                continue
            o1, g1 = h[-1]
            for p in range(1, len(h)):
                o0, g0 = h[-1 - p]
                if g0.shape == g1.shape and (g0 == g1).all() and o1 != o0:
                    W.append(len(g1)); S.append((o1 - o0) / p); P.append(p)
                    break
        rows.append(dict(K=K, lam=a.lam, seeds=a.trials, T=a.T, gliders=len(W), width_median=np.median(W),
                         period_median=np.median(P), max_speed=int(np.sum(np.abs(S) == 1))))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
