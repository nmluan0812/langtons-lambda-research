"""Effective exponents (delta, theta, zeta) vs K at one lambda: does the deviation from the annealed limit shrink with K?
  python kcheck.py --lam 0.54 --trials 3000 --out data/kcheck.csv"""
import argparse
import numpy as np
import pandas as pd
from fast import fast_trials
from spread_analyze import line

ap = argparse.ArgumentParser()
ap.add_argument("--nbhd", default="1d3")
ap.add_argument("--lam", type=float, default=0.54)
ap.add_argument("--seed", type=int, default=5)
ap.add_argument("--ncap", type=int, default=20000)
ap.add_argument("--trials", type=int, default=3000)
ap.add_argument("--T", type=int, default=2048)
ap.add_argument("--out", default="data/kcheck.csv")
a = ap.parse_args()
T, cps = a.T, [2**k for k in range(int(np.log2(a.T)) + 1)]
win = np.array([c for c in cps if c >= T / 16])
ts = np.unique(np.geomspace(T / 16, T, 12).astype(int))
rows = []
for name, K, ann in [("annealed", 0, True), ("16777216", 2**24, False), ("1048576", 2**20, False), ("65535", 65535, False),
                     ("4096", 4096, False), ("256", 256, False)]:
    d, N, _, _, _, S = fast_trials(a.nbhd, K, a.lam, a.trials, T, ncap=a.ncap, annealed=ann, seed=a.seed, r2=True)
    P = (d[:, None] > ts).mean(0)
    rows.append(dict(nbhd=a.nbhd, seed=a.seed, model=name, K=K, lam=a.lam, trials=a.trials, T=T, PT=(d > T).mean(),
                     delta_eff=-line(ts, P)[0], theta_eff=line(win, N.mean(0)[[cps.index(c) for c in win]])[0],
                     zeta_eff=line(win, (S.mean(0) / np.maximum(N.mean(0), 1e-12))[[cps.index(c) for c in win]])[0]))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(a.out, index=False)
