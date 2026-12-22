"""Classify what single seeds become in hashed rules below the annealed threshold (any neighbourhood).
  python structures.py --lam 0.40 --K 4 16 64 256 4096 --trials 400 --out data/structures.csv
  python structures.py --nbhd vn --lam 0.20 --K 4 16 64 256 --trials 300 --out data/structures_vn.csv
A survivor at step T is 'fixed' (static), 'oscillator' (repeats in place), 'glider' (repeats shifted),
'expanding' (more than --cap active cells; 2D only in practice) or 'other' (no period <= 39 in its
last 40 steps: still evolving or aperiodic)."""
import argparse
import numpy as np
import pandas as pd
from lambdaca import NBHD, Rule


def run(K, lam, seed, s0, T, keep=40, nbhd="1d3", cap=2000):
    rule = Rule(K, lam, nbhd, seed)
    pad = 2 * max(abs(x) for o in rule.offs for x in o)
    g, off, hist = np.full((1,) * rule.dim, s0, np.uint16), np.zeros(rule.dim, int), []
    for _ in range(T):
        out = rule(np.pad(g, pad))
        idx = np.nonzero(out)
        if idx[0].size == 0:
            return None
        lo, hi = [i.min() for i in idx], [i.max() for i in idx]
        off = off + np.array(lo) - pad
        g = out[tuple(slice(a, b + 1) for a, b in zip(lo, hi))]
        if idx[0].size > cap:
            return "expanding"
        hist.append((off.copy(), g.copy()))
    return hist[-keep:]


def classify(hist):
    o1, g1 = hist[-1]
    for p in range(1, len(hist)):
        o0, g0 = hist[-1 - p]
        if g0.shape == g1.shape and (g0 == g1).all():
            return ("fixed" if p == 1 else "oscillator") if not (o1 - o0).any() else "glider"
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nbhd", default="1d3")
    ap.add_argument("--cap", type=int, default=2000)
    ap.add_argument("--lam", type=float, default=0.40)
    ap.add_argument("--K", nargs="+", type=int, default=[4, 16, 64, 256, 4096])
    ap.add_argument("--trials", type=int, default=400)
    ap.add_argument("--T", type=int, default=300)
    ap.add_argument("--out", default="data/structures.csv")
    a = ap.parse_args()
    rows = []
    for K in a.K:
        rng = np.random.default_rng([K, int(a.lam * 1e6)] + ([] if a.nbhd == '1d3' else [list(NBHD).index(a.nbhd)]))
        seeds, s0s = rng.integers(0, 2**32, a.trials), rng.integers(1, K, a.trials)
        c = dict(fixed=0, oscillator=0, glider=0, other=0, expanding=0)
        for sd, s0 in zip(seeds, s0s):
            h = run(K, a.lam, int(sd), int(s0), a.T, nbhd=a.nbhd, cap=a.cap)
            if h is not None:
                c["expanding" if isinstance(h, str) else classify(h)] += 1
        rows.append(dict(nbhd=a.nbhd, K=K, lam=a.lam, trials=a.trials, T=a.T, survived=sum(c.values()), **c))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
