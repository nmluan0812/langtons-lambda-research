"""Launch model for large-K survival (1D radius 1, hashed rules, lambda = 0.40).
Hypothesis: an isolated active cell (no other active cell within distance 2) that is not the continuation of an isolated parent is a
'launch'; its state is fresh and uniform, so it persists as a lone mover with probability P_mover(K) (mover_test.analytic).
Prediction, no free parameters:  P_survive ~ 1 - exp(-E P_mover),  E = mean number of launches per seed (counted in simulation).
  python src/launch_test.py --out data/launch_test.csv"""
import argparse
import numpy as np
import pandas as pd
from lambdaca import Rule
from mover_test import analytic


def launches(K, lam, seed, s0, T):
    rule, g, off = Rule(K, lam, "1d3", seed), np.array([s0], np.uint32), 0
    prev_pos, prev_iso, count = np.array([0]), {0}, 1  # the seed itself is the first launch
    for _ in range(T):
        out = rule(np.pad(g, 2))
        idx = np.nonzero(out)[0]
        if idx.size == 0:
            break
        off += idx[0] - 2
        g = out[idx[0]:idx[-1] + 1]
        pos = np.nonzero(g)[0] + off
        left = np.r_[True, np.diff(pos) > 2]
        right = np.r_[np.diff(pos) > 2, True]
        iso = pos[left & right]
        for p in iso:
            par = prev_pos[np.abs(prev_pos - p) <= 1]
            if not (len(par) == 1 and int(par[0]) in prev_iso):
                count += 1
        prev_pos, prev_iso = pos, set(int(p) for p in iso)
    return count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam", type=float, default=0.40)
    ap.add_argument("--T", type=int, default=300)
    ap.add_argument("--K", nargs="+", type=int, default=[64, 256, 1024, 4096])
    ap.add_argument("--seeds", type=int, default=4000)
    ap.add_argument("--out", default="data/launch_test.csv")
    a = ap.parse_args()
    obs = pd.read_csv("data/mover_test.csv").set_index("K")
    rows = []
    for K in a.K:
        rng = np.random.default_rng([K, 17])
        L = [launches(K, a.lam, int(sd), int(s0), a.T) for sd, s0 in zip(rng.integers(0, 2**32, a.seeds), rng.integers(1, K, a.seeds))]
        E, p = float(np.mean(L)), analytic(K, a.lam)
        rows.append(dict(K=K, seeds=a.seeds, launches_mean=E, p_mover=p, p_pred=1 - np.exp(-E * p), p_obs=float(obs.loc[K, "p_survive"])))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
