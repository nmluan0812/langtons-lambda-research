"""Single-seed spreading experiments: is the many-state edge a directed-percolation transition?

For K->inf a hashed lambda-rule never repeats a neighbourhood, so activity follows a
probabilistic CA: any non-quiet neighbourhood fires with probability lam. `--annealed`
adds that control (mean-field lam_c = 1/N). Hashed rules at finite K are quenched versions.

  python spread.py --nbhd 1d3 vn --K 2 16 256 4096 --annealed --trials 400 --out spread.csv.gz
`spread`/`Annealed` below are the readable numpy reference; the sweep uses the numba kernel in
fast.py (identical results for hashed rules, tested). Rows are per trial: died = step of extinction (T+1 = survived), N<t> = active cells at t.
Runs that exceed --ncap active cells count as survivors, with N held at that lower bound.
"""
import argparse, time
import numpy as np
import pandas as pd
from fast import checkpoints, fast_trials
from lambdaca import NBHD, Rule


class Annealed(Rule):
    def __init__(self, lam, nbhd, rng):
        super().__init__(2, lam, nbhd)
        self.rng = rng

    def lookup(self, ns):
        quiet = np.ones(ns[0].shape, bool)
        for n in ns:
            quiet &= n == 0
        return ((self.rng.random(quiet.shape) < self.lam) & ~quiet).astype(np.uint16)


def spread(rule, T, ncap=20000, s0=1):
    """Evolve one seed on an infinite lattice (active bounding box + zero margin).
    Returns active-cell counts N[0..T] and the extinction step (T+1 if alive)."""
    r = max(abs(x) for o in rule.offs for x in o)
    g = np.full((1,) * rule.dim, s0, np.uint16)
    N = np.zeros(T + 1, np.int64)
    N[0] = 1
    for t in range(1, T + 1):
        out = rule(np.pad(g, 2 * r))
        idx = np.nonzero(out)
        if idx[0].size == 0:
            return N, t
        g = out[tuple(slice(i.min(), i.max() + 1) for i in idx)]
        N[t] = idx[0].size
        if N[t] > ncap:
            N[t:] = N[t]
            return N, T + 1
    return N, T + 1


def run_config(nbhd, model, K, lam, trials, T, ncap, seed, r2=False):
    died, N, cps, _, _, *S = fast_trials(nbhd, K, lam, trials, T, ncap, annealed=model == "annealed", seed=seed, r2=r2)
    df = pd.DataFrame(N, columns=[f"N{c}" for c in cps])
    if r2:
        df = pd.concat([df, pd.DataFrame(S[0], columns=[f"S{c}" for c in cps])], axis=1)
    df.insert(0, "died", died)
    df.insert(0, "trial", np.arange(trials))
    for col, v in [("lam", lam), ("K", K), ("model", model), ("nbhd", nbhd)]:
        df.insert(0, col, v)
    return df


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--nbhd", nargs="+", default=["1d3", "vn"], choices=list(NBHD))
    p.add_argument("--K", nargs="*", type=int, default=[2, 16, 256, 4096])
    p.add_argument("--annealed", action="store_true")
    p.add_argument("--trials", type=int, default=2000)
    p.add_argument("--T1d", type=int, default=1024)
    p.add_argument("--T2d", type=int, default=256)
    p.add_argument("--ncap", type=int, default=20000)
    p.add_argument("--lam", nargs=3, type=float, metavar=("LO", "HI", "N"),
                   help="absolute lambda grid; default 0.6/N..2.2/N with 17 points")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--r2", action="store_true", help="also record sum of squared distances S<t> (spatial spread)")
    p.add_argument("--out", default="spread.csv.gz")
    a = p.parse_args()
    dfs, t0 = [], time.time()
    for nb in a.nbhd:
        n, dim = len(NBHD[nb]), len(NBHD[nb][0])
        lo, hi, m = a.lam or (0.6 / n, min(2.2 / n, 1.0), 17)
        models = [("hash", K) for K in a.K] + ([("annealed", 0)] if a.annealed else [])
        for md, K in models:
            for lam in np.linspace(lo, hi, int(m)):
                dfs.append(run_config(nb, md, K, float(lam), a.trials, a.T1d if dim == 1 else a.T2d, a.ncap, a.seed, a.r2))
            pd.concat(dfs).to_csv(a.out, index=False)  # checkpoint after every model
            print(f"{nb} {md} K={K} done ({time.time() - t0:.0f}s)", flush=True)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
