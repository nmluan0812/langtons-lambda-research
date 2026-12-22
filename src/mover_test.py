"""Direct test of the glider-closure mechanism (1D radius 1, hashed rules, lambda = 0.40).
Hypothesis: a lone cell moving one site per step gets a fresh state from the hash at each step and survives forever only
if its state sequence revisits an earlier state while every visited state keeps its two neighbours quiescent.
For a rule, state s is a valid right-mover state if f(0,s,0)=0, f(0,0,s)=0, f(s,0,0)!=0; it hands over to f(s,0,0).
Predicted: a seed persists as a lone mover for T steps iff its orbit stays in the valid set for T steps.
  (1) exactness: predicted vs simulated pure movers, same seeds;  (2) closure model P = 2 sum_m q^m prod(1-i/(K-1)) m/(K-1),
  q = lam (1-lam)^2, against Monte Carlo over rules;  (3) share of all survivors that this channel explains.
  python src/mover_test.py --out data/mover_test.csv"""
import argparse
import numpy as np
import pandas as pd
from fast import fast_trials
from lambdaca import Rule


def alive_sets(rule, K, T):
    S, z = np.arange(K, dtype=np.uint16), np.zeros(K, np.uint16)
    f00s, f0s0, fs00 = rule.lookup([z, z, S]), rule.lookup([z, S, z]), rule.lookup([S, z, z])
    res = []
    for valid, nxt in [((f0s0 == 0) & (f00s == 0) & (fs00 != 0), fs00), ((f0s0 == 0) & (fs00 == 0) & (f00s != 0), f00s)]:
        valid = valid.copy(); valid[0] = False
        a = valid.copy()
        for _ in range(T - 1):
            a = valid & a[nxt.astype(np.int64)]
        res.append(a)
    return res[0] | res[1]


def pure_mover(rule, s0, T):
    g, off, d = np.array([s0], np.uint16), 0, None
    for _ in range(T):
        out = rule(np.pad(g, 2))
        idx = np.nonzero(out)[0]
        if idx.size == 0 or idx[-1] != idx[0]:
            return False
        new = off + idx[0] - 2
        if abs(new - off) != 1 or (d is not None and new - off != d):
            return False
        d, off, g = new - off, new, out[idx[0]:idx[0] + 1]
    return True


def analytic(K, lam):
    q, n, p, tot = lam * (1 - lam) ** 2, K - 1, 1.0, 0.0
    for m in range(1, min(K, 400)):
        tot += q**m * p * m / n
        p *= 1 - m / n
    return 2 * tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam", type=float, default=0.40)
    ap.add_argument("--T", type=int, default=300)
    ap.add_argument("--K", nargs="+", type=int, default=[4, 16, 64, 256, 1024, 4096])
    ap.add_argument("--out", default="data/mover_test.csv")
    a = ap.parse_args()
    rows = []
    for K in a.K:
        agree = n = 0
        if K <= 256:  # (1) exactness on 400 seeds
            rng = np.random.default_rng([K, 11])
            for sd, s0 in zip(rng.integers(0, 2**32, 400), rng.integers(1, K, 400)):
                rule = Rule(K, a.lam, "1d3", int(sd))
                agree += bool(alive_sets(rule, K, a.T)[int(s0)]) == pure_mover(rule, int(s0), a.T); n += 1
        rng = np.random.default_rng([K, 13])  # (2) Monte Carlo over rules, all start states
        R = int(min(4000, max(300, 2e6 / K)))
        mc = np.mean([alive_sets(Rule(K, a.lam, "1d3", int(sd)), K, a.T)[1:].mean() for sd in rng.integers(0, 2**32, R)])
        d, *_ = fast_trials("1d3", K, a.lam, 20000, a.T)  # (3) all survivors at T
        rows.append(dict(K=K, lam=a.lam, T=a.T, exact_agree=agree if n else -1, exact_n=n, rules_mc=R, p_mover_mc=mc,
                         p_mover_model=analytic(K, a.lam), p_survive=(d > a.T).mean(), trials=20000))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
