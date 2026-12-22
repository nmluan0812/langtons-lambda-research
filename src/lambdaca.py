"""Lambda-parameterised cellular automata: any K, 1D/2D, hashed lazy rule tables.

A neighbourhood maps to a non-quiescent state with probability `lam`, decided by a
seeded hash (no K^N table is stored). The all-quiescent neighbourhood maps to 0.
lam ranges over [0, 1-1/K]; the sweep uses lam_rel = lam / (1-1/K) in [0, 1].

Sweep:  python lambdaca.py --nbhd 1d3 vn --K 2 4 16 64 256 --out results.csv
Note: plug-in entropies are biased low when K is comparable to the sample count.
"""
import argparse, csv, itertools, math, os
from collections import deque
from multiprocessing import Pool
import numpy as np

U = np.uint64
_M1, _M2, _G = U(0xBF58476D1CE4E5B9), U(0x94D049BB133111EB), U(0x9E3779B97F4A7C15)

NBHD = {
    "1d3": [(-1,), (0,), (1,)],
    "1d5": [(i,) for i in range(-2, 3)],
    "vn": [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)],
    "moore": list(itertools.product((-1, 0, 1), repeat=2)),
}


def _mix(h):
    h = (h ^ (h >> U(30))) * _M1
    h = (h ^ (h >> U(27))) * _M2
    return h ^ (h >> U(31))


def _unit(h):
    return (h >> U(11)).astype(np.float64) / 2.0**53


def _H(counts):
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log(p)).sum())


class Rule:
    def __init__(self, K, lam, nbhd, seed=0, dist="uniform"):
        self.K, self.lam, self.seed, self.dist = K, lam, seed, dist
        self.offs = NBHD[nbhd]
        self.dim = len(self.offs[0])

    def lookup(self, ns):
        """ns: equally-shaped state arrays, one per neighbourhood cell."""
        h = np.full(ns[0].shape, self.seed, dtype=U)
        quiet = np.ones(ns[0].shape, bool)
        for n in ns:
            h = _mix(h ^ (n.astype(U) + _G))
            quiet &= n == 0
        v = _unit(_mix(h ^ _G))
        if self.dist == "skew":
            v = v**3  # favours low non-zero states
        s = 1 + (v * (self.K - 1)).astype(np.int64)
        return np.where((_unit(h) < self.lam) & ~quiet, s, 0).astype(np.uint16)

    def __call__(self, g):
        ax = tuple(range(self.dim))
        return self.lookup([np.roll(g, tuple(-x for x in o), ax) for o in self.offs])


def rule_stats(rule, rng, m=50_000):
    """Measured lambda and normalised output entropy over m random neighbourhoods."""
    ns = [rng.integers(0, rule.K, m).astype(np.uint16) for _ in rule.offs]
    out = rule.lookup(ns)
    return float((out != 0).mean()), _H(np.bincount(out, minlength=rule.K)) / math.log(rule.K)


def simulate(rule, shape, T, rng, window=50):
    """Random IC, run <= T steps with cycle detection. Returns IC, last `window` states, info."""
    g = rng.integers(0, rule.K, shape).astype(np.uint16)
    g0, seen, tail = g, {}, deque(maxlen=window)
    info = dict(transient=T, period=0, cycled=False)
    for t in range(T):
        k = hash(g.tobytes())
        if k in seen:
            info = dict(transient=seen[k], period=t - seen[k], cycled=True)
            tail.clear()  # measure on the attractor only
            break
        seen[k] = t
        tail.append(g)
        g = rule(g)
    while len(tail) < window:
        tail.append(g)
        g = rule(g)
    return g0, np.stack(tail), info


def _mi(a, c, B):
    return (_H(np.bincount(a.ravel(), minlength=B)) + _H(np.bincount(c.ravel(), minlength=B))
            - _H(np.bincount((a * B + c).ravel(), minlength=B * B))) / math.log(B)


def measures(S, K):
    B = min(K, 16)  # MI on states quantised to B bins to limit estimator bias
    b = S.astype(np.int64) * B // K
    return dict(activity=float((S != 0).mean()),
                H=_H(np.bincount(S.ravel(), minlength=K)) / math.log(K),
                MI_space=_mi(b, np.roll(b, -1, axis=-1), B),
                MI_time=_mi(b[:-1], b[1:], B))


def damage(rule, g, rng, steps=50):
    """Fraction of cells differing after `steps` from a single-cell perturbation."""
    a, b = g, g.copy()
    i = tuple(int(rng.integers(s)) for s in g.shape)
    b[i] = (int(b[i]) + int(rng.integers(1, rule.K))) % rule.K
    for _ in range(steps):
        a, b = rule(a), rule(b)
    return float((a != b).mean())


def classify(r):
    """Heuristic labels: fixed/periodic ~ I/II, chaotic ~ III, complex ~ IV candidate."""
    if r["cycled"]:
        return "fixed" if r["period"] == 1 else "periodic"
    return "chaotic" if r["damage"] >= 0.1 else "complex"


def one_run(K, lam_rel, nbhd, dist, rule_seed, ic, size, T):
    lam = lam_rel * (1 - 1 / K)
    rule = Rule(K, lam, nbhd, rule_seed, dist)
    rng = np.random.default_rng([K, int(round(lam_rel * 1e6)), rule_seed, ic,
                                 list(NBHD).index(nbhd), dist == "skew"])
    g0, S, info = simulate(rule, (size,) * rule.dim, T, rng)
    lam_meas, lam_ent = rule_stats(rule, np.random.default_rng(rule_seed))
    row = dict(nbhd=nbhd, K=K, dist=dist, lam_rel=lam_rel, lam_target=lam, rule=rule_seed, ic=ic,
               lam_meas=lam_meas, lam_ent=lam_ent, **info, **measures(S, K),
               damage=damage(rule, g0, rng))
    row["cls"] = classify(row)
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--nbhd", nargs="+", default=["1d3", "vn"], choices=list(NBHD))
    p.add_argument("--K", nargs="+", type=int, default=[2, 4, 16, 64, 256])
    p.add_argument("--nlam", type=int, default=11)
    p.add_argument("--rules", type=int, default=10)
    p.add_argument("--ics", type=int, default=3)
    p.add_argument("--size1d", type=int, default=200)
    p.add_argument("--size2d", type=int, default=48)
    p.add_argument("--T", type=int, default=300)
    p.add_argument("--dist", default="uniform", choices=["uniform", "skew"])
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--out", default="results.csv")
    a = p.parse_args()
    jobs = [(K, float(l), nb, a.dist, r, i, a.size1d if len(NBHD[nb][0]) == 1 else a.size2d, a.T)
            for nb in a.nbhd for K in a.K for l in np.linspace(0, 1, a.nlam)
            for r in range(a.rules) for i in range(a.ics)]
    print(f"{len(jobs)} runs on {a.workers} workers")
    with Pool(a.workers) as pool:
        rows = pool.starmap(one_run, jobs, chunksize=8)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
