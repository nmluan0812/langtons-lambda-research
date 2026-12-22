"""Corrections to scaling: local exponents of the annealed model at lambda_delta, extrapolated to t -> infinity.
  python src/extrapolate.py
Local slopes are taken between successive checkpoints (t, 2t), assigned to t*sqrt(2); P(t) and mean N(t) are linearly interpolated
in lambda to lambda_delta. A straight line in 1/t over t >= T/64 is fitted; the intercept estimates the asymptotic exponent.
Bootstrap (B=200) resamples trials, re-estimating lambda_delta each time."""
import numpy as np
import pandas as pd
from lambdaca import NBHD
from spread_analyze import DP, estimate
from spatial import load

rng, rows = np.random.default_rng(0), []


def local(lams, data, T, cps, lc):
    k = [i for i, c in enumerate(cps) if c >= T / 64]
    t = np.array(cps)[k]
    P = np.array([[(d > c).mean() for c in cps] for d, _, _ in data])
    N = np.array([n.mean(0) for _, n, _ in data])
    Pl, Nl = [np.array([np.interp(lc, lams, X[:, j]) for j in range(len(cps))]) for X in (P, N)]
    dl = -np.diff(np.log(Pl[k])) / np.log(2)
    tl = _ = np.diff(np.log(Nl[k])) / np.log(2)
    tm = t[:-1] * np.sqrt(2)
    return tm, dl, tl


def intercept(tm, y):
    ok = np.isfinite(y)
    return np.polyfit(1 / tm[ok], y[ok], 1)[1] if ok.sum() >= 3 else np.nan


for nb in ["1d3", "1d5", "vn", "moore"]:
    dp = DP[len(NBHD[nb][0])]
    lams, data, cps = load(nb)
    T = cps[-1]
    lc = estimate(lams, [(d, n) for d, n, _ in data], T, cps, dp)["lam_delta"]
    tm, dl, tl = local(lams, data, T, cps, lc)
    d0, t0 = intercept(tm, dl), intercept(tm, tl)
    bd, bt = [], []
    for _ in range(200):
        bdata = []
        for d, n, s in data:
            i = rng.integers(0, len(d), len(d))
            bdata.append((d[i], n[i], s[i]))
        lcb = estimate(lams, [(d, n) for d, n, _ in bdata], T, cps, dp)["lam_delta"]
        if np.isfinite(lcb):
            a, b, c = local(lams, bdata, T, cps, lcb)
            bd.append(intercept(a, b)); bt.append(intercept(a, c))
    rows.append(dict(nbhd=nb, delta_inf=d0, d_lo=np.nanpercentile(bd, 2.5), d_hi=np.nanpercentile(bd, 97.5), delta_DP=dp[0],
                     theta_inf=t0, t_lo=np.nanpercentile(bt, 2.5), t_hi=np.nanpercentile(bt, 97.5), theta_DP=dp[1],
                     slope_delta_last=dl[-1], slope_delta_first=dl[0], points=len(tm)))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv("figs/extrapolation_summary.csv", index=False)
