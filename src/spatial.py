"""Spatial exponent zeta (R^2(t) ~ t^zeta) and data collapse (nu_parallel) for the annealed model.
  python src/spatial.py                      # all four neighbourhoods, writes figs/spatial_*.pdf and figs/spatial_summary.csv
Needs data/fine_<nbhd>_ann.csv.gz produced with `spread.py --r2`.
zeta: slope of ln(<S>/<N>) over t in [T/16, T] (S = sum of squared distances of active cells from the seed, averaged over
all trials, as in Munoz et al., PRE 59, 6175), interpolated at lam_delta.
Collapse: t^delta P(t, lam) against (lam - lam_c) t^(1/nu_par), delta fixed at its DP value and lam_c = lam_delta;
nu_par minimises the mean squared difference of neighbouring points after sorting by the scaled abscissa.
Bootstrap (B=100) resamples trials; lam_c is held fixed in the collapse bootstrap.
DP references (Munoz et al. 1999; Luebeck 2004): zeta = 1.26523 (1D), 1.1325 (2D); nu_par = 1.73383 (1D), 1.295 (2D)."""
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lambdaca import NBHD
from spread_analyze import DP, cross_any, estimate, line

REF = {1: dict(zeta=1.26523, nu=1.73383), 2: dict(zeta=1.1325, nu=1.295)}
NBS = {"1d3": "1D, r=1", "1d5": "1D, r=2", "vn": "2D von Neumann", "moore": "2D Moore"}


def load(nb):
    df = pd.read_csv(f"data/fine_{nb}_ann.csv.gz")
    cps = sorted(int(c[1:]) for c in df.columns if c[0] == "N" and c[1:].isdigit())
    lams = np.sort(df.lam.unique())
    out = []
    for l in lams:
        g = df[np.isclose(df.lam, l)]
        out.append((g.died.values, g[[f"N{c}" for c in cps]].values, g[[f"S{c}" for c in cps]].values))
    return lams, out, cps


def zeta_eff(N, S, win, cps):
    idx = [cps.index(c) for c in win]
    return line(np.array(win), S.mean(0)[idx] / N.mean(0)[idx])[0]


def scaled_points(lams, data, T, dp_delta, lc, nu, ts):
    xs, ys = [], []
    for l, (died, _, _) in zip(lams, data):
        P = (died[:, None] > ts).mean(0)
        ok = P * len(died) >= 10
        xs += list((l - lc) * ts[ok] ** (1 / nu)); ys += list(P[ok] * ts[ok] ** dp_delta)
    return np.array(xs), np.array(ys)


def collapse_cost(lams, data, T, dp_delta, lc, nu, ts):
    x, y = scaled_points(lams, data, T, dp_delta, lc, nu, ts)
    if len(x) < 10:
        return np.inf
    y = y[np.argsort(x)]
    return float(np.mean(np.diff(y) ** 2) / np.var(y))


def best_nu(lams, data, T, dp_delta, lc, ts, grid):
    c = [collapse_cost(lams, data, T, dp_delta, lc, nu, ts) for nu in grid]
    return grid[int(np.argmin(c))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=100)
    a = ap.parse_args()
    rng, rows = np.random.default_rng(0), []
    grid = np.linspace(0.8, 3.0, 111)
    for nb in NBS:
        dim = len(NBHD[nb][0]); dp = DP[dim]; ref = REF[dim]
        lams, data, cps = load(nb)
        T = cps[-1]
        win = [c for c in cps if c >= T / 16]
        ts = np.unique(np.geomspace(T / 16, T, 12).astype(int))
        e = estimate(lams, [(d, N) for d, N, _ in data], T, cps, dp)
        lc = e["lam_delta"]
        z_of = lambda dat: np.array([zeta_eff(N, S, win, cps) for _, N, S in dat])
        zeta = np.interp(lc, lams, z_of(data))
        nu = best_nu(lams, data, T, dp[0], lc, ts, grid)
        zb, nb_ = [], []
        for _ in range(a.B):
            bd = []
            for d, N, S in data:
                i = rng.integers(0, len(d), len(d))
                bd.append((d[i], N[i], S[i]))
            lcb = estimate(lams, [(d, N) for d, N, _ in bd], T, cps, dp)["lam_delta"]
            if np.isfinite(lcb):
                zb.append(np.interp(lcb, lams, z_of(bd)))
            nb_.append(best_nu(lams, bd, T, dp[0], lc, ts, grid))
        zlo, zhi = np.percentile(zb, [2.5, 97.5]); nlo, nhi = np.percentile(nb_, [2.5, 97.5])
        rows.append(dict(nbhd=nb, lam_delta=lc, zeta=zeta, zeta_lo=zlo, zeta_hi=zhi, zeta_DP=ref["zeta"],
                         nu=nu, nu_lo=nlo, nu_hi=nhi, nu_DP=ref["nu"], trials=len(data[0][0]), T=T))
        print(rows[-1], flush=True)
        fig, axs = plt.subplots(1, 3, figsize=(15, 4))
        axs[0].plot(lams, z_of(data), "o-"); axs[0].axhline(ref["zeta"], color="k", ls=":"); axs[0].axvline(lc, color="gray", lw=0.7)
        axs[0].set_xlabel("$\\lambda$"); axs[0].set_title("effective $\\zeta$ ($R^2\\sim t^\\zeta$); dotted: DP")
        for ax, n, title in [(axs[1], ref["nu"], f"collapse at DP $\\nu_\\parallel$={ref['nu']}"), (axs[2], nu, f"collapse at best fit $\\nu_\\parallel$={nu:.2f}")]:
            for t in ts:
                xs = [(l - lc) * t ** (1 / n) for l in lams]; ys = [(d > t).mean() * t ** dp[0] for d, _, _ in data]
                ax.plot(xs, ys, ".-", ms=3, lw=0.6)
            ax.set_xlabel("$(\\lambda-\\lambda_c)\\,t^{1/\\nu_\\parallel}$"); ax.set_ylabel("$t^{\\delta}P(t)$"); ax.set_title(title)
        fig.suptitle(f"annealed, {NBS[nb]}"); fig.tight_layout(); fig.savefig(f"figs/spatial_{nb}.pdf"); plt.close(fig)
    pd.DataFrame(rows).to_csv("figs/spatial_summary.csv", index=False)


if __name__ == "__main__":
    main()
