"""Order-parameter exponent beta of the annealed model from the stationary density on a periodic lattice.
  python src/dense.py --nbhd 1d3
All sites start active; the density is averaged over the last quarter of the run. rho ~ (lambda - lambda_c)^beta above lambda_c.
lambda_c is fitted jointly with beta (grid of candidates around the spreading estimate lambda_delta) and, for comparison, held at lambda_delta.
Bootstrap (B=200) resamples replicate runs. DP beta (Bratislava/Munoz tables): 0.2765 (1D), 0.583 (2D).
Annealed (K -> infinity) only."""
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numba import njit
from lambdaca import NBHD

CFG = {  # lambda_delta from the spreading analysis (figs/fine_*_summary.csv), lattice, steps
    "1d3": dict(lam_c=0.5390, L=16384, T=15000), "1d5": dict(lam_c=0.3646, L=16384, T=25000),
    "vn": dict(lam_c=0.2722, L=256, T=4000), "moore": dict(lam_c=0.1631, L=192, T=8000)}
BETA_DP = {1: 0.2765, 2: 0.583}
EPS = [0.02, 0.03, 0.045, 0.07, 0.10, 0.15]


@njit(cache=True)
def dense_run(offs, SY, SX, lam, T, seed):
    np.random.seed(seed)
    no = offs.shape[0]
    g, g2 = np.ones((SY, SX), np.uint8), np.zeros((SY, SX), np.uint8)
    rho = np.zeros(T + 1)
    rho[0] = 1.0
    for t in range(1, T + 1):
        cnt = 0
        for y in range(SY):
            for x in range(SX):
                act = False
                for k in range(no):
                    if g[(y + offs[k, 0]) % SY, (x + offs[k, 1]) % SX] != 0:
                        act = True
                        break
                v = 0
                if act and np.random.random() < lam:
                    v = 1
                    cnt += 1
                g2[y, x] = v
        g, g2 = g2, g
        rho[t] = cnt / (SY * SX)
        if cnt == 0:
            break
    return rho


def fit(lams, rho, lc, emax):
    m = lams - lc > 0
    sel = m & ((lams - lc) / lc <= emax) & (rho > 0)
    if sel.sum() < 3:
        return np.nan, np.inf
    x, y = np.log(lams[sel] - lc), np.log(rho[sel])
    b, a = np.polyfit(x, y, 1)
    return b, float(((y - a - b * x) ** 2).mean())


def estimate(lams, rho, lc0, emax):
    grid = lc0 + np.arange(-0.004, 0.0041, 0.0002) * (lc0 / 0.5)
    fits = [fit(lams, rho, lc, emax) for lc in grid]
    i = int(np.argmin([f[1] for f in fits]))
    return fits[i][0], grid[i], fit(lams, rho, lc0, emax)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nbhd", nargs="+", default=list(CFG))
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--B", type=int, default=200)
    a = ap.parse_args()
    rng, rows = np.random.default_rng(0), []
    for nb in a.nbhd:
        c, dim = CFG[nb], len(NBHD[nb][0])
        offs = np.array([(0,) + o if dim == 1 else o for o in NBHD[nb]], np.int64)
        SY, SX = (1, c["L"]) if dim == 1 else (c["L"], c["L"])
        lams = c["lam_c"] * (1 + np.array(EPS))
        raw = np.zeros((len(lams), a.reps))
        drift = 0.0
        for i, lam in enumerate(lams):
            for r in range(a.reps):
                rho = dense_run(offs, SY, SX, float(lam), c["T"], 1000 * i + r)
                q = len(rho) // 4
                raw[i, r] = rho[3 * q:].mean()
                drift = max(drift, abs(rho[2 * q:3 * q].mean() - raw[i, r]) / max(raw[i, r], 1e-9))
                rows.append(dict(nbhd=nb, lam=lam, rep=r, rho=raw[i, r], T=c["T"], L=c["L"]))
            print(nb, f"lam={lam:.4f} rho={raw[i].mean():.4f} sd={raw[i].std():.4f}", flush=True)
        res = {}
        for tag, emax in [("e10", 0.10), ("e07", 0.07), ("e15", 0.15)]:
            b, lcf, bfix = estimate(lams, raw.mean(1), c["lam_c"], emax)
            bs = []
            for _ in range(a.B):
                idx = rng.integers(0, a.reps, (len(lams), a.reps))
                rb = np.take_along_axis(raw, idx, 1).mean(1)
                bs.append(estimate(lams, rb, c["lam_c"], emax)[:2] + (estimate(lams, rb, c["lam_c"], emax)[2],))
            bs = np.array(bs)
            res[tag] = (b, lcf, bfix, *np.nanpercentile(bs[:, 0], [2.5, 97.5]), *np.nanpercentile(bs[:, 1], [2.5, 97.5]))
        b, lcf, bfix, blo, bhi, llo, lhi = res["e10"]
        row = dict(nbhd=nb, beta=b, beta_lo=blo, beta_hi=bhi, lam_c_dense=lcf, lc_lo=llo, lc_hi=lhi, lam_delta=c["lam_c"],
                   beta_fixed_lc=bfix, beta_e07=res["e07"][0], beta_e15=res["e15"][0], beta_DP=BETA_DP[dim],
                   max_drift=drift, reps=a.reps, L=c["L"], T=c["T"])
        print(row, flush=True)
        pd.DataFrame([row]).to_csv(f"data/dense_{nb}_summary.csv", index=False)
        fig, ax = plt.subplots(figsize=(4.5, 4))
        ax.errorbar(lams - lcf, raw.mean(1), raw.std(1), fmt="o")
        xs = np.linspace((lams - lcf).min(), (lams - lcf).max(), 20)
        ref = raw.mean(1)[2] / (lams[2] - lcf) ** BETA_DP[dim]
        ax.plot(xs, ref * xs ** BETA_DP[dim], "k:", label=f"DP slope {BETA_DP[dim]}")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("$\\lambda-\\lambda_c$"); ax.set_ylabel("stationary density")
        ax.set_title(f"{nb}: $\\beta$={b:.3f}"); ax.legend(); fig.tight_layout(); fig.savefig(f"figs/beta_{nb}.pdf"); plt.close(fig)
    pd.DataFrame(rows).to_csv(f"data/dense_{'_'.join(a.nbhd)}.csv", index=False)


if __name__ == "__main__":
    main()
