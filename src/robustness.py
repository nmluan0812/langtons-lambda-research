"""Systematic uncertainty of the annealed coincidence test, and critical survival amplitude.
Variants: fitting window [T/8, T/16, T/32 .. T]; maximum time T or T/2; lambda grid at full or double spacing
(two offsets). Reports the range of lam_delta, lam_theta and Delta over all variants.
  python src/robustness.py"""
import glob
import numpy as np
import pandas as pd
from spread_analyze import DP, estimate, groups, load
from lambdaca import NBHD

rows = []
for nb in ["1d3", "1d5", "vn", "moore"]:
    df, cps = load(sorted(glob.glob(f"data/fine_{nb}_*.csv.gz")))
    for _, md, K, lams, data, T in groups(df[(df.model == "annealed")], cps):
        dp = DP[len(NBHD[nb][0])]
        res = []
        for tm in (1, 2):
            k = len([c for c in cps if c <= T / tm])
            d2 = [(d, N[:, :k]) for d, N in data]
            for w in (8, 16, 32):
                for sl in (slice(None), slice(0, None, 2), slice(1, None, 2)):
                    ls, dd = lams[sl], d2[sl]
                    e = estimate(ls, dd, T // tm, cps[:k], dp, wfrac=w)
                    if np.isfinite(e["dlam"]):
                        res.append((e["lam_delta"], e["lam_theta"], e["dlam"]))
        r = np.array(res)
        e0 = estimate(lams, data, T, cps, dp)
        PT = np.interp(e0["lam_delta"], lams, [(d > T).mean() for d, _ in data])
        rows.append(dict(nbhd=nb, variants=len(r), ld_min=r[:, 0].min(), ld_max=r[:, 0].max(), lt_min=r[:, 1].min(),
                         lt_max=r[:, 1].max(), d_min=r[:, 2].min(), d_max=r[:, 2].max(), Pc=PT, T=T))
        print(f"{nb:6s} variants={len(r):2d}  lam_delta in [{r[:,0].min():.4f},{r[:,0].max():.4f}]  "
              f"lam_theta in [{r[:,1].min():.4f},{r[:,1].max():.4f}]  Delta in [{r[:,2].min():+.4f},{r[:,2].max():+.4f}]  "
              f"P_c(T={T})={PT:.3f}")

pd.DataFrame(rows).to_csv("figs/robustness.csv", index=False)
