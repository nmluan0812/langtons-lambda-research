"""Plots + lambda_c(K) estimates, scaling-form fits, predictor comparison.
  python analyze.py results.csv --metric MI_space --outdir figs
Transient is censored at T for non-cycling rules, so MI_space is the default peak metric.
"""
import argparse, math, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lambdaca import NBHD


def lam_c(df, metric, rng, B=300):
    """Peak of mean metric over lam_rel, with 95% bootstrap CI over rules."""
    v = df.groupby(["lam_rel", "rule"])[metric].mean().unstack("rule")
    x, v = v.index.values, v.values
    peak = lambda m: x[np.nanargmax(np.nanmean(m, 1))]
    boots = [peak(v[:, rng.integers(0, v.shape[1], v.shape[1])]) for _ in range(B)]
    return (peak(v), *np.percentile(boots, [2.5, 97.5]))


def fit_forms(K, y):
    n, x = len(K), 1 - 1 / K
    b, a = np.polyfit(np.log(K), np.log(np.maximum(y, 1e-6)), 1)
    forms = {"const": (np.full(n, y.mean()), 1),
             "c*(1-1/K)": ((x * y).sum() / (x * x).sum() * x, 1),
             "a*K^b": (np.exp(a) * K**b, 2)}
    return {k: n * math.log(((y - p) ** 2).sum() / n + 1e-12) + 2 * kk for k, (p, kk) in forms.items()}


def nmi(x, c, bins=10):
    xb = pd.qcut(x, bins, duplicates="drop", labels=False)
    p = pd.crosstab(xb, c).values.astype(float)
    p /= p.sum()
    px, pc = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
    nz = p > 0
    hc = -(pc[pc > 0] * np.log(pc[pc > 0])).sum()
    return (p[nz] * np.log(p[nz] / (px @ pc)[nz])).sum() / hc if hc > 0 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--metric", default="MI_space")
    ap.add_argument("--outdir", default="figs")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    df, rng = pd.read_csv(a.csv), np.random.default_rng(0)
    for nb, d in df.groupby("nbhd"):
        Ks = sorted(d.K.unique())
        fig, axs = plt.subplots(2, 3, figsize=(15, 8))
        for ax, (m, t) in zip(axs.flat, [("transient", "mean transient (censored at T)"), ("MI_space", "spatial MI"),
                                         ("damage", "damage spreading"), ("activity", "activity"),
                                         ("H", "single-cell entropy")]):
            for K in Ks:
                s = d[d.K == K].groupby("lam_rel")[m].mean()
                ax.plot(s.index, s.values, marker="o", ms=3, label=f"K={K}")
            if m == "activity":  # mean-field map rho <- lam*(1-(1-rho)^N), largest K
                n, K, x = len(NBHD[nb]), Ks[-1], np.linspace(0, 1, 101)
                rho = np.full_like(x, 0.5)
                for _ in range(2000):
                    rho = x * (1 - 1 / K) * (1 - (1 - rho) ** n)
                ax.plot(x, rho, "k--", lw=1, label="mean field")
            ax.set_title(t); ax.set_xlabel("λ / (1-1/K)")
        axs[0, 0].legend(fontsize=7)
        rows = []
        for K in Ks:
            pk, lo, hi = lam_c(d[d.K == K], a.metric, rng)
            rows.append((K, pk, lo, hi))
        r = pd.DataFrame(rows, columns=["K", "lam_rel_c", "lo", "hi"])
        r["lam_c"] = r.lam_rel_c * (1 - 1 / r.K)
        ax = axs[1, 2]
        ax.errorbar(r.K, r.lam_rel_c, [r.lam_rel_c - r.lo, r.hi - r.lam_rel_c], marker="o", capsize=3)
        ax.set_xscale("log"); ax.set_title(f"λ_c (rel) from peak of {a.metric}"); ax.set_xlabel("K")
        fig.suptitle(nb); fig.tight_layout(); fig.savefig(f"{a.outdir}/{nb}.png", dpi=110)
        print(f"\n== {nb}: lambda_c from {a.metric} ==\n{r.round(3).to_string(index=False)}")
        if len(r) >= 3:
            print("scaling-form AIC (lower is better):",
                  {k: round(v, 2) for k, v in fit_forms(r.K.values.astype(float), r.lam_c.values).items()})
        print("predictor vs class label, normalised MI (pooled over K):",
              {p: round(nmi(d[p], d.cls), 3) for p in ["lam_meas", "lam_ent", "lam_rel", "damage"]})
        print("class fractions:", d.cls.value_counts(normalize=True).round(3).to_dict())


if __name__ == "__main__":
    main()
