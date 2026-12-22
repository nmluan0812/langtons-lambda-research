"""Analysis of per-trial spreading data from spread.py (one dataset = one T and one lambda grid).
  python spread_analyze.py data/fine_1d3_*.csv.gz --mode fine --prefix fine_1d3
  python spread_analyze.py data/kdep_1d3_*.csv.gz --mode kdep --prefix kdep_1d3
Estimators (95% CIs: bootstrap over trials, B=200):
  lam_25  lambda where late survival P(T) = 0.25. A finite-T point; at criticality P(T) ~ T^-delta
          is above 0.25, so lam_25 approaches lam_c from below.
  lam_delta  lambda where the effective survival exponent -dlnP/dlnt (t in [T/16, T]) equals the DP value
  lam_theta  lambda where the effective growth exponent dlnN/dlnt of the mean over all trials equals DP's
  dlam       lam_theta - lam_delta. If the process is DP, both exponents pass through their DP values at the
             same lambda, so dlam = 0 within error; a CI excluding 0 means the two exponents disagree.
"""
import argparse, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lambdaca import NBHD

DP = {1: (0.159464, 0.313686), 2: (0.4505, 0.2295)}  # delta, theta (Luebeck 2004; Hinrichsen 2000)


def load(files):
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    cps = sorted(int(c[1:]) for c in df.columns if c[0] == "N" and c[1:].isdigit())
    return df, cps


def groups(df, cps):
    T = cps[-1]
    for (nb, md, K), g in df.groupby(["nbhd", "model", "K"]):
        lams = np.sort(g.lam.unique())
        data = []
        for l in lams:
            gl = g[np.isclose(g.lam, l)]
            data.append((gl.died.values, gl[[f"N{c}" for c in cps]].values))
        yield nb, md, K, lams, data, T


def line(x, y):
    m = (y > 0) & np.isfinite(y)
    if m.sum() < 4:
        return np.nan, np.nan
    lx, ly = np.log(x[m]), np.log(y[m])
    b, a = np.polyfit(lx, ly, 1)
    return b, ((ly - a - b * lx) ** 2).mean()


def crossing(x, y, level):
    for i in range(len(x) - 1):
        if y[i] < level <= y[i + 1]:
            return x[i] + (x[i + 1] - x[i]) * (level - y[i]) / (y[i + 1] - y[i])
    return np.nan


def cross_any(x, y, level):
    for i in range(len(x) - 1):
        if np.isfinite(y[i]) and np.isfinite(y[i + 1]) and (y[i] - level) * (y[i + 1] - level) <= 0 and y[i] != y[i + 1]:
            return x[i] + (x[i + 1] - x[i]) * (level - y[i]) / (y[i + 1] - y[i])
    return np.nan


def estimate(lams, data, T, cps, dp, wfrac=16):
    ts = np.unique(np.geomspace(T / wfrac, T, 12).astype(int))
    win = np.array([c for c in cps if c >= T / wfrac])
    ci = [cps.index(c) for c in win]
    sP, sN, PT = [], [], []
    for died, N in data:
        P = (died[:, None] > ts).mean(0)
        b = line(ts, P)[0]
        sP.append(b)
        sN.append(line(win, N.mean(0)[ci])[0])
        PT.append((died > T).mean())
    sP, sN, PT = map(np.array, (sP, sN, PT))
    ld, lt = cross_any(lams, -sP, dp[0]), cross_any(lams, sN, dp[1])
    return dict(lam_25=crossing(lams, PT, 0.25), lam_delta=ld, lam_theta=lt, dlam=lt - ld)


def summarise(nb, md, K, lams, data, T, cps, rng, B=200):
    dp = DP[len(NBHD[nb][0])]
    est = estimate(lams, data, T, cps, dp)
    boots = []
    for _ in range(B):
        bd = []
        for died, N in data:
            i = rng.integers(0, len(died), len(died))
            bd.append((died[i], N[i]))
        boots.append(estimate(lams, bd, T, cps, dp))
    row = dict(nbhd=nb, model=md, K=K, T=T, trials=len(data[0][0]), **est)
    for k in est:
        v = np.array([b[k] for b in boots])
        lo, hi = np.nanpercentile(v, [2.5, 97.5]) if np.isfinite(v).sum() > 20 else (np.nan, np.nan)
        row[k + "_lo"], row[k + "_hi"] = lo, hi
    return row


def fmt(r, k, d=4):
    if not np.isfinite(r[k]):
        return "--"
    return f"{r[k]:.{d}f} [{r[k + '_lo']:.{d}f}, {r[k + '_hi']:.{d}f}]" if np.isfinite(r[k + "_lo"]) else f"{r[k]:.{d}f}"


def write_tex(tab, path, cols):
    names = dict(lam_25="$\\lambda_{25}$", lam_delta="$\\lambda_\\delta$", lam_theta="$\\lambda_\\theta$", dlam="$\\lambda_\\theta-\\lambda_\\delta$")
    with open(path, "w") as f:
        f.write("\\begin{tabular}{ll" + "c" * len(cols) + "}\n\\toprule\nNbhd. & Model & " +
                " & ".join(names[c] for c in cols) + " \\\\\n\\midrule\n")
        for _, r in tab.iterrows():
            model = "annealed" if r.model == "annealed" else f"hashed, $K={int(r.K)}$"
            f.write(f"{r.nbhd} & {model} & " + " & ".join(fmt(r, c) for c in cols) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")


def fig_fine(df, cps, tab, out):
    T, nbs = cps[-1], sorted(df.nbhd.unique())
    for nb in nbs:
        dim = len(NBHD[nb][0])
        d_dp, th_dp = DP[dim]
        models = [(m, K) for (m, K), _ in df[df.nbhd == nb].groupby(["model", "K"])]
        fig, axs = plt.subplots(2, len(models), figsize=(5 * len(models), 8), squeeze=False)
        for j, (md, K) in enumerate(models):
            g = df[(df.nbhd == nb) & (df.model == md) & (df.K == K)]
            r = tab[(tab.nbhd == nb) & (tab.model == md) & (tab.K == K)].iloc[0]
            ts = np.unique(np.geomspace(1, T, 40).astype(int))
            for lam in sorted(g.lam.unique()):
                gl = g[np.isclose(g.lam, lam)]
                best = np.isfinite(r.lam_delta) and abs(lam - r.lam_delta) == min(abs(g.lam.unique() - r.lam_delta))
                axs[0, j].loglog(ts, (gl.died.values[:, None] > ts).mean(0), lw=2.5 if best else 0.8,
                                 label=f"{lam:.4f}")
                axs[1, j].loglog(cps, gl[[f"N{c}" for c in cps]].values.mean(0), lw=2.5 if best else 0.8)
            t0 = np.array([T / 16, T])
            axs[0, j].loglog(t0, 0.6 * (t0 / t0[0]) ** -d_dp * (g.died.values[:, None] > T / 16).mean(), "k:", label="DP slope")
            axs[1, j].loglog(t0, 1.5 * (t0 / t0[0]) ** th_dp, "k:")
            axs[0, j].set_title(f"{nb} {md} K={K}: P(t)"); axs[1, j].set_title("mean N(t) over all trials")
            axs[0, j].set_ylim(1e-3, 1.1); axs[0, j].legend(fontsize=5)
        fig.tight_layout(); fig.savefig(f"{out}_{nb}.pdf")
        plt.close(fig)


def fig_kdep(df, cps, out):
    T = cps[-1]
    for nb, d in df.groupby("nbhd"):
        fig, axs = plt.subplots(1, 2, figsize=(11, 4))
        Ks = sorted(k for k in d[d.model == "hash"].K.unique())
        for K in Ks + [0]:
            g = d[(d.K == K) & (d.model == ("annealed" if K == 0 else "hash"))]
            s = g.groupby("lam").died.apply(lambda x: (x > T).mean())
            axs[0].plot(s.index, s.values, marker="o", ms=3, ls="--" if K == 0 else "-",
                        color="k" if K == 0 else None, label="annealed" if K == 0 else f"K={K}")
        axs[0].set_xlabel("$\\lambda$"); axs[0].set_ylabel(f"$P(T={T})$"); axs[0].legend(fontsize=7)
        for lam in sorted(d.lam.unique())[::5]:
            ys = [(d[(d.K == K) & (d.model == "hash") & np.isclose(d.lam, lam)].died > T).mean() for K in Ks]
            axs[1].loglog(Ks, np.maximum(ys, 1e-4), marker="o", label=f"$\\lambda$={lam:.2f}")
            an = (d[(d.model == "annealed") & np.isclose(d.lam, lam)].died > T).mean()
            axs[1].axhline(max(an, 1e-4), ls=":", lw=0.7, color="gray")
        axs[1].set_xlabel("K"); axs[1].set_ylabel(f"$P(T={T})$ (dotted: annealed)"); axs[1].legend(fontsize=7)
        fig.suptitle(nb); fig.tight_layout(); fig.savefig(f"{out}_{nb}.pdf"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--mode", choices=["fine", "kdep"], default="fine")
    ap.add_argument("--prefix", default="spread")
    ap.add_argument("--outdir", default="figs")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    df, cps = load(a.files)
    rng = np.random.default_rng(0)
    tab = pd.DataFrame([summarise(*g, cps, rng) for g in groups(df, cps)])
    tab["order"] = tab.K.replace(0, 10**9)
    tab = tab.sort_values(["nbhd", "order"]).drop(columns="order")
    tab.to_csv(f"{a.outdir}/{a.prefix}_summary.csv", index=False)
    cols = ["lam_25", "lam_delta", "lam_theta", "dlam"] if a.mode == "fine" else ["lam_25"]
    write_tex(tab, f"{a.outdir}/tab_{a.prefix}.tex", cols)
    (fig_fine if a.mode == "fine" else fig_kdep)(df, cps, *( [tab, f"{a.outdir}/{a.prefix}"] if a.mode == "fine" else [f"{a.outdir}/{a.prefix}"]))
    show = tab[["nbhd", "model", "K", "trials", "T"] + [c for c in tab.columns if c.split("_lo")[0].split("_hi")[0] in cols and not c.endswith(("_lo", "_hi"))]]
    print(show.round(4).to_string(index=False))
    for _, r in tab.iterrows():
        print(r.nbhd, r.model, r.K, {c: fmt(r, c) for c in cols})


if __name__ == "__main__":
    main()
