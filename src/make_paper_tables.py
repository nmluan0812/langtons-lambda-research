"""Build the LaTeX tables in paper/ from the summary CSVs and raw data (no hand-copied numbers). Run from the repo root."""
import re
import numpy as np
import pandas as pd
from spread_analyze import fmt

NB = {"1d3": ("1D, $r{=}1$", 3), "1d5": ("1D, $r{=}2$", 5), "vn": ("2D von Neumann", 5), "moore": ("2D Moore", 9)}
S = {k: pd.read_csv(f"figs/fine_{k}_summary.csv") for k in NB}
P = "paper/"
get = lambda nb, model: S[nb][S[nb].model == model].iloc[0]


STACK = {"tab_annealed.tex", "tab_hashed.tex", "tab_beta.tex"}  # wide tables: put each CI under its estimate


def sci(x):
    """1.54e-03 -> $1.54\\times10^{-3}$"""
    m, e = f"{x:.2e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def e4(x, sign=False):
    """A small difference in units of 1e-4 (the column header states the unit)."""
    v = round(float(x) * 1e4, 1) + 0.0
    return f"{v:+.1f}" if sign and v else f"{v:.1f}"


def diff(r):
    if not np.isfinite(r["dlam"]):
        return "--"
    return f"{e4(r['dlam'])} [{e4(r['dlam_lo'])}, {e4(r['dlam_hi'])}]"


def tab(path, header, body):
    if path in STACK:
        body = re.sub(r"(-?\d+\.\d+) (\[[^\]]*\])",
                      lambda m: f"\\begin{{tabular}}[t]{{@{{}}c@{{}}}}{m[1]} \\\\[-1pt] {{\\scriptsize {m[2]}}}\\end{{tabular}}", body)
        body = body.replace("\\\\\n", "\\\\[4pt]\n")
    with open(P + path, "w") as f:
        f.write(header + "\\midrule\n" + body + "\\bottomrule\n\\end{tabular}\n")


# Table: annealed coincidence test with systematic range
rob = pd.read_csv("figs/robustness.csv").set_index("nbhd")
body = "".join(f"{name} & {n} & {1 / n:.3f} & {fmt(get(nb, 'annealed'), 'lam_delta')} & {fmt(get(nb, 'annealed'), 'lam_theta')} & "
               f"{diff(get(nb, 'annealed'))} & [{e4(rob.loc[nb].d_min, True)}, {e4(rob.loc[nb].d_max, True)}] & {int(get(nb, 'annealed').trials)} & {int(get(nb, 'annealed')['T'])} \\\\\n"
               for nb, (name, n) in NB.items())
tab("tab_annealed.tex", "\\begin{tabular}{lcccccccr}\n\\toprule\nNeighbourhood & $N$ & $1/N$ & $\\lambda_\\delta$ & $\\lambda_\\theta$ & $\\lambda_\\theta-\\lambda_\\delta$ ($10^{-4}$) & range ($10^{-4}$) & trials & $T$ \\\\\n", body)

# Table: spatial exponent and collapse
sp = pd.read_csv("figs/spatial_summary.csv").set_index("nbhd")
body = "".join(f"{NB[nb][0]} & {r.zeta:.3f} [{r.zeta_lo:.3f}, {r.zeta_hi:.3f}] & {r.zeta_DP:.3f} & {r.nu:.2f} [{r.nu_lo:.2f}, {r.nu_hi:.2f}] & {r.nu_DP:.3f} \\\\\n"
               for nb, r in sp.iterrows())
tab("tab_spatial.tex", "\\begin{tabular}{lcccc}\n\\toprule\nNeighbourhood & $\\zeta$ & $\\zeta$ (DP) & $\\nu_\\parallel$ (collapse) & $\\nu_\\parallel$ (DP) \\\\\n", body)

# Table: hashed vs annealed
body = "".join(f"{name} & {fmt(get(nb, 'annealed'), 'lam_25')} & {fmt(get(nb, 'hash'), 'lam_25')} & {fmt(get(nb, 'hash'), 'lam_delta')} & "
               f"{fmt(get(nb, 'hash'), 'lam_theta')} & {diff(get(nb, 'hash'))} & {int(get(nb, 'hash').trials)} \\\\\n" for nb, (name, n) in NB.items())
tab("tab_hashed.tex", "\\begin{tabular}{lcccccc}\n\\toprule\n & \\multicolumn{2}{c}{$\\lambda_{25}$} & \\multicolumn{2}{c}{hashed, $K{=}4096$} & & \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\nNeighbourhood & annealed & hashed & $\\lambda_\\delta$ & $\\lambda_\\theta$ & $\\lambda_\\theta-\\lambda_\\delta$ ($10^{-4}$) & trials \\\\\n", body)


def kscan(summary, files, T, lams, header_lams, path):
    k = pd.read_csv(summary)
    raw = pd.concat([pd.read_csv(f) for f in files])
    k["o"] = k.K.replace(0, 10**9)
    body = ""
    for _, r in k.sort_values("o").iterrows():
        g = raw[(raw.model == r.model) & (raw.K == r.K)]
        ps = [(g[np.isclose(g.lam, l)].died > T).mean() for l in lams]
        body += f"{'annealed' if r.model == 'annealed' else int(r.K)} & {fmt(r, 'lam_25')} & " + " & ".join(f"{p:.3f}" for p in ps) + " \\\\\n"
    tab(path, "\\begin{tabular}{rcccc}\n\\toprule\n$K$ & $\\lambda_{25}$ & " + header_lams + " \\\\\n", body)


kscan("figs/kdep_1d3_summary.csv", [f"data/kdep_1d3_{x}.csv.gz" for x in "abc"], 1024, (0.30, 0.40, 0.50),
      "$P(T)$ at $\\lambda{=}0.30$ & $0.40$ & $0.50$", "tab_kdep.tex")
kscan("figs/kdep2_vn_summary.csv", [f"data/kdep2_vn_{x}.csv.gz" for x in "abcde"], 512, (0.17, 0.20, 0.23),
      "$P(T)$ at $\\lambda{=}0.17$ & $0.20$ & $0.23$", "tab_kdep_vn.tex")

# Table: K check (delta, theta, zeta; 1D and 2D)
d1 = pd.concat([pd.read_csv(f"data/kcheck_1d3_s{x}.csv") for x in (5, 6, 7)])
d2 = pd.concat([pd.read_csv(f"data/kcheck_vn_s{x}.csv") for x in (5, 6, 7)])
body = ""
for key, name in [("annealed", "annealed"), ("16777216", "$K=2^{24}$"), ("1048576", "$K=2^{20}$"), ("65535", "$K=65535$"), ("4096", "$K=4096$"), ("256", "$K=256$")]:
    a, b = d1[d1.model == key], d2[d2.model == key]
    c = lambda d, col, p=3: f"{d[col].mean():.{p}f} $\\pm$ {d[col].std():.{p}f}"
    body += f"{name} & " + " & ".join(c(a, k) for k in ("delta_eff", "theta_eff", "zeta_eff")) + " & " + " & ".join(c(b, k) for k in ("delta_eff", "theta_eff", "zeta_eff")) + " \\\\\n"
tab("tab_kcheck.tex", "\\begin{tabular}{lcccccc}\n\\toprule\n & \\multicolumn{3}{c}{1D, $r{=}1$, $\\lambda=0.54$} & \\multicolumn{3}{c}{2D von Neumann, $\\lambda=0.2725$} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\nModel & $\\delta_\\mathrm{eff}$ & $\\theta_\\mathrm{eff}$ & $\\zeta_\\mathrm{eff}$ & $\\delta_\\mathrm{eff}$ & $\\theta_\\mathrm{eff}$ & $\\zeta_\\mathrm{eff}$ \\\\\n", body)

# Table: structures (1D at two T; 2D at three lambda)
blocks = [("1D", "0.40", 300, "data/structures.csv"), ("1D", "0.40", 1000, "data/structures_T1000.csv"),
          ("2D vN", "0.15", 300, "data/structures_vn_l015.csv"), ("2D vN", "0.20", 300, "data/structures_vn_l020.csv"),
          ("2D vN", "0.25", 300, "data/structures_vn_l025.csv"),
          ("2D Moore", "0.12", 300, "data/structures_moore_l012.csv"), ("2D Moore", "0.14", 300, "data/structures_moore_l014.csv"),
          ("1D, large $K$", "0.40", 300, "data/structures_largeK.csv")]
body, first = "", True
for lab, lam, T, path in blocks:
    d = pd.read_csv(path)
    if "expanding" not in d:
        d["expanding"] = np.nan
    if not first:
        body += "\\midrule\n"
    first = False
    for _, r in d.iterrows():
        ae = int(r.other) + (0 if np.isnan(r["expanding"]) else int(r["expanding"]))
        ex = "--" if np.isnan(r["expanding"]) else str(int(r["expanding"]))
        body += f"{lab} & {lam} & {T} & {int(r.K)} & {int(r.trials)} & {int(r.survived)} & {int(r.fixed)} & {int(r.oscillator)} & {int(r.glider)} & {int(r.other)} & {ex} & {ae} \\\\\n"
tab("tab_struct.tex", "\\begin{tabular}{lrrrrrrrrrrr}\n\\toprule\nNbhd. & $\\lambda$ & $T$ & $K$ & seeds & survived & fixed & osc. & glider & other & expanding & union \\\\\n", body)

# Table: cap sensitivity
body = ""
for cap, path in [(500, "data/structures_vn_l020_cap500.csv"), (2000, "data/structures_vn_l020.csv"), (8000, "data/structures_vn_l020_cap8000.csv")]:
    d = pd.read_csv(path)
    for _, r in d[d.K.isin([4, 16])].iterrows():
        body += f"{cap} & {int(r.K)} & {int(r.survived)} & {int(r.other)} & {int(r["expanding"])} & {int(r.other) + int(r["expanding"])} \\\\\n"
    if cap != 8000:
        body += "\\midrule\n"
tab("tab_cap.tex", "\\begin{tabular}{rrrrrr}\n\\toprule\ncap & $K$ & survived & other & expanding & other$+$expanding \\\\\n", body)

# Table: mover test
m = pd.read_csv("data/mover_test.csv")
body = "".join(f"{int(r.K)} & {'--' if r.exact_n == 0 else str(int(r.exact_agree)) + '/' + str(int(r.exact_n))} & {sci(r.p_mover_mc)} & {sci(r.p_mover_model)} & {sci(r.p_survive)} & {100 * r.p_mover_mc / r.p_survive:.1f}\\% \\\\\n" for _, r in m.iterrows())
tab("tab_mover.tex", "\\begin{tabular}{rccccc}\n\\toprule\n$K$ & exact agreement & $P_\\mathrm{mover}$ (Monte Carlo) & $P_\\mathrm{mover}$ (model) & $P_\\mathrm{survive}$ & mover share \\\\\n", body)
# Table: order parameter
rows = []
for nb in ["1d3", "1d5", "vn", "moore"]:
    r = pd.read_csv(f"data/dense_{nb}_summary.csv").iloc[0]
    lo, hi = min(r.beta, r.beta_fixed_lc, r.beta_e07, r.beta_e15), max(r.beta, r.beta_fixed_lc, r.beta_e07, r.beta_e15)
    rows.append(f"{NB[nb][0]} & {r.beta:.3f} [{r.beta_lo:.3f}, {r.beta_hi:.3f}] & {lo:.3f}--{hi:.3f} & {r.beta_DP:.4f} & {r.lam_c_dense:.4f} [{r.lc_lo:.4f}, {r.lc_hi:.4f}] & {r.lam_delta:.4f} \\\\\n")
tab("tab_beta.tex", "\\begin{tabular}{lccccc}\n\\toprule\nNeighbourhood & $\\beta$ [95\\% CI] & range over fits & $\\beta$ (DP) & $\\lambda_c$ (dense) & $\\lambda_\\delta$ (spreading) \\\\\n", "".join(rows))

# Table: extrapolation of local exponents
ex = pd.read_csv("figs/extrapolation_summary.csv").set_index("nbhd")
body = "".join(f"{NB[nb][0]} & {r.delta_inf:.3f} [{r.d_lo:.3f}, {r.d_hi:.3f}] & {r.delta_DP:.4f} & {r.theta_inf:.3f} [{r.t_lo:.3f}, {r.t_hi:.3f}] & {r.theta_DP:.4f} \\\\\n" for nb, r in ex.iterrows())
tab("tab_extrap.tex", "\\begin{tabular}{lcccc}\n\\toprule\nNeighbourhood & $\\delta_\\infty$ & $\\delta$ (DP) & $\\theta_\\infty$ & $\\theta$ (DP) \\\\\n", body)

# Table: launch model
la = pd.read_csv("data/launch_test.csv")
body = "".join(f"{int(r.K)} & {r.launches_mean:.1f} & {sci(r.p_mover)} & {sci(r.p_pred)} & {sci(r.p_obs)} & {r.p_obs / r.p_pred:.1f} \\\\\n" for _, r in la.iterrows())
tab("tab_launch.tex", "\\begin{tabular}{rccccc}\n\\toprule\n$K$ & launches per seed & $P_\\mathrm{mover}$ & predicted survival & observed survival & observed / predicted \\\\\n", body)
print("tables written to", P)
