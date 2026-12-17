r"""Distance to the fitted embedding curve against wrap and no-wrap accuracy on the withheld moduli.

The claim to test: a withheld modulus's distance to the fitted embedding curve predicts its *wrap*
accuracy more strongly than its *no-wrap* accuracy; the no-wrap accuracy is near 100% everywhere and
its association with distance is weaker and less robust to the partial correlation.
This script recomputes both quantities from the checkpoints -- the distances come from the same
fit as \S\ref{subsec:embedding_curve}, the accuracies from the same full grid as table tab:heldout-wrap -- and prints
Pearson r with a permutation p-value, plus the partial correlation controlling for the modulus
value, plus the scatter figure.

    python scripts/tab_wrap_distance_corr.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
import math

import numpy as np

HERE = Path(__file__).resolve().parent
DRAFT = HERE.parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".mplcache"))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import tables_emb as hf          # noqa: E402
import tab_heldout_wrap as hw    # noqa: E402

RUNS = [("Cfg1", 0, False, "tab:red"),
        ("Cfg1", 1, False, "tab:blue"),
        ("Cfg2", 1, True, "tab:green"),
        ("Cfg2", 2, True, "tab:orange")]
OUT = DRAFT / "figures"


def pearson(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    xc, yc = x - x.mean(), y - y.mean()
    den = np.sqrt((xc ** 2).sum() * (yc ** 2).sum())
    return float((xc * yc).sum() / den) if den > 1e-12 else 0.0


def perm_p(r_obs, x, y, n=200_000, seed=0):
    """Two-sided permutation p-value for Pearson r."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, float)
    r_obs = abs(r_obs)
    cnt = 0
    for _ in range(n):
        if abs(pearson(x, rng.permutation(y))) >= r_obs:
            cnt += 1
    return cnt / n


def resid(x, z):
    """Residual of x after linear regression on z (for the partial correlation)."""
    x = np.asarray(x, float)
    z = np.asarray(z, float)
    A = np.stack([np.ones_like(z), z], 1)
    coef, *_ = np.linalg.lstsq(A, x, rcond=None)
    return x - A @ coef


def cluster_p(y, X, G=4, n=5):
    """Run-clustered two-sided p for the slope (first column of X).

    y holds G contiguous blocks of n cells (one block per run); X's first
    column is the predictor and the remaining columns are run dummies.
    Standard cluster-robust variance with the small-sample correction
    G/(G-1), referenced to a Student t with G-1 degrees of freedom
    (closed form for nu = 3).
    """
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ beta
    inv = np.linalg.inv(X.T @ X)
    meat = np.zeros((X.shape[1], X.shape[1]))
    for g in range(G):
        Xg = X[g * n:(g + 1) * n]
        eg = e[g * n:(g + 1) * n]
        s = Xg.T @ eg
        meat += np.outer(s, s)
    cov = inv @ meat @ inv * (G / (G - 1))
    se = np.sqrt(cov[0, 0])
    t = beta[0] / se
    a = abs(t)
    nu = G - 1
    p = 1.0 - (2.0 / math.pi) * (math.atan(a / math.sqrt(nu)) + math.sqrt(nu) * a / (a * a + nu))
    return p


def main() -> None:
    OUT.mkdir(exist_ok=True)
    dist, wrap, nowrap, mval, tag = [], [], [], [], []
    for cfg, seed, drop50, _ in RUNS:
        fit = hf.fit_moduli(cfg, seed, drop50)
        acc, _ = hw.measure(f"{cfg}_s{seed}")
        for m in hf.HELD:
            dist.append(fit["held"][m])
            wrap.append(100.0 * acc[m]["acc_w"])
            nowrap.append(100.0 * acc[m]["acc_n"])
            mval.append(m)
            tag.append(f"{cfg}_s{seed}")
    dist = np.array(dist)
    wrap = np.array(wrap)
    nowrap = np.array(nowrap)
    mval = np.array(mval)

    print("  the 20 (run, modulus) cells")
    print("     run        m    dist    wrap%   nowrap%")
    for i in range(len(dist)):
        print("    %-9s %3d  %5.2f  %6.2f  %6.2f" % (tag[i], mval[i], dist[i], wrap[i], nowrap[i]))

    r_w = pearson(dist, wrap)
    p_w = perm_p(r_w, dist, wrap)
    r_n = pearson(dist, nowrap)
    p_n = perm_p(r_n, dist, nowrap)
    rp_w = pearson(resid(dist, mval), resid(wrap, mval))
    pp_w = perm_p(rp_w, resid(dist, mval), resid(wrap, mval))
    rp_n = pearson(resid(dist, mval), resid(nowrap, mval))
    pp_n = perm_p(rp_n, resid(dist, mval), resid(nowrap, mval))

    # run-clustered p (cluster-robust with run fixed effects, 4 clusters)
    def dummies():
        return [(np.repeat(np.arange(4), 5) == g).astype(float) for g in range(1, 4)]

    Xw = np.column_stack([dist, np.ones(20)] + dummies())
    Xwp = np.column_stack([dist, mval, np.ones(20)] + dummies())
    p_cl_w = cluster_p(wrap, Xw)
    p_cl_wp = cluster_p(wrap, Xwp)
    p_cl_n = cluster_p(nowrap, Xw)
    p_cl_np = cluster_p(nowrap, Xwp)

    print("\n  Pearson r (20 cells): cell-level permutation p, run-clustered p_cl")
    print("    distance vs wrap accuracy      r=%+.3f  p=%.4f  p_cl=%.4f" % (r_w, p_w, p_cl_w))
    print("    distance vs no-wrap accuracy   r=%+.3f  p=%.4f  p_cl=%.4f" % (r_n, p_n, p_cl_n))
    print("    partial, modulus held out      r=%+.3f  p=%.4f  p_cl=%.4f" % (rp_w, pp_w, p_cl_wp))
    print("    partial (no-wrap), m out       r=%+.3f  p=%.4f  p_cl=%.4f" % (rp_n, pp_n, p_cl_np))

    # per-run Pearson r (5 cells each)
    print("\n  per-run Pearson r (5 cells each)")
    print("     run        wrap r    no-wrap r")
    perrun = {}
    for cfg, seed, drop50, _ in RUNS:
        t = f"{cfg}_s{seed}"
        sel = [i for i, tt in enumerate(tag) if tt == t]
        rw = pearson(dist[sel], wrap[sel])
        rn = pearson(dist[sel], nowrap[sel])
        perrun[t] = (rw, rn)
        print("    %-9s  %+.3f   %+.3f" % (t, rw, rn))

    print("\n  LaTeX table")
    print(r"\begin{table}[htbp]")
    print(r"  \centering\small")
    print(r"  \setlength{\tabcolsep}{4pt}")
    print(r"  \begin{tabular}{@{}l rrrr rrrr@{}}")
    print(r"    \toprule")
    print(r"    & \multicolumn{4}{c}{per-run $r$ ($n{=}5$ cells)} & \multicolumn{4}{c}{pooled ($n{=}20$ cells)} \\")
    print(r"    \cmidrule(lr){2-5}\cmidrule(lr){6-9}")
    print(r"    & Cfg1\_s0 & Cfg1\_s1 & Cfg2\_s1 & Cfg2\_s2 & $r$ & $p_{\mathrm{cl}}$ & partial $r$ & $p_{\mathrm{cl}}$ \\")
    print(r"    \midrule")
    print(r"    distance vs wrap accuracy & $%+.2f$ & $%+.2f$ & $%+.2f$ & $%+.2f$ & $%.3f$ & $%.3f$ & $%.3f$ & $%.3f$ \\"
          % (perrun["Cfg1_s0"][0], perrun["Cfg1_s1"][0], perrun["Cfg2_s1"][0], perrun["Cfg2_s2"][0], r_w, p_cl_w, rp_w, p_cl_wp))
    print(r"    distance vs no-wrap accuracy & $%+.2f$ & $%+.2f$ & $%+.2f$ & $%+.2f$ & $%.3f$ & $%.3f$ & $%.3f$ & $%.3f$ \\"
          % (perrun["Cfg1_s0"][1], perrun["Cfg1_s1"][1], perrun["Cfg2_s1"][1], perrun["Cfg2_s2"][1], r_n, p_cl_n, rp_n, p_cl_np))
    print(r"    \bottomrule")
    print(r"  \end{tabular}")
    print(r"  \caption{Pearson $r$ between the distance of the withheld embedding to the fitted curve")
    print(r"    (in steps, from the fit of \S\ref{subsec:embedding_curve}) and the full-grid accuracy of")
    print(r"    Table~\ref{tab:heldout-wrap}, per run ($n{=}5$ cells each) and pooled over the $20$ cells;")
    print(r"    the $p_{\mathrm{cl}}$-value is run-clustered (a cluster-robust regression with run fixed")
    print(r"    effects, $4$ clusters); the $20$ cells are $4$ runs $\times$ the same $5$ moduli and are")
    print(r"    not independent, so the cell-level permutation $p$ overstates the evidence. The partial")
    print(r"    correlation partials out the modulus value. The negative wrap correlation is carried by")
    print(r"    three of the four runs, Cfg1\_s0 being the exception (weak positive $r$).}")
    print(r"  \label{tab:wrap-distance-corr}")
    print(r"\end{table}")

    # ---- figure: wrap and no-wrap accuracy against distance ---------------------
    fig, ax = plt.subplots(figsize=(6.0, 3.9))
    for cfg, seed, drop50, colour in RUNS:
        sel = [i for i, t in enumerate(tag) if t == f"{cfg}_s{seed}"]
        ax.scatter(dist[sel], wrap[sel], s=46, lw=1.2, edgecolor="white",
                   color=colour, alpha=0.9, zorder=3, label=f"{cfg}_s{seed}")
        ax.scatter(dist[sel], nowrap[sel], s=46, lw=1.2, edgecolor=colour,
                   facecolor="none", marker="s", zorder=4)
    ax.set_xlabel("distance to predicted position (steps)")
    ax.set_ylabel("accuracy on that modulus (%)")
    ax.set_ylim(-2, 103)
    ax.grid(alpha=0.3)
    h, l = ax.get_legend_handles_labels()
    h.append(plt.Line2D([], [], marker="o", ls="", ms=7, mfc="0.6", mec="white", mew=1.0))
    l.append("wrap pairs")
    h.append(plt.Line2D([], [], marker="s", ls="", ms=7, mfc="none", mec="0.35", mew=1.2))
    l.append("no-wrap pairs")
    ax.legend(h, l, fontsize=8, loc="lower left", ncol=2, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(OUT / "wrap_vs_distance.png", dpi=160)
    fig.savefig(OUT / "wrap_vs_distance.pdf")
    print("\n  written %s" % (OUT / "wrap_vs_distance.png"))


if __name__ == "__main__":
    main()
