r"""Fitting the modulus embedding curve: the fits behind tab:fit-emb-mod-cfg12, plus
legacy operand-window and axis-angle diagnostics not used in the current draft.

Model, for one run and one window:

    x_emb(t)  ~=  a0 + b t + sum_{q in S} [ A_q cos(2 pi q t / L) + B_q sin(2 pi q t / L) ]

with L = 43 on the modulus window (t = m - 37, m = 37..79) and L = 38 on the operand window
(t = the token index, tokens 0..37).  Each coefficient is a vector in R^128, estimated by least
squares.  The frequency set S is built greedily, one frequency at a time, each step taking the
frequency that lowers the sum of squared residuals most.

Three quantities, as defined in the draft:

  one step                  the mean of ||x_emb(m) - x_emb(m-1)|| over the adjacent pairs that
                            are both in the fit.  It is the unit of every distance below,
                            because the embedding scale is set by the optimisation and differs
                            between runs (0.061 to 0.079 here).
  distance to predicted     ||x_emb(m) - C(m)||, the distance from the embedding of modulus m to
  position                  the position the fitted curve C assigns to it.
  leave-one-out distance    remove one fitted modulus, refit the coefficients with the same
                            frequency set, measure the distance to predicted position, and take
                            the root mean square over the fitted moduli.

The number of frequencies is chosen to minimise that leave-one-out distance over
QGRID = 0,1,...,8,10,12,14.  The axial direction b is the one whose projection on the sample
points is exactly affine in t: with Q the orthonormal basis of {1, t} and M = (I - QQ') X,
every vector in ker M has that property, and the one taken is the closest to the least-squares
slopes g = X' (t - mean t) / sum (t - mean t)^2, i.e. the projection of g onto ker M.

Output: the LaTeX of tab:fit-emb-mod-cfg12, a plain-text echo of the same numbers, and the
legacy window/angle diagnostics.  Only the four runs that pass the quality bar are fitted.

    python scripts/tables_emb.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent          # draft/scripts
DRAFT = HERE.parent                             # draft
RUNS_DIR = DRAFT / "runs"

LO, HI, L_MOD, L_TOK = 37, 79, 43, 38
QGRID = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14]
HELD = [40, 47, 55, 64, 73]
# (config, seed, drop token 50 from the fit)
PASSED = [("Cfg1", 0, False), ("Cfg1", 1, False), ("Cfg2", 1, True), ("Cfg2", 2, True)]


# ---------------------------------------------------------------- the fitting machinery

def design(freqs, t, L):
    """Columns 1, t, cos(2 pi q t / L), sin(2 pi q t / L) for q in freqs."""
    cols = [np.ones_like(t, dtype=float), t]
    for q in freqs:
        cols.append(np.cos(2 * np.pi * q * t / L))
        cols.append(np.sin(2 * np.pi * q * t / L))
    return np.stack(cols, 1)


def solve(X, t, freqs, L):
    """Least-squares coefficients, shape (number of columns, 128)."""
    P = design(freqs, t, L)
    W, *_ = np.linalg.lstsq(P, X, rcond=None)
    return W


def pred(W, freqs, tt, L):
    return design(freqs, tt, L) @ W


def greedy(X, t, k, L):
    """k frequencies chosen one at a time, each the one that lowers the residual most."""
    chosen: list[int] = []
    while len(chosen) < k:
        best = (np.inf, None)
        for q in range(1, L // 2 + 1):
            if q in chosen:
                continue
            P = design(chosen + [q], t, L)
            W, *_ = np.linalg.lstsq(P, X, rcond=None)
            r = float(((X - P @ W) ** 2).sum())
            if r < best[0]:
                best = (r, q)
        if best[1] is None:
            break
        chosen.append(best[1])
    return chosen


def step_of(X, t):
    """One step: adjacent pairs both present in the fit, not all consecutive rows."""
    d = np.abs(np.diff(t) - 1.0) < 1e-9
    seg = np.linalg.norm(np.diff(X, axis=0), axis=1)
    return float(seg[d].mean()) if d.any() else float(seg.mean())


def loo(X, t, freqs, L):
    """Root-mean-square, over the fitted moduli, of the leave-one-out prediction error."""
    N = len(t)
    err = np.zeros(N)
    for j in range(N):
        keep = np.ones(N, dtype=bool)
        keep[j] = False
        W = solve(X[keep], t[keep], freqs, L)
        err[j] = np.linalg.norm(X[j] - pred(W, freqs, np.array([t[j]]), L)[0])
    return float(np.sqrt((err ** 2).mean()))


def axis(X, t):
    """(unit axial direction, its slope, its share of the variance, its length in t units)."""
    N = X.shape[0]
    tc = t - t.mean()
    Qb, _ = np.linalg.qr(np.stack([np.ones(N), tc], 1))
    M = X - Qb @ (Qb.T @ X)
    _, S, Vt = np.linalg.svd(M, full_matrices=True)
    rank = int((S > S[0] * 1e-10).sum())
    null = Vt[rank:]
    g = X.T @ (tc / (tc ** 2).sum())
    u = null.T @ (null @ g)
    n = float(np.linalg.norm(u))
    u = u / n if n > 1e-12 else g / (np.linalg.norm(g) + 1e-30)
    slope, a0 = np.polyfit(t, X @ u, 1)
    tot = float(((X - X.mean(0)) ** 2).sum())
    ax = a0 + slope * t
    share = float(((ax - ax.mean()) ** 2).sum()) / tot
    return u, float(slope), share


def load(run):
    blob = torch.load(RUNS_DIR / run / "ckpt.pt", map_location="cpu", weights_only=False)
    return blob["sd"]["tok_emb"].numpy().astype(np.float64), blob["meta"]


# ---------------------------------------------------------------- one fit

def fit_window(X, t, L):
    """Choose the number of frequencies by leave-one-out, then report the fit."""
    table = {}
    for k in QGRID:
        if 2 * k + 2 >= len(t) - 1:
            continue
        freqs = greedy(X, t, k, L)
        table[k] = (loo(X, t, freqs, L), freqs)
    Q = min(table, key=lambda k: table[k][0])
    freqs = table[Q][1]
    W = solve(X, t, freqs, L)
    step = step_of(X, t)
    ins = float(np.sqrt(((pred(W, freqs, t, L) - X) ** 2).sum(1).mean()))
    u, slope, share = axis(X, t)
    # share of the zero mode: the energy of the mean vector against the total energy of the sample
    n = X.shape[0]
    dc = float(n * (X.mean(0) ** 2).sum() / (X ** 2).sum())
    return dict(N=len(t), Q=Q, freqs=freqs, W=W, L=L, step=step, ins=ins / step,
                loo=table[Q][0] / step, share=share, dc=dc,
                axis_len=abs(slope) * (L - 1) / step, u=u, X=X, t=t)


def fit_moduli(cfg, seed, drop50):
    WE, meta = load(f"{cfg}_s{seed}")
    trained = sorted(int(m) for m in meta["trained"])
    pts = [m for m in trained if not (drop50 and m == 50)]
    X = np.stack([WE[m] for m in pts])
    t = np.array([m - LO for m in pts], dtype=float)
    out = fit_window(X, t, L_MOD)
    out.update(cfg=cfg, seed=seed, WE=WE, pts=pts, drop50=drop50)

    # the five withheld moduli, and token 50 for the Cfg2 runs
    def at(m):
        return float(np.linalg.norm(
            WE[m] - pred(out["W"], out["freqs"], np.array([float(m - LO)]), L_MOD)[0])) / out["step"]

    out["held"] = {m: at(m) for m in HELD}
    out["held_mean"] = float(np.mean(list(out["held"].values())))
    out["token50"] = at(50) if drop50 else None
    return out


# ---------------------------------------------------------------- the tables

def table_fit_quality(fits, include_50):
    """Table 1 (Cfg1) and table 2 (Cfg2): quality of the fit, DC, and the withheld moduli."""
    ncol = 12 if include_50 else 11
    rows = []
    for f in fits:
        cells = [f"{f['cfg']}\\_s{f['seed']}", f"${f['Q']}$", f"${f['dc']:.3f}$",
                 f"${f['ins']:.2f}$", f"${f['loo']:.2f}$"]
        cells += [f"${f['held'][m]:.2f}$" for m in HELD]
        cells += [f"${f['held_mean']:.2f}$"]
        if include_50:
            cells += [f"${f['token50']:.2f}$"]
        rows.append(" & ".join(cells) + r" \\")

    head1 = (" & & & & & \\multicolumn{5}{c}{distance to predicted position} & "
             + ("& \\\\" if include_50 else "\\\\"))
    head2 = ("run & \\# frequencies & DC & in-sample & leave-one-out & $m{=}40$ & $47$ & $55$ & "
             "$64$ & $73$ & mean" + (" & token $50$" if include_50 else "") + r" \\")
    return "\n".join([
        r"\begin{center}",
        r"\small",
        r"\setlength{\tabcolsep}{5pt}",
        r"\begin{tabular}{@{}l" + "r" * (ncol - 1) + r"@{}}",
        r"\toprule",
        head1,
        r"\cmidrule(lr){6-10}",
        head2,
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{center}",
    ])


def table_windows(fits):
    """Table 3: the operand window [0,37] against the modulus window [37,79]."""
    per = []
    for f in fits:
        WE = f["WE"]
        Xs = np.stack([WE[i] for i in range(0, L_TOK)])
        ts = np.arange(0, L_TOK, dtype=float)
        per.append((f, fit_window(Xs, ts, L_TOK), f))
    def row(label, fmt, key):
        cells = []
        for f, short, long in per:
            cells += [fmt(short[key]), fmt(long[key])]
        return f"{label} & " + " & ".join(cells) + r" \\"
    return per, "\n".join([
        r"\begin{center}",
        r"\small",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\begin{tabular}{@{}lrrrrrrrr@{}}",
        r"\toprule",
        r" & \multicolumn{2}{c}{Cfg1\_s0} & \multicolumn{2}{c}{Cfg1\_s1}"
        r" & \multicolumn{2}{c}{Cfg2\_s1} & \multicolumn{2}{c}{Cfg2\_s2} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
        r"quantity & $0$--$37$ & $37$--$79$ & $0$--$37$ & $37$--$79$"
        r" & $0$--$37$ & $37$--$79$ & $0$--$37$ & $37$--$79$ \\",
        r"\midrule",
        row("moduli fitted", lambda v: f"${int(v)}$", "N"),
        row("\\# frequencies", lambda v: f"${int(v)}$", "Q"),
        row("axis variance share", lambda v: f"${100 * v:.1f}\\%$", "share"),
        row("axis length (steps)", lambda v: f"${v:.1f}$", "axis_len"),
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{center}",
    ])


def table_angles(per):
    """Table 4, transposed: the angle between the axial directions of the two windows, one row."""
    cells, angs = [], []
    for f, short, long in per:
        a = float(np.degrees(np.arccos(min(1.0, abs(float(short["u"] @ long["u"]))))))
        angs.append(a)
        cells.append(f"${a:.1f}^\\circ$")
    m = float(np.mean(angs))
    nrun = len(per)
    return "\n".join([
        r"\begin{center}",
        r"\small",
        r"\setlength{\tabcolsep}{5pt}",
        r"\begin{tabular}{@{}l" + "r" * nrun + r"r@{}}",
        r"\toprule",
        " & ".join([""] + [f"{f['cfg']}\\_s{f['seed']}" for f, _, _ in per] + ["mean"]) + r" \\",
        r"\midrule",
        "angle between the two axes & " + " & ".join(cells) + f" & ${m:.1f}^\\circ$" + r" \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{center}",
    ])


def main() -> None:
    fits = [fit_moduli(*run) for run in PASSED]

    print("=" * 78)
    print("  plain numbers")
    print("=" * 78)
    print(f"  {'run':<10}{'#freq':>6}{'in-smp':>8}{'LOO':>7}"
          + "".join(f"{m:>8}" for m in HELD) + f"{'mean':>8}{'tok50':>8}")
    for f in fits:
        print(f"  {f['cfg']}_s{f['seed']:<6}{f['Q']:>6}{f['ins']:>8.2f}{f['loo']:>7.2f}"
              + "".join(f"{f['held'][m]:>8.2f}" for m in HELD)
              + f"{f['held_mean']:>8.2f}"
              + (f"{f['token50']:>8.2f}" if f["token50"] else " " * 8))

    print()
    print("=" * 78)
    print("  table 1: Cfg1")
    print("=" * 78)
    print(table_fit_quality([f for f in fits if f["cfg"] == "Cfg1"], False))

    print()
    print("=" * 78)
    print("  table 2: Cfg2")
    print("=" * 78)
    print(table_fit_quality([f for f in fits if f["cfg"] == "Cfg2"], True))

    per, tex = table_windows(fits)
    print()
    print("=" * 78)
    print("  table 3: the operand window and the modulus window")
    print("=" * 78)
    for f, short, long in per:
        print(f"  {f['cfg']}_s{f['seed']}:  0-37 #{short['Q']} share {100 * short['share']:.1f}%"
              f" axis {short['axis_len']:.1f} | 37-79 #{long['Q']}"
              f" share {100 * long['share']:.1f}% axis {long['axis_len']:.1f}")
    print()
    print(tex)

    print()
    print("=" * 78)
    print("  table 4: angle between the two axial directions")
    print("=" * 78)
    print(table_angles(per))


if __name__ == "__main__":
    main()
