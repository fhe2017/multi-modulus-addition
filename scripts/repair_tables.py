r"""The two repair tables.

Table A. The five withheld moduli 40, 47, 55, 64, 73, for the four runs that pass the quality bar.
    The embedding curve is fitted on the trained moduli only (modulus 50 also excluded for the Cfg2 runs,
    where it was trained only as a modulus), the five withheld rows of tok_emb are replaced by the curve's
    prediction, and the accuracy on each withheld modulus is measured before and after.

Table B. Token 50 as an operand, for the two Cfg2 runs; in Cfg2 the pairs with a = 50 or b = 50 were
    removed from training, so that row was never trained in an operand slot.  The substitution is the same,
    the test set being the pairs with a = 50 or b = 50 on the trained moduli m > 50, and the control being
    the remaining pairs, which cannot be affected by the change.

Accuracies are percentages over all pairs of the modulus concerned.

    python scripts/repair_tables.py
"""
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import model as model_mod  # noqa: E402

EQU, POS = 80, 3
LO, HI, L = 37, 79, 43
HELD = [40, 47, 55, 64, 73]
PASSED = [("Cfg1", 0, False), ("Cfg1", 1, False), ("Cfg2", 1, True), ("Cfg2", 2, True)]
CFG2 = [("Cfg2", 1, True), ("Cfg2", 2, True)]
QGRID = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14]


# ---------------------------------------------------------------- fitting machinery
def design(freqs, t, Lp):
    cols = [np.ones_like(t, dtype=float), t]
    for q in freqs:
        cols.append(np.cos(2 * np.pi * q * t / Lp))
        cols.append(np.sin(2 * np.pi * q * t / Lp))
    return np.stack(cols, 1)


def solve(X, t, freqs, Lp):
    W, *_ = np.linalg.lstsq(design(freqs, t, Lp), X, rcond=None)
    return W


def pred(W, freqs, tt, Lp):
    return design(freqs, tt, Lp) @ W


def greedy(X, t, k, Lp):
    ch = []
    while len(ch) < k:
        best = (np.inf, None)
        for q in range(1, Lp // 2 + 1):
            if q in ch:
                continue
            P = design(ch + [q], t, Lp)
            W, *_ = np.linalg.lstsq(P, X, rcond=None)
            r = float(((X - P @ W) ** 2).sum())
            if r < best[0]:
                best = (r, q)
        if best[1] is None:
            break
        ch.append(best[1])
    return ch


def loo(X, t, freqs, Lp):
    N = len(t)
    e = np.zeros(N)
    for j in range(N):
        k = np.ones(N, dtype=bool)
        k[j] = False
        W = solve(X[k], t[k], freqs, Lp)
        e[j] = np.linalg.norm(X[j] - pred(W, freqs, np.array([t[j]]), Lp)[0])
    return float(np.sqrt((e ** 2).mean()))


def fit_curve(X, t):
    """Frequency set by leave-one-out over QGRID, then the coefficients."""
    tab = {}
    for k in QGRID:
        if 2 * k + 2 >= len(t) - 1:
            continue
        f = greedy(X, t, k, L)
        tab[k] = (loo(X, t, f, L), f)
    Q = min(tab, key=lambda k: tab[k][0])
    return Q, tab[Q][1], solve(X, t, tab[Q][1], L)


# ---------------------------------------------------------------- measurement
@torch.no_grad()
def acc_per(net, moduli, chunk=8192):
    out = {}
    for m in moduli:
        aa, bb = np.meshgrid(np.arange(m), np.arange(m), indexing="ij")
        aa, bb = aa.ravel(), bb.ravel()
        good = 0
        for s in range(0, len(aa), chunk):
            e = min(s + chunk, len(aa))
            tok = torch.tensor(np.stack([aa[s:e], bb[s:e], np.full(e - s, m),
                                         np.full(e - s, EQU)], 1))
            pr = net(tok)[:, POS, :80].argmax(-1).cpu().numpy()
            good += int((pr == (aa[s:e] + bb[s:e]) % m).sum())
        out[m] = 100.0 * good / len(aa)
    return out


@torch.no_grad()
def acc_split(net, moduli, chunk=8192):
    """Accuracy on the pairs with a = 50 or b = 50, and on the rest."""
    hit_t = n_t = hit_r = n_r = 0
    for m in moduli:
        aa, bb = np.meshgrid(np.arange(m), np.arange(m), indexing="ij")
        aa, bb = aa.ravel(), bb.ravel()
        for s in range(0, len(aa), chunk):
            e = min(s + chunk, len(aa))
            tok = torch.tensor(np.stack([aa[s:e], bb[s:e], np.full(e - s, m),
                                         np.full(e - s, EQU)], 1))
            pr = net(tok)[:, POS, :80].argmax(-1).cpu().numpy()
            ok = pr == (aa[s:e] + bb[s:e]) % m
            t50 = (aa[s:e] == 50) | (bb[s:e] == 50)
            hit_t += int(ok[t50].sum())
            n_t += int(t50.sum())
            hit_r += int(ok[~t50].sum())
            n_r += int((~t50).sum())
    return 100.0 * hit_t / n_t, 100.0 * hit_r / n_r


def load(cfg, seed):
    run = HERE.parent / "runs" / f"{cfg}_s{seed}"
    if not run.is_dir():
        run = HERE.parent / "runs_archive" / f"{cfg}_s{seed}"
    blob = torch.load(run / "ckpt.pt", map_location="cpu", weights_only=False)
    net = model_mod.Transformer(model_mod.Config(**blob["cfg"]))
    net.load_state_dict(blob["sd"])
    net.eval()
    return net, blob


# ---------------------------------------------------------------- the two tables
def table_a():
    rows = []
    for cfg, seed, drop50 in PASSED:
        net, blob = load(cfg, seed)
        WE = net.tok_emb.detach().double().numpy()
        trained = sorted(int(x) for x in blob["meta"]["trained"])
        pts = [m for m in trained if not (drop50 and m == 50)]
        X = np.stack([WE[m] for m in pts])
        t = np.array([m - LO for m in pts], dtype=float)
        _, freqs, W = fit_curve(X, t)
        P = pred(W, freqs, np.array([m - LO for m in HELD], dtype=float), L)
        before = acc_per(net, HELD)
        with torch.no_grad():
            net.tok_emb[HELD] = torch.tensor(P, dtype=net.tok_emb.dtype)
        after = acc_per(net, HELD)
        net.load_state_dict(blob["sd"])
        rows.append((f"{cfg}\\_s{seed}",
                     " & ".join(f"${before[m]:.1f}\\%$" for m in HELD),
                     " & ".join(f"${after[m]:.1f}\\%$" for m in HELD)))
    tex = [r"\begin{center}", r"\small", r"\setlength{\tabcolsep}{5pt}",
           r"\begin{tabular}{@{}ll rrrrr@{}}", r"\toprule",
           r"run & & $m{=}40$ & $47$ & $55$ & $64$ & $73$ \\", r"\midrule"]
    for i, (name, b, a) in enumerate(rows):
        if i:
            tex.append(r"\cmidrule(l){1-7}")
        tex.append(f"{name} & before & {b} \\\\")
        tex.append(f" & after & {a} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{center}"]
    return "\n".join(tex)


def table_b():
    rows = []
    for cfg, seed, drop50 in CFG2:
        net, blob = load(cfg, seed)
        WE = net.tok_emb.detach().double().numpy()
        trained = sorted(int(x) for x in blob["meta"]["trained"])
        pts = [m for m in trained if not (drop50 and m == 50)]
        X = np.stack([WE[m] for m in pts])
        t = np.array([m - LO for m in pts], dtype=float)
        _, freqs, W = fit_curve(X, t)
        p50 = pred(W, freqs, np.array([float(50 - LO)]), L)[0]
        mods = [m for m in trained if m > 50]
        b50, bref = acc_split(net, mods)
        with torch.no_grad():
            net.tok_emb[50] = torch.tensor(p50, dtype=net.tok_emb.dtype)
        a50, aref = acc_split(net, mods)
        net.load_state_dict(blob["sd"])
        rows.append(f"{cfg}\\_s{seed} & ${b50:.1f}\\%$ & ${a50:.1f}\\%$"
                    f" & ${bref:.1f}\\%$ & ${aref:.1f}\\%$ \\\\")
    return "\n".join([
        r"\begin{center}", r"\small", r"\setlength{\tabcolsep}{6pt}",
        r"\begin{tabular}{@{}l rr rr@{}}", r"\toprule",
        r"& \multicolumn{2}{c}{50 as an operand} & \multicolumn{2}{c}{other pairs} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"run & before & after & before & after \\", r"\midrule",
        *rows, r"\bottomrule", r"\end{tabular}", r"\end{center}",
    ])


def main():
    print("%% table A: the five withheld moduli")
    print(table_a())
    print("\n%% table B: token 50 as an operand")
    print(table_b())


if __name__ == "__main__":
    main()


