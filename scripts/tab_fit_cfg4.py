r"""LaTeX table for Cfg4: the embedding-curve fit and the operand accuracy of the modulus-only tokens.

Same layout as tab:fit-emb-mod-cfg12.  The sample points of the fit are the 35 tokens
trained in both roles (37..79 excluding 45, 50, 55, 60, 65, 70, 75, 79), fitted over the window 37..79 with
L = 43.  The lower block gives the exact-match accuracy obtained when a modulus-only token is placed in an
operand slot, over all pairs with a = that token.

    python scripts/tab_fit_cfg4.py
"""
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import model as model_mod  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"

EQU, POS, LO, HI = 80, 3, 37, 79
MODULUS_ONLY = [45, 50, 55, 60, 65, 70, 75, 79]
MODS_ACC = MODULUS_ONLY[:-1]                     # 79 can never be an operand
QGRID = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
RUNS = ["Cfg4_s0", "Cfg4_s1", "Cfg4_s2"]


def design(f, t, L):
    cols = [np.ones_like(t, dtype=float), t]
    for q in f:
        cols += [np.cos(2 * np.pi * q * t / L), np.sin(2 * np.pi * q * t / L)]
    return np.stack(cols, 1)


def solve(X, t, f, L):
    W, *_ = np.linalg.lstsq(design(f, t, L), X, rcond=None)
    return W


def pred(W, f, tt, L):
    return design(f, np.atleast_1d(np.asarray(tt, dtype=float)), L) @ W


def greedy(X, t, k, L):
    ch = []
    while len(ch) < k:
        best = (np.inf, None)
        for q in range(1, L // 2 + 1):
            if q in ch:
                continue
            P = design(ch + [q], t, L)
            Wv, *_ = np.linalg.lstsq(P, X, rcond=None)
            r = float(((X - P @ Wv) ** 2).sum())
            if r < best[0]:
                best = (r, q)
        if best[1] is None:
            break
        ch.append(best[1])
    return ch


def loo(X, t, f, L):
    e = np.zeros(len(t))
    for j in range(len(t)):
        k = np.ones(len(t), dtype=bool)
        k[j] = False
        Wv = solve(X[k], t[k], f, L)
        e[j] = np.linalg.norm(X[j] - pred(Wv, f, t[j], L)[0])
    return float(np.sqrt((e ** 2).mean()))


@torch.no_grad()
def operand_acc(net, token):
    hit = tot = 0
    for m in range(max(LO, token + 1), HI + 1):
        b = np.arange(m)
        a = np.full(m, token)
        tok = torch.tensor(np.stack([a, b, np.full(m, m), np.full(m, EQU)], 1), device=DEV)
        pr = net(tok)[:, POS, :80].argmax(-1).cpu().numpy()
        hit += int((pr == (a + b) % m).sum())
        tot += m
    return (hit / tot) if tot else float("nan")


rows = []
for tag in RUNS:
    blob = torch.load(HERE.parent / "runs" / tag / "ckpt.pt", map_location="cpu", weights_only=False)
    E = blob["sd"]["tok_emb"].detach().double().numpy()
    samples = [t for t in range(LO, HI + 1) if t not in MODULUS_ONLY]
    L = HI - LO + 1
    X = E[samples]
    t = np.array([s - LO for s in samples], dtype=float)
    tab = {}
    for k in QGRID:
        if 2 * k + 2 >= len(t) - 1:
            continue
        f = greedy(X, t, k, L)
        tab[k] = (loo(X, t, f, L), f)
    Q = min(tab, key=lambda k: tab[k][0])
    f = tab[Q][1]
    W = solve(X, t, f, L)
    step = float(np.linalg.norm(np.diff(pred(W, f, np.arange(0, L), L), axis=0), axis=1).mean())
    ins = float(np.sqrt(((X - pred(W, f, t, L)) ** 2).sum(1).mean())) / step
    dc = float((X.mean(0) ** 2).sum() * len(X) / (X ** 2).sum())
    d = [float(np.linalg.norm(E[v] - pred(W, f, v - LO, L)[0])) / step for v in MODULUS_ONLY]
    net = model_mod.Transformer(model_mod.Config(**blob["cfg"])).to(DEV)
    net.load_state_dict(blob["sd"])
    net.eval()
    acc = {v: operand_acc(net, v) for v in MODS_ACC}
    rows.append((tag, Q, dc, ins, tab[Q][0] / step, d, acc))

print(r"\begin{table}[htbp]")
print(r"\centering")
print(r"\footnotesize")
print(r"\setlength{\tabcolsep}{4pt}")
# ---- fit ----
print(r"\begin{tabular}{@{}lrrrr" + "r" * len(MODULUS_ONLY) + r"r@{}}")
print(r"\toprule")
print(r" & & & & & \multicolumn{%d}{c}{distance to predicted position} & \\"
      % len(MODULUS_ONLY))
print(r"\cmidrule(lr){6-%d}" % (5 + len(MODULUS_ONLY)))
print("run & \\# freq & DC & in-sample & LOO & "
      + " & ".join("$m{=}%d$" % v for v in MODULUS_ONLY) + r" & mean \\")
print(r"\midrule")
for tag, Q, dc, ins, lo, d, acc in rows:
    print("  %s & $%d$ & $%.3f$ & $%.2f$ & $%.2f$ & %s & $%.2f$ \\\\"
          % (tag.replace("_", r"\_"), Q, dc, ins, lo,
             " & ".join("$%.2f$" % x for x in d), float(np.mean(d))))
print(r"\bottomrule")
print(r"\end{tabular}")
print()
# ---- operand accuracy ----
print(r"\begin{tabular}{@{}l" + "r" * (len(MODS_ACC) + 1) + r"@{}}")
print(r"\toprule")
print(r" & \multicolumn{" + str(len(MODS_ACC)) + r"}{c}{accuracy as an operand (\%)} & \\")
print(r"\cmidrule(lr){2-" + str(1 + len(MODS_ACC)) + "}")
print("run & " + " & ".join("$m{=}%d$" % v for v in MODS_ACC) + r" & mean \\")
print(r"\midrule")
for tag, Q, dc, ins, lo, d, acc in rows:
    vals = [acc[v] for v in MODS_ACC]
    print("  %s & %s & $%.1f$ \\\\"
          % (tag.replace("_", r"\_"), " & ".join("$%.1f$" % (100 * x) for x in vals),
             100 * float(np.mean(vals))))
print(r"\bottomrule")
print(r"\end{tabular}")
print(r"\caption{Fitting results for the embedding curve of Cfg4, and the accuracy obtained when a token "
      r"trained only as a modulus is used in an operand slot. The sample points of the fit are the $35$ "
      r"tokens trained in both roles, that is $37$--$79$ without $45, 50, 55, 60, 65, 70, 75, 79$, fitted "
      r"over the window $37$--$79$ with $L=43$. \# freq $=|S|$ is the number of frequency indices used and "
      r"all distances are in units of one step; \emph{distance to predicted position} is the distance from a "
      r"modulus-only token's row to its position on the curve fitted without it. The lower block is the "
      r"exact-match accuracy over all pairs with the modulus-only token in the first operand slot, averaged "
      r"over the moduli in which that token is a legal operand; token $79$ is omitted there because no "
      r"modulus exceeds $79$, so it can never occupy an operand slot.}")
print(r"\label{tab:fit-emb-cfg4}")
print(r"\end{table}")


