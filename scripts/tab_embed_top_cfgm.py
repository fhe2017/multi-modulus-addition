r"""Top-k Fourier components of the CfgM embedding curves, transposed.

Rows are the ranks, columns are (run, curve) pairs; each cell shows the normalized frequency p = q/L and the
share of the AC energy.  The integer frequency index q is not shown, and no pooled "rest" row is emitted.

    python scripts/tab_embed_top_cfgm.py
    python scripts/tab_embed_top_cfgm.py --runs CfgM_s0 CfgM_s1 --top 4
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))


def shares(Y):
    """AC shares per frequency (DC excluded) and the DC share."""
    A = np.fft.rfft(Y - Y.mean(0), axis=0)
    e = (np.abs(A) ** 2).sum(1)
    L = Y.shape[0]
    e[1:] *= 2.0
    if L % 2 == 0:
        e[-1] /= 2.0
    e = e[1:]
    dc = float((Y.mean(0) ** 2).sum() * len(Y) / (Y ** 2).sum())
    return e / e.sum(), dc


def top(Y, L, k):
    sh, dc = shares(Y)
    order = np.argsort(-sh)[:k] + 1
    return [(float(q) / L, float(sh[q - 1])) for q in order], dc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["CfgM_s0", "CfgM_s1"])
    ap.add_argument("--top", type=int, default=4)
    a = ap.parse_args()

    curves = (("operand", 0, 79, 79), ("modulus", 81, 124, 43))
    data, dcs = {}, {}
    for r in a.runs:
        blob = torch.load(HERE.parent / "runs" / r / "ckpt.pt", map_location="cpu", weights_only=False)
        E = blob["sd"]["tok_emb"].detach().double().numpy()
        for name, lo, hi, L in curves:
            data[(r, name)], dcs[(r, name)] = top(E[lo:hi], L, a.top)

    groups = [(r, n) for r in a.runs for n, _, _, _ in curves]
    ng = len(groups)
    print(r"\begin{table}[htbp]")
    print(r"\centering")
    print(r"\small")
    print(r"\setlength{\tabcolsep}{5pt}")
    print(r"\begin{tabular}{@{}l" + " rr" * ng + r"@{}}")
    print(r"\toprule")
    lab = []
    for r, n in groups:
        lab.append(r"\multicolumn{2}{c}{%s, %s}" % (r.replace("_", r"\_"), n))
    print("& " + " & ".join(lab) + r" \\")
    print("".join(r"\cmidrule(lr){%d-%d}" % (2 + 2 * i, 3 + 2 * i) for i in range(ng)))
    print("rank & " + " & ".join([r"$p$ & share (\%)"] * ng) + r" \\")
    print(r"\midrule")
    for j in range(a.top):
        cells = []
        for g in groups:
            rows = data[g]
            cells.append("%.4f & %.2f" % (rows[j][0], 100 * rows[j][1])
                         if j < len(rows) else "--- & ---")
        print("  %d & " % (j + 1) + " & ".join(cells) + r" \\")
    print(r"\midrule[0.3pt]")
    print("  DC & " + " & ".join("%s & %.1f" % ("---", 100 * dcs[g]) for g in groups) + r" \\")
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\caption{The four largest Fourier components of the embedding curves of "
          r"\texttt{CfgM}, by share of the AC energy. The \emph{operand} curve is the rows "
          r"$0..78$ read as a function of the token index, of length $L=79$; the \emph{modulus} "
          r"curve is the dedicated modulus tokens $81..123$ read as a function of $m-37$, of "
          r"length $L=43$. $p=q/L$ is the normalized frequency in cycles per unit of the index, "
          r"the quantity comparable across the two lengths. The row \emph{DC} gives the share of "
          r"the mean in the total energy, a different denominator from the AC shares. "
          r"Seed $2$ is omitted: it reaches only $69\%$ on the training moduli and its curves "
          r"carry no dominant line.}")
    print(r"\label{tab:cfgm-embed-top-cfgm}")
    print(r"\end{table}")


if __name__ == "__main__":
    main()

