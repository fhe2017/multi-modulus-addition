r"""LaTeX table of the dominant frequencies of the embedding rows of Cfg3_s0.

Three windows of the token index are read as curves:
    all rows        0..79, L = 80
    operand only    0..36, L = 37     (these tokens are never a modulus, since moduli start at 37)
    also a modulus  37..79, L = 43
For each window the three largest lines are reported as q, the normalized frequency q/L and the share of the
AC energy, together with the DC share.

    python scripts/tab_embed_cfg3.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

WINDOWS = [("all rows", 0, 80, 80),
           ("operands only", 0, 37, 37),
           ("also a modulus", 37, 80, 43)]


def lines(Y, L, k=3):
    A = np.fft.rfft(Y - Y.mean(0), axis=0)
    e = (np.abs(A) ** 2).sum(1)
    e[1:] *= 2.0
    if L % 2 == 0:
        e[-1] /= 2.0
    dc = float((Y.mean(0) ** 2).sum() * len(Y) / (Y ** 2).sum())
    sh = e[1:] / e[1:].sum()
    order = np.argsort(-sh)[:k] + 1
    return [(int(q), q / L, float(sh[q - 1])) for q in order], dc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="Cfg3_s0")
    a = ap.parse_args()

    blob = torch.load(HERE.parent / "runs" / a.run / "ckpt.pt", map_location="cpu", weights_only=False)
    E = blob["sd"]["tok_emb"].detach().double().numpy()

    rows = []
    for name, lo, hi, L in WINDOWS:
        top, dc = lines(E[lo:hi], L, 4)
        rows.append((name, lo, hi - 1, L, top, dc))
    means = [float(np.mean([r[4][j][1] for r in rows])) for j in range(4)]

    print(r"\begin{table}[htbp]")
    print(r"\centering")
    print(r"\footnotesize")
    print(r"\setlength{\tabcolsep}{3pt}")
    print(r"\begin{tabular}{@{}l rrr rrr rrr rrr r@{}}")
    print(r"\toprule")
    print("& " + " & ".join(r"\multicolumn{3}{c}{%s}" % lab
                            for lab in ("first", "second", "third", "fourth"))
          + r" & \\")
    print("".join(r"\cmidrule(lr){%d-%d}" % (2 + 3 * i, 4 + 3 * i) for i in range(4)))
    print(r"window & " + r" & ".join([r"$q$ & $q/L$ & share (\%)"] * 4) + r" & DC \\")
    print(r"\midrule")
    for name, lo, hi, L, top, dc in rows:
        cells = " & ".join("%2d & %.4f & %5.1f" % (q, p, 100 * s) for q, p, s in top)
        print(r"  %s, $%d..%d$" % (name, lo, hi) + " & " + cells + " & %.3f \\\\" % dc)
    print(r"\midrule")
    print(r"  mean" + " & " + " & ".join(r"--- & %.4f & ---" % mu for mu in means) + r" & \\")
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\caption{The four dominant frequencies of the embedding rows of %s, read as "
          r"curves over the token index in three windows. $q$ is the frequency index of the "
          r"curve of length $L$ and $q/L$ the normalized frequency, in cycles per unit of the "
          r"token; $q$ alone is not comparable between windows, $q/L$ is. In this configuration "
          r"the rows $0..36$ are never a modulus, because moduli start at $37$, while the rows "
          r"$37..79$ serve both roles; the two windows are therefore the closest available "
          r"substitute for separating them, which the dedicated-modulus configuration does "
          r"exactly. The shares are of the AC energy and \emph{DC} is the share of the mean in "
          r"the total energy.}" % a.run.replace("_", r"\_"))
    print(r"\label{tab:embed-top4-cfg3}")
    print(r"\end{table}")


if __name__ == "__main__":
    main()



