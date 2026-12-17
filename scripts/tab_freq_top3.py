r"""LaTeX table of the three dominant frequencies of the a-curve at several moduli, Cfg3_s0.

For each modulus m the read-out vector x(a, b, m) is taken for a = 0..m-1 at fixed b, its spectrum over a is
computed, and the three largest lines are reported as a frequency index q, the normalized frequency q/m, and
the share of the AC energy.

    python scripts/tab_freq_top3.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import model as model_mod  # noqa: E402

EQU, POS = 80, 3


def lines(Y, L, k=3):
    A = np.fft.rfft(Y - Y.mean(0), axis=0)
    e = (np.abs(A) ** 2).sum(1)
    e[1:] *= 2.0
    if L % 2 == 0:
        e[-1] /= 2.0
    sh = e[1:] / e[1:].sum()
    order = np.argsort(-sh)[:k] + 1
    return [(int(q), q / L, float(sh[q - 1])) for q in order]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="Cfg3_s0")
    ap.add_argument("--b", type=int, default=18)
    ap.add_argument("--moduli", nargs="+", type=int,
                    default=[37, 40, 43, 48, 51, 56, 60, 64, 70, 73, 79])
    a = ap.parse_args()

    blob = torch.load(HERE.parent / "runs" / a.run / "ckpt.pt", map_location="cpu", weights_only=False)
    net = model_mod.Transformer(model_mod.Config(**blob["cfg"]))
    net.load_state_dict(blob["sd"])
    net.eval()

    rows = []
    for m in a.moduli:
        X = []
        with torch.no_grad():
            for k in range(m):
                keep = {}
                net(torch.tensor([[k, a.b, m, EQU]]), keep)
                X.append(keep["resid_final"][0, POS, :].double().numpy())
        rows.append((m, lines(np.stack(X), m, 3)))

    means = [float(np.mean([r[1][j][1] for r in rows])) for j in range(3)]

    print(r"\begin{table}[htbp]")
    print(r"\centering")
    print(r"\small")
    print(r"\setlength{\tabcolsep}{5pt}")
    print(r"\begin{tabular}{@{}r rrr rrr rrr@{}}")
    print(r"\toprule")
    print("& " + " & ".join(r"\multicolumn{3}{c}{%s}" % lab
                            for lab in ("first line", "second line", "third line")) + r" \\")
    print("".join(r"\cmidrule(lr){%d-%d}" % (2 + 3 * i, 4 + 3 * i) for i in range(3)))
    print(r"$m$ & " + " & ".join([r"$q$ & $q/m$ & share (\%)"] * 3) + r" \\")
    print(r"\midrule")
    for m, L in rows:
        cells = []
        for q, p, s in L:
            cells.append("%2d & %.4f & %5.1f" % (q, p, 100 * s))
        print("  %2d & " % m + " & ".join(cells) + r" \\")
    print(r"\midrule")
    print(r"mean & " + " & ".join([r"--- & %.4f & ---" % mu for mu in means]) + r" \\")
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\caption{The three dominant frequencies of the representation curve "
          r"$a\mapsto\vx(a,b,m)$ at fixed $b=%d$, %s, for several moduli. $q$ is the "
          r"frequency index of the curve of length $m$ and $q/m$ the normalized frequency, in "
          r"cycles per unit of the operand; both are reported because $q$ alone is not "
          r"comparable across moduli, while $q/m$ is. The shares are of the AC energy of the "
          r"curve. The bottom row gives the mean of $q/m$ over the moduli shown: the first line "
          r"stays at $%.3f$, close to $1/7$ and independent of $m$, so the winding is a fixed "
          r"fraction of the modulus rather than a fixed period.}" % (a.b, a.run.replace("_", r"\_"), means[0]))
    print(r"\label{tab:freq-top3-cfg3}")
    print(r"\end{table}")


if __name__ == "__main__":
    main()

