r"""LaTeX table of the top frequencies of the unembedding curve of Cfg3_s0.

The unembedding U has N rows for the answer tokens 0..N-1, read as a curve over the answer index.  The four
largest lines are reported as q, the normalized frequency q/N, the share of the AC energy and the running
total, with the pooled remainder and the DC share below.

    python scripts/tab_unembed_cfg3.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="Cfg3_s0")
    ap.add_argument("--top", type=int, default=4)
    a = ap.parse_args()

    blob = torch.load(HERE.parent / "runs" / a.run / "ckpt.pt", map_location="cpu", weights_only=False)
    U = blob["sd"]["unembed"].detach().double().numpy()
    cfg = blob["cfg"]
    N = cfg.get("n_out") or cfg["vocab_size"]           # rows of the unembedding
    num = 80                                            # number tokens 0..79
    U = U[:num]                                         # the answer tokens, EQ excluded
    L = len(U)

    A = np.fft.rfft(U - U.mean(0), axis=0)
    e = (np.abs(A) ** 2).sum(1)
    e[1:-1] *= 2.0
    dc = float((U.mean(0) ** 2).sum() * len(U) / (U ** 2).sum())
    sh = e[1:] / e[1:].sum()
    order = np.argsort(-sh)[:a.top] + 1

    rows, run = [], 0.0
    for q in order:
        run += float(sh[q - 1])
        rows.append((int(q), q / L, float(sh[q - 1]), run))

    print(r"\begin{table}[htbp]")
    print(r"\centering")
    print(r"\small")
    print(r"\begin{tabular}{@{}r rrr r@{}}")
    print(r"\toprule")
    print(r"\multicolumn{5}{l}{%s, unembedding $U\in\R^{%d\times %d}$, $N=%d$, DC $=%.3f$} \\"
          % (a.run.replace("_", r"\_"), num, U.shape[1], L, dc))
    print(r"\cmidrule(lr){1-5}")
    print(r"rank & $q$ & $q/N$ & share (\%) & cumulative (\%) \\")
    print(r"\midrule")
    for j, (q, p, s, c) in enumerate(rows, 1):
        print(r"  %d & %2d & %.4f & %5.2f & %5.2f \\" % (j, q, p, 100 * s, 100 * c))
    print(r"\midrule")
    print(r"  & \multicolumn{2}{l}{remaining %d frequencies} & %5.2f & 100.00 \\"
          % (len(sh) - len(rows), 100 * (1.0 - run)))
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\caption{The %d largest Fourier components of the unembedding matrix of %s, by "
          r"share of the AC energy. The $N=%d$ answer tokens are read as a curve over the "
          r"answer index, of length $N$; $q$ is the frequency index and $q/N$ the normalized "
          r"frequency, in cycles per token. The row \emph{remaining} pools every frequency "
          r"outside the top %d, and the DC share of the mean, %.3f, is stated in the header. "
          r"Shares are of the AC energy and are not comparable with the DC share, which is a "
          r"share of the total energy.}"
          % (a.top, a.run.replace("_", r"\_"), L, a.top, dc))
    print(r"\label{tab:unembed-top4-cfg3}")
    print(r"\end{table}")


if __name__ == "__main__":
    main()

