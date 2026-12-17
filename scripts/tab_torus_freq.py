r"""All a-curves and b-curves at a fixed modulus use the same dominant frequencies (the torus check).

For a fixed modulus m the representation x(a, b, m) over the m^2 pairs is a discretisation of the fiber
over m; if it is a Fourier embedding of a torus, the a-curves (a -> x(a,b,m), b fixed) and the b-curves
(b -> x(a,b,m), a fixed) should share one set of dominant frequencies, independent of which curve is
taken, and the two directions should agree.  This script computes, for each curve, the top k frequencies
of its spectrum (as in tab_freq_top3) and reports the most common set and the fraction of curves agreeing
with it, separately for the a- and b-directions, and whether the two modal sets coincide.

    python scripts/tab_torus_freq.py
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import model as model_mod  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
EQU, POS = 80, 3


def top_freqs(Y, k=3):
    """Top-k frequency indices (sorted) of the curve, as in tab_freq_top3."""
    A = np.fft.rfft(Y - Y.mean(0), axis=0)
    e = (np.abs(A) ** 2).sum(1)
    L = Y.shape[0]
    e[1:] *= 2.0
    if L % 2 == 0:
        e[-1] /= 2.0
    sh = e[1:] / e[1:].sum()
    order = np.argsort(-sh)[:k] + 1
    return tuple(sorted(int(q) for q in order))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="Cfg3_s0")
    ap.add_argument("--moduli", nargs="+", type=int, default=[40, 56, 79])
    ap.add_argument("--k", type=int, default=3)
    a = ap.parse_args()

    blob = torch.load(HERE.parent / "runs" / a.run / "ckpt.pt", map_location="cpu", weights_only=False)
    net = model_mod.Transformer(model_mod.Config(**blob["cfg"])).to(DEV)
    net.load_state_dict(blob["sd"])
    net.eval()

    print("\n  dominant-frequency sets of the a- and b-curves (%s, top %d)" % (a.run, a.k))
    print("     m    a: modal set (q)         agree   distinct   b: modal set (q)         agree   distinct   a=b")
    for m in a.moduli:
        aa, bb = np.meshgrid(np.arange(m), np.arange(m), indexing="ij")
        A, B = aa.ravel().astype(np.int64), bb.ravel().astype(np.int64)
        seq = torch.stack([torch.tensor(A, device=DEV), torch.tensor(B, device=DEV),
                           torch.full((len(A),), m, device=DEV),
                           torch.full((len(A),), EQU, device=DEV)], 1)
        keep = {}
        with torch.no_grad():
            net(seq, keep)
        X = keep["resid_final"][:, POS, :].double().cpu().numpy().reshape(m, m, -1)  # [a, b, d]

        a_sets = [top_freqs(X[:, b, :], a.k) for b in range(m)]
        b_sets = [top_freqs(X[a2, :, :], a.k) for a2 in range(m)]

        ca = Counter(a_sets)
        a_modal, a_count = ca.most_common(1)[0]
        cb = Counter(b_sets)
        b_modal, b_count = cb.most_common(1)[0]

        print("    %3d    %-20s  %.2f   %3d     %-20s  %.2f   %3d      %s"
              % (m, str(a_modal), a_count / m, len(ca),
                 str(b_modal), b_count / m, len(cb),
                 "yes" if a_modal == b_modal else "no"))
        print("           a: q/m = [%s]    b: q/m = [%s]"
              % (", ".join("%.4f" % (q / m) for q in a_modal),
                 ", ".join("%.4f" % (q / m) for q in b_modal)))
    net.cpu()


if __name__ == "__main__":
    main()
