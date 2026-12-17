r"""Windowed spectrum of the unembedding from its full-80 spectrum, via the Dirichlet leak.

Exact identity:  U_s = (1/80) sum_q Uhat_q e^{2 pi i q s/80}, so the windowed DFT
    F_m[p] = sum_{s<m} U_s e^{-2 pi i p s/m}
           = (m/80) sum_q Uhat_q D_m(q/80 - p/m),    D_m(nu) = (1/m) sum_{s<m} e^{2 pi i nu s}.
We verify F_leak == F_direct, then compute the windowed q=1 share and the top windowed
frequencies purely from the full spectrum.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

N = 80
MODULI = list(range(37, 80))


def dirichlet(nu, m):
    nu = np.asarray(nu)
    with np.errstate(divide="ignore", invalid="ignore"):
        num = np.sin(np.pi * nu * m) * np.exp(1j * np.pi * nu * (m - 1))
        den = m * np.sin(np.pi * nu)
        out = num / den
    out = np.where(np.abs(nu) < 1e-12, 1.0 + 0j, out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="Cfg3_s0")
    a = ap.parse_args()
    blob = torch.load(HERE.parent / "runs" / a.run / "ckpt.pt", map_location="cpu", weights_only=False)
    U = blob["sd"]["unembed"].detach().double().cpu().numpy()[:N]   # [80, d]
    Uhat = np.fft.fft(U, axis=0)                                    # [80, d]

    q = np.arange(N)
    errs = []
    shares = []                                                      # q=1 share via leakage
    shares_dir = []                                                  # q=1 share via direct DFT
    for m in MODULI:
        F_direct = np.fft.fft(U[:m], axis=0)                        # [m, d]
        p = np.arange(m)
        nu = q[None, :] / N - p[:, None] / m                         # [m, 80]
        D = dirichlet(nu, m)                                        # [m, 80]
        F_leak = (m / N) * (D @ Uhat)                               # [m, d]
        errs.append(float(np.abs(F_leak - F_direct).max()))

        e = (np.abs(F_leak) ** 2).sum(1)
        shares.append(2.0 * e[1] / e[1:].sum())                      # leakage
        e_dir = (np.abs(F_direct) ** 2).sum(1)
        shares_dir.append(2.0 * e_dir[1] / e_dir[1:].sum())          # direct

    shares = np.array(shares)
    shares_dir = np.array(shares_dir)
    max_err = max(errs)
    print("\n  leakage formula vs direct windowed DFT:  max abs error = %.2e" % max_err)
    if max_err > 1e-10:
        raise SystemExit(f"Dirichlet leakage identity failed: max abs error {max_err:.2e}")
    print("  windowed q=1 share (mean over %d moduli):  leakage %.4f   direct %.4f   max diff %.2e"
          % (len(MODULI), shares.mean(), shares_dir.mean(),
             float(np.abs(shares - shares_dir).max())))

    # top windowed frequencies for a few windows, from the full spectrum only
    print("\n  top windowed frequencies (from full-80 spectrum):")
    for m in (40, 60, 79):
        p = np.arange(m)
        nu = q[None, :] / N - p[:, None] / m
        D = dirichlet(nu, m)
        F = (m / N) * (D @ Uhat)
        e = (np.abs(F) ** 2).sum(1)
        ac = e[1:].sum()
        freq = {}
        for pp in range(1, m // 2 + 1):                              # fold Hermitian pairs
            freq[pp] = e[pp] / ac if pp == m - pp else (e[pp] + e[m - pp]) / ac
        order = sorted(freq, key=lambda pp: -freq[pp])[:5]
        top = ", ".join("%d(%.3f)" % (pp, freq[pp]) for pp in order)
        print("    m=%2d : %s" % (m, top))


if __name__ == "__main__":
    main()
