r"""Top windowed frequencies of the unembedding, leakage vs direct.

For windows m=40,60,79 compute the top windowed frequencies via the leakage formula (from
the full-80 spectrum, eqn:windowleak), and measure the q=1 (private 1/m) share both ways:
leakage vs the direct windowed DFT, so the table can compare them.  Also report the mean
q=1 share over all 43 moduli, leakage vs direct.
"""
from __future__ import annotations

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
    return np.where(np.abs(nu) < 1e-12, 1.0 + 0j, out)


def folded_share(F, pp):
    """Folded AC share of frequency pp of the windowed DFT F (length m along axis 0)."""
    m = F.shape[0]
    e = (np.abs(F) ** 2).sum(1)
    ac = e[1:].sum()
    if pp == m - pp:                     # Nyquist (even m)
        return e[pp] / ac
    return (e[pp] + e[m - pp]) / ac


def leak_and_direct(m, U, Uhat, q):
    p = np.arange(m)
    nu = q[None, :] / N - p[:, None] / m
    D = dirichlet(nu, m)
    F_leak = (m / N) * (D @ Uhat)         # leakage [m, d]
    F_dir = np.fft.fft(U[:m], axis=0)     # direct  [m, d]
    return F_leak, F_dir


def main():
    blob = torch.load(HERE.parent / "runs" / "Cfg3_s0" / "ckpt.pt", map_location="cpu", weights_only=False)
    U = blob["sd"]["unembed"].detach().double().cpu().numpy()[:N]
    Uhat = np.fft.fft(U, axis=0)
    q = np.arange(N)

    print("\n  top windowed frequencies (leakage) and q=1 share (leakage vs direct):")
    for m in (40, 60, 79):
        F_leak, F_dir = leak_and_direct(m, U, Uhat, q)
        e = (np.abs(F_leak) ** 2).sum(1)
        ac = e[1:].sum()
        freq = {}
        for pp in range(1, m // 2 + 1):
            freq[pp] = folded_share(F_leak, pp)
        order = sorted(freq, key=lambda pp: -freq[pp])[:3]
        top = ", ".join("%d (%.3f)" % (pp, freq[pp]) for pp in order)
        print("    m=%2d : %s  |  q1 leak %.4f  direct %.4f"
              % (m, top, folded_share(F_leak, 1), folded_share(F_dir, 1)))

    leak_mean, dir_mean = [], []
    for m in MODULI:
        F_leak, F_dir = leak_and_direct(m, U, Uhat, q)
        leak_mean.append(folded_share(F_leak, 1))
        dir_mean.append(folded_share(F_dir, 1))
    leak_mean = np.array(leak_mean)
    dir_mean = np.array(dir_mean)
    print("    mean (37-79): q1 leak %.4f  direct %.4f  max diff %.2e"
          % (leak_mean.mean(), dir_mean.mean(),
             float(np.abs(leak_mean - dir_mean).max())))


if __name__ == "__main__":
    main()
