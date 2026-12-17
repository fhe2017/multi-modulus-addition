r"""Normalized (theta = s/m, m) spectrum of the fiber class means.

For each modulus m we form the class means vx(s,m) along s = (a+b) mod m, resample
them onto a fixed grid theta_j = j/N in [0,1) (normalizing the changing domain of s),
and take the 1D DFT along theta.  The energy map E[m, xi] then shows directly where
the theta-frequency xi sits as m varies: the private mode should sit at xi = 1, and a
shared rate w should sit on the diagonal xi = w*m.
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
import model as model_mod  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
EQU, POS = 80, 3
MODULI = list(range(37, 80))
N = 64  # fixed theta-grid size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="Cfg3_s0")
    a = ap.parse_args()

    blob = torch.load(HERE.parent / "runs" / a.run / "ckpt.pt", map_location="cpu", weights_only=False)
    net = model_mod.Transformer(model_mod.Config(**blob["cfg"])).to(DEV)
    net.load_state_dict(blob["sd"])
    net.eval()

    theta_t = np.arange(N) / N
    E = np.zeros((len(MODULI), N))          # energy per (m-index, xi)
    top_xi = []
    for mi, m in enumerate(MODULI):
        aa, bb = np.meshgrid(np.arange(m), np.arange(m), indexing="ij")
        A, B = aa.ravel().astype(np.int64), bb.ravel().astype(np.int64)
        seq_tok = torch.stack([torch.tensor(A, device=DEV), torch.tensor(B, device=DEV),
                               torch.full((len(A),), m, device=DEV),
                               torch.full((len(A),), EQU, device=DEV)], 1)
        keep = {}
        with torch.no_grad():
            net(seq_tok, keep)
        X = keep["resid_final"][:, POS, :].double().cpu().numpy().reshape(m, m, -1)  # [a,b,d]

        # class means along s = (a+b) mod m
        sgrid = (aa + bb) % m
        means = np.zeros((m, X.shape[-1]))
        for s in range(m):
            means[s] = X[sgrid == s].mean(0)

        # resample theta_s = s/m  ->  theta_t = j/N  (linear interpolation per dim)
        theta_s = np.arange(m) / m
        grid = np.zeros((N, means.shape[1]))
        for d in range(means.shape[1]):
            grid[:, d] = np.interp(theta_t, theta_s, means[:, d])

        # center along theta, then 1D DFT over theta
        grid = grid - grid.mean(0, keepdims=True)
        Fm = np.fft.fft(grid, axis=0)                    # [N, d]
        em = (np.abs(Fm) ** 2).sum(1)                    # [N] energy per xi
        E[mi] = em
        top_xi.append(int(np.argsort(-em[1:N // 2 + 1])[0]) + 1)   # top nonzero xi (Hermitian-folded half)

    # report: per-modulus top theta-frequency vs w*m predictions
    print("\n  normalized (theta=s/m) spectrum, %s: top theta-frequency xi per modulus" % a.run)
    print("     m   top_xi   0.075m   0.15m    xi/m")
    for mi, m in enumerate(MODULI):
        print("    %3d    %3d     %5.2f   %5.2f    %.3f"
              % (m, top_xi[mi], 0.075 * m, 0.15 * m, top_xi[mi] / m))

    # global: where is the energy over (m, xi)?
    total = E.sum()
    order = np.dstack(np.unravel_index(np.argsort(-E.ravel()), E.shape))[0]
    print("\n  top (m, xi) cells (share of total energy):")
    for (mi, xi) in order[:12]:
        print("    m=%3d  xi=%2d  share=%.3f" % (MODULI[mi], xi, E[mi, xi] / total))
    net.cpu()


if __name__ == "__main__":
    main()
