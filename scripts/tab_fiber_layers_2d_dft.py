r"""2D DFT of the fiber at several depths: is there a torus before the final circle?

For each modulus m, at the EQ position, extract the pre-activation (mlp_pre, before GELU),
the post-activation (mlp_post), the post-block residual, and the final residual; do the 2D DFT over
(a,b) and report the AC-energy share on the diagonal (p=q, circle) and on the axes (p=0|q=0, torus).

    python scripts/tab_fiber_layers_2d_dft.py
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


def diag_axial(Y):
    m = Y.shape[0]
    Xhat = np.fft.fft2(Y, axes=(0, 1))
    E = (np.abs(Xhat) ** 2).sum(2)
    E[0, 0] = 0.0
    total = E.sum()
    diag = float(sum(E[p, p] for p in range(m)) / total)
    axial = float((E[0, :].sum() + E[:, 0].sum()) / total)
    return diag, axial, float(1.0 - diag - axial)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="Cfg3_s0")
    ap.add_argument("--moduli", nargs="+", type=int, default=[40, 56, 79])
    a = ap.parse_args()

    blob = torch.load(HERE.parent / "runs" / a.run / "ckpt.pt", map_location="cpu", weights_only=False)
    net = model_mod.Transformer(model_mod.Config(**blob["cfg"])).to(DEV)
    net.load_state_dict(blob["sd"])
    net.eval()

    print("\n  2D DFT at several depths, %s  (diag=p=q circle, axial=p=0|q=0 torus)" % a.run)
    print("     m   |  mlp_pre (pre-GELU)        mlp_post         resid_block       resid_final")
    print("         |  diag   axial  rest   |  diag  axial  rest  |  diag  axial  rest |  diag  axial  rest")
    for m in a.moduli:
        aa, bb = np.meshgrid(np.arange(m), np.arange(m), indexing="ij")
        A, B = aa.ravel().astype(np.int64), bb.ravel().astype(np.int64)
        seq = torch.stack([torch.tensor(A, device=DEV), torch.tensor(B, device=DEV),
                           torch.full((len(A),), m, device=DEV),
                           torch.full((len(A),), EQU, device=DEV)], 1)
        keep = {}
        with torch.no_grad():
            net(seq, keep)

        def at(key):
            return keep[key][:, POS, :].double().cpu().numpy().reshape(m, m, -1)

        pre = diag_axial(at("mlp_pre"))
        post = diag_axial(at("mlp_post"))
        block = diag_axial(keep["resid_blocks"][0][:, POS, :].double().cpu().numpy().reshape(m, m, -1))
        final = diag_axial(at("resid_final"))

        print("    %3d   |  %.2f  %.2f  %.2f  |  %.2f  %.2f  %.2f |  %.2f  %.2f  %.2f |  %.2f  %.2f  %.2f"
              % (m, pre[0], pre[1], pre[2], post[0], post[1], post[2],
                 block[0], block[1], block[2], final[0], final[1], final[2]))
    net.cpu()


if __name__ == "__main__":
    main()
