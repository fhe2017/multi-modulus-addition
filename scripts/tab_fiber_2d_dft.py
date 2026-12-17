r"""2D DFT of the fiber (a,b) -> x(a,b,m): is it a circle (diagonal spectrum) or a torus (axial)?

If x(a,b,m) = h(a+b) (circle), its 2D DFT has support on the diagonal p=q:
    Xhat[p,q] = m hhat(p) delta_{p,q}.
If x(a,b,m) = g(a)+h(b) (separable torus), the support is on the axes:
    Xhat[p,q] = m ghat(p) delta_{q,0} + m hhat(q) delta_{p,0}.
So we report, per modulus, the AC-energy fraction on the diagonal (p=q), on the axes (p=0 or q=0),
and the rest (off-diagonal/off-axis), plus the top 2D modes.

    python scripts/tab_fiber_2d_dft.py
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="Cfg3_s0")
    ap.add_argument("--moduli", nargs="+", type=int, default=list(range(37, 80)))
    a = ap.parse_args()

    blob = torch.load(HERE.parent / "runs" / a.run / "ckpt.pt", map_location="cpu", weights_only=False)
    net = model_mod.Transformer(model_mod.Config(**blob["cfg"])).to(DEV)
    net.load_state_dict(blob["sd"])
    net.eval()

    print("\n  2D DFT of the fiber, %s" % a.run)
    print("     m    diag(p=q)  axial(p=0|q=0)  rest    top modes (p,q): share")
    diags, axials, rests = [], [], []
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

        Xhat = np.fft.fft2(X, axes=(0, 1))            # [m, m, d] complex
        E = (np.abs(Xhat) ** 2).sum(2)                # [m, m] energy per (p,q)
        E[0, 0] = 0.0
        total = E.sum()

        diag = float(sum(E[p, p] for p in range(m)) / total)
        axial = float((E[0, :].sum() + E[:, 0].sum()) / total)   # E[0,0]=0 so no double count
        rest = float(1.0 - diag - axial)

        # top modes: fold the Hermitian pair (p,q) ~ (m-p,m-q)
        top = []
        seen = set()
        for (p, q) in np.dstack(np.unravel_index(np.argsort(-E.ravel()), (m, m)))[0]:
            key = (min(p, (m - p) % m, q, (m - q) % m), max(p, (m - p) % m, q, (m - q) % m))
            key = (min(p, (-p) % m), min(q, (-q) % m))
            if key in seen:
                continue
            seen.add(key)
            top.append((p, q, float(E[p, q] / total)))
            if len(top) == 4:
                break

        print("    %3d      %.3f      %.3f          %.3f   %s"
              % (m, diag, axial, rest,
                 "  ".join("(%d,%d):%.3f" % (p, q, s) for p, q, s in top)))
        diags.append(diag)
        axials.append(axial)
        rests.append(rest)
    print("  summary: diag [%.3f, %.3f] mean %.3f | axial [%.3f, %.3f] | rest [%.3f, %.3f]"
          % (min(diags), max(diags), sum(diags) / len(diags),
             min(axials), max(axials), min(rests), max(rests)))
    net.cpu()


if __name__ == "__main__":
    main()
