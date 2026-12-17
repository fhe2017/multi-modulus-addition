r"""Angle between the a- and b-direction Fourier-coefficient families (torus check).

For fixed m and frequency p, the a-curve at fixed b has coefficient U[b] (varies with b) and the
b-curve at fixed a has coefficient V[a] (varies with a).  Since both families vary, the angle between
"the a-direction" and "the b-direction" is not a single pair.  We measure four robust quantities:

  * central a-b angle: angle between the top right singular vectors of the U-family and the V-family
    (the two "average" directions); 0 deg = same direction (circle), 90 deg = orthogonal (torus).
  * mean pairwise angle: average of angle(U[b], V[a]) over all (b, a).
  * a-spread / b-spread: mean angle of U[b] to the U central direction (resp. V[a] to V), i.e. how much
    each family deviates from a single complex line.
  * share of the top singular value of each family (1 = perfectly co-linear).

    python scripts/tab_torus_angle.py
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


def angle(u, v):
    num = np.abs(np.vdot(u, v))
    den = np.linalg.norm(u) * np.linalg.norm(v)
    if den < 1e-30:
        return np.nan
    return float(np.degrees(np.arccos(np.clip(num / den, 0.0, 1.0))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="Cfg3_s0")
    ap.add_argument("--moduli", nargs="+", type=int, default=[40, 56, 79])
    ap.add_argument("--p", type=int, default=1)
    a = ap.parse_args()

    blob = torch.load(HERE.parent / "runs" / a.run / "ckpt.pt", map_location="cpu", weights_only=False)
    net = model_mod.Transformer(model_mod.Config(**blob["cfg"])).to(DEV)
    net.load_state_dict(blob["sd"])
    net.eval()

    print("\n  a-/b-direction coefficient families at frequency p=%d, %s" % (a.p, a.run))
    print("     m    central a-b   mean pairwise   matched(V[a],U[m-a])   a-spread   b-spread   U top-share")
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

        U = np.fft.fft(X, axis=0)[a.p]      # [b=m, d]  a-coefficients per b
        V = np.fft.fft(X, axis=1)[:, a.p]   # [a=m, d]  b-coefficients per a

        # central directions (top right singular vectors)
        _, su, Uvh = np.linalg.svd(U, full_matrices=False)
        _, sv, Vvh = np.linalg.svd(V, full_matrices=False)
        u_cent, v_cent = Uvh[0], Vvh[0]
        u_frac = float((su[0] ** 2) / (su ** 2).sum())
        v_frac = float((sv[0] ** 2) / (sv ** 2).sum())

        ab_cent = angle(u_cent, v_cent)

        Un = np.linalg.norm(U, axis=1)
        Vn = np.linalg.norm(V, axis=1)
        G = np.abs(U @ V.conj().T) / (Un[:, None] * Vn[None, :])
        ab_mean = float(np.degrees(np.arccos(np.clip(G, 0.0, 1.0))).mean())

        matched = float(np.mean([angle(V[a2], U[(m - a2) % m]) for a2 in range(m)]))

        cos_a = np.abs(U @ u_cent.conj()) / (Un * np.linalg.norm(u_cent))
        a_spread = float(np.degrees(np.arccos(np.clip(cos_a, 0.0, 1.0))).mean())
        cos_b = np.abs(V @ v_cent.conj()) / (Vn * np.linalg.norm(v_cent))
        b_spread = float(np.degrees(np.arccos(np.clip(cos_b, 0.0, 1.0))).mean())

        print("    %3d       %5.1f         %5.1f            %5.1f              %5.1f     %5.1f       %.3f"
              % (m, ab_cent, ab_mean, matched, a_spread, b_spread, u_frac))
    net.cpu()


if __name__ == "__main__":
    main()
