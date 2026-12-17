r"""Continuous-frequency coefficient: evaluate the diagonal DFT at the continuous rate w
(not the integer bin round(w m)), then DFT along m.  This removes the rounding/detuning
factor and exposes A(m) e^{i phi(m)} directly (up to an O(1/m) negative-frequency leak).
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
J = np.arange(len(MODULI))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="Cfg3_s0")
    a = ap.parse_args()

    blob = torch.load(HERE.parent / "runs" / a.run / "ckpt.pt", map_location="cpu", weights_only=False)
    net = model_mod.Transformer(model_mod.Config(**blob["cfg"])).to(DEV)
    net.load_state_dict(blob["sd"])
    net.eval()

    for key, w in (("shared 0.15", 0.15), ("shared 0.075", 0.075)):
        seq = []
        for m in MODULI:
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
            means = np.zeros((m, X.shape[-1]), dtype=X.dtype)
            for s in range(m):
                means[s] = X[sgrid == s].mean(0)

            # continuous-frequency coefficient (analog of c_p - i s_p = (2/m) sum_s vx e^{-2pi i p s/m})
            hw = (2.0 / m) * (means * np.exp(-2j * np.pi * w * np.arange(m))[:, None]).sum(0)
            seq.append(hw)
        seq = np.array(seq)                                  # [43, d] complex

        # drift + raw complex DFT along m
        centered = seq - seq.mean(0)
        jc = J - J.mean()
        b = (jc[:, None] * centered).sum(0) / (jc ** 2).sum()
        drift = b[None, :] * jc[:, None]
        resid = centered - drift
        drift_share = float((np.abs(drift) ** 2).sum() / (np.abs(centered) ** 2).sum())
        F = np.fft.fft(resid, axis=0)
        energy = (np.abs(F) ** 2).sum(1)
        total = energy.sum()
        order = np.argsort(-energy)
        print("\n  %s continuous-w : drift share %.2f | top r (share):" % (key, drift_share))
        for r in order[:8]:
            print("      r=%2d  share=%.3f" % (r, energy[r] / total))
    net.cpu()


if __name__ == "__main__":
    main()
