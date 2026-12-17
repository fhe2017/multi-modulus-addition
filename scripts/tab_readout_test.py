r"""Readout test (clean version): fit A(m), phi(m) from z_s and compare
A(m) e^{i phi(m)} to <u_hat_{q_0}, conj(c_omega(m))>.

The readout is z_s ~ A(m) cos(2 pi omega (s - s_0) + phi(m)), so its q_0-th DFT
coefficient is
    z_hat_{q_0} ~ (N/2) A(m) e^{i(phi(m) - 2 pi (p_m/m) s_0)}.
Multiplying by exp(+2 pi i p_m s_0 / m) and averaging over pairs gives
    B_m := mean_{s_0}[ z_hat_{q_0} exp(+2 pi i p_m s_0/m) ]  ~  (N/2) A(m) e^{i phi(m)}.
This should equal (1/2) <u_hat_{q_0}, conj(c_omega(m))>.  We report the complex
coherence of B_m with the projection P_m = <u_hat_{q_0}, conj(c_omega(m))> over m,
plus the (complex) ratio B_m / (P_m / 2), which should be constant.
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
N = 80
W = 0.15
Q0 = round(W * N)          # 12


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="Cfg3_s0")
    a = ap.parse_args()

    blob = torch.load(HERE.parent / "runs" / a.run / "ckpt.pt", map_location="cpu", weights_only=False)
    net = model_mod.Transformer(model_mod.Config(**blob["cfg"])).to(DEV)
    net.load_state_dict(blob["sd"])
    net.eval()

    U = net.value_unembedding(N).double().cpu().numpy()          # [80, d]
    u_hat = np.fft.fft(U, axis=0)[Q0]                            # [d] complex

    phase_s = np.exp(-2j * np.pi * Q0 * np.arange(N) / N)        # [80]

    Bs, Ps = [], []
    print("\n  m    |B_m|      |P_m|      ratio(|B|/(|P|/2))   arg(B/P)  phase-R2")
    for m in MODULI:
        aa, bb = np.meshgrid(np.arange(m), np.arange(m), indexing="ij")
        A, B = aa.ravel().astype(np.int64), bb.ravel().astype(np.int64)
        s0 = (A + B) % m
        seq_tok = torch.stack([torch.tensor(A, device=DEV), torch.tensor(B, device=DEV),
                               torch.full((len(A),), m, device=DEV),
                               torch.full((len(A),), EQU, device=DEV)], 1)
        keep = {}
        with torch.no_grad():
            logits = net(seq_tok, keep)
        z = logits[:, POS, :N].double().cpu().numpy()            # [B, 80]

        z_hat = (z * phase_s[None, :]).sum(1)                    # [B] complex
        p = round(W * m)
        tilted = z_hat * np.exp(+2j * np.pi * p * s0 / m)        # [B] complex
        B_m = tilted.mean()                                      # complex scalar

        X = keep["resid_final"][:, POS, :].double().cpu().numpy().reshape(m, m, -1)
        Xhat = np.fft.fft2(X, axes=(0, 1))
        c_w = 2.0 * Xhat[p, p, :] / (m * m)                      # [d] complex
        P_m = (u_hat * np.conj(c_w)).sum()                       # complex scalar

        Bs.append(B_m); Ps.append(P_m)
        R2 = float(np.abs(tilted.mean()) ** 2 / (np.abs(tilted) ** 2).mean())
        ratio = abs(B_m) / (abs(P_m) / 2) if abs(P_m) > 1e-12 else float("nan")
        arg = np.angle(B_m / (P_m / 2)) if abs(P_m) > 1e-12 else float("nan")
        print("  %3d   %.4f   %.4f   %.4f           %.3f     %.3f"
              % (m, abs(B_m), abs(P_m), ratio, arg, R2))

    Bs = np.array(Bs); Ps = np.array(Ps)
    coh = float(np.abs(np.sum(Bs * np.conj(Ps))) ** 2
                / ((np.abs(Bs) ** 2).sum() * (np.abs(Ps) ** 2).sum()))
    # complex ratio averaged with weights
    print("\n  complex coherence(B, P) over m = %.4f" % coh)
    net.cpu()


if __name__ == "__main__":
    main()
