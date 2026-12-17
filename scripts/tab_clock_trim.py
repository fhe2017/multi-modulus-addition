r"""Accuracy of the "trimmed" clock: keep only the top-k fixed modes in the leakage formula.

The full pullback is
    iota_m^*F(t) = sum_{p=1}^{floor(m/2)} [ vc_p(m) cos(2 pi p t/m) + vs_p(m) sin(2 pi p t/m) ],
    vc_p(m) - i vs_p(m) = sum_{q=1}^{39} (bar c_q - i bar s_q) D_m(q/N - p/m).
Trimming means restricting the sum over q to the top-k fixed modes (by energy of bar c_q, bar s_q),
then reading the resulting clock at the RAW sum a+b through U.  We report accuracy vs k, together
with the energy share of the kept modes in the fixed clock.
"""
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
T = N - 1


def dirichlet(m, nu):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.abs(nu) < 1e-12, 1.0,
                        (np.sin(np.pi * nu * m) / (m * np.sin(np.pi * nu)))
                        * np.exp(1j * np.pi * nu * (m - 1)))


def leakage_clock(bar, m, d, qs):
    """Pullback reconstructed from the fixed modes qs, evaluated at raw sums t=0..2(m-1)."""
    ts = np.arange(2 * m - 1)
    recon = np.zeros((len(ts), d), dtype=np.float64)
    for p in range(1, m // 2 + 1):
        ap = np.zeros(d, dtype=np.complex128)
        for q in qs:
            ap += bar[q] * dirichlet(m, q / N - p / m)
        vc = np.real(ap); vs = -np.imag(ap)
        recon += np.outer(np.cos(2 * np.pi * p * ts / m), vc) \
            + np.outer(np.sin(2 * np.pi * p * ts / m), vs)
    return recon


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="Cfg3_s0")
    a = ap.parse_args()
    blob = torch.load(HERE.parent / "runs" / a.run / "ckpt.pt", map_location="cpu", weights_only=False)
    net = model_mod.Transformer(model_mod.Config(**blob["cfg"])).to(DEV)
    net.load_state_dict(blob["sd"]); net.eval()
    U = net.value_unembedding(N).double().cpu().numpy()

    # raw mean F (paper: Ftilde), then centered clock FAC (paper: F) and its coefficients
    H = {}
    for m in MODULI:
        aa, bb = np.meshgrid(np.arange(m), np.arange(m), indexing="ij")
        A, B = aa.ravel().astype(np.int64), bb.ravel().astype(np.int64)
        seq = torch.stack([torch.tensor(A, device=DEV), torch.tensor(B, device=DEV),
                           torch.full((len(A),), m, device=DEV),
                           torch.full((len(A),), EQU, device=DEV)], 1)
        keep = {}
        with torch.no_grad():
            net(seq, keep)
        X = keep["resid_final"][:, POS, :].double().cpu().numpy().reshape(m, m, -1)
        sgrid = (aa + bb) % m
        means = np.zeros((m, X.shape[-1]), dtype=X.dtype)
        for s in range(m):
            means[s] = X[sgrid == s].mean(0)
        H[m] = means

    d = H[MODULI[0]].shape[-1]
    F = np.zeros((T, d), dtype=np.float64)
    for t in range(T):
        F[t] = np.mean([H[m][t] for m in MODULI if m > t], axis=0)
    FAC = F - F.mean(0)[None, :]
    tt = np.arange(T)
    bar = {}
    for q in range(1, 40):
        bar[q] = (2.0 / T) * (FAC * np.exp(-2j * np.pi * q * tt / N)[:, None]).sum(0)

    # sort modes by energy |bar_q|^2
    energy = {q: float((np.abs(bar[q]) ** 2).sum()) for q in range(1, 40)}
    order = sorted(range(1, 40), key=lambda q: -energy[q])
    total = sum(energy.values())

    # forward pass once per modulus for the answer labels
    zs = {}
    for m in MODULI:
        aa, bb = np.meshgrid(np.arange(m), np.arange(m), indexing="ij")
        A, B = aa.ravel().astype(np.int64), bb.ravel().astype(np.int64)
        seq = torch.stack([torch.tensor(A, device=DEV), torch.tensor(B, device=DEV),
                           torch.full((len(A),), m, device=DEV),
                           torch.full((len(A),), EQU, device=DEV)], 1)
        with torch.no_grad():
            logits = net(seq)
        zs[m] = (A, B, logits[:, POS, :N].double().cpu().numpy())

    ks = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 39]
    print("\n  trimmed-clock accuracy vs # top fixed modes kept (%s, mean over 43 moduli)" % a.run)
    print("    %3s  %-18s  %6s   %8s" % ("k", "top modes", "energy", "accuracy"))
    for k in ks:
        qs = order[:k]
        share = sum(energy[q] for q in qs) / total
        corr = 0
        tot = 0
        for m in MODULI:
            A, B, z = zs[m]
            recon = leakage_clock(bar, m, d, qs)
            t = A + B
            corr += int(((recon[t] @ U.T).argmax(1) == (A + B) % m).sum())
            tot += len(t)
        print("    %3d  %-18s  %.3f   %.4f"
              % (k, ",".join(str(q) for q in qs), share, corr / tot))
    net.cpu()


if __name__ == "__main__":
    main()
