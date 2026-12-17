r"""Accuracy vs number of unembedding Fourier modes kept.

Reconstruct the logit from the top-k unembedding AC frequencies (sorted by energy,
Hermitian pairs included) and report argmax accuracy vs k.  This shows how many of the
unembedding's frequencies are needed to recover the full readout.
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="Cfg3_s0")
    a = ap.parse_args()
    blob = torch.load(HERE.parent / "runs" / a.run / "ckpt.pt", map_location="cpu", weights_only=False)
    net = model_mod.Transformer(model_mod.Config(**blob["cfg"])).to(DEV)
    net.load_state_dict(blob["sd"]); net.eval()
    U = net.value_unembedding(N).double().cpu().numpy()
    Uhat = np.fft.fft(U, axis=0)                                  # [80, d]

    # AC energy of each frequency pair {q, 80-q}
    e = (np.abs(Uhat) ** 2).sum(1)
    energy = []
    for q in range(1, 40):
        energy.append((q, e[q] + e[80 - q]))
    energy.append((40, e[40]))
    energy.sort(key=lambda t: -t[1])
    qorder = [q for q, _ in energy]                                # frequencies, energy order

    s = np.arange(N)
    E = np.exp(2j * np.pi * np.outer(s, np.arange(N)) / N)         # [80, 80] E[s, q]

    ks = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40]
    acc = {k: [] for k in ks}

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
        z = logits[:, POS, :N].double().cpu().numpy()              # [m^2, 80]
        x = keep["resid_final"][:, POS, :].double().cpu().numpy()  # [m^2, d]
        zhat = x @ Uhat.T                                          # [m^2, 80]

        # cumulative contributions of modes in energy order
        zcum = np.zeros((len(A), N), dtype=complex)
        j = 0
        for k in ks:
            while j < k:
                q = qorder[j]
                qp = (80 - q) % 80
                if q == 40:
                    zcum += np.outer(zhat[:, 40], E[:, 40])
                else:
                    zcum += np.outer(zhat[:, q], E[:, q]) + np.outer(zhat[:, qp], E[:, qp])
                j += 1
            zsub = np.real(zcum) / N
            acc[k].append(float((zsub.argmax(1) == s0).mean()))

    print("\n  accuracy vs # unembedding AC frequencies kept (energy order):")
    print("    k    accuracy   (top frequencies)")
    for k in ks:
        topq = ", ".join(str(q) for q in qorder[:k])
        print("    %2d   %.4f    [%s]" % (k, float(np.mean(acc[k])), topq))
    print("    full model logits accuracy = %.4f" % float(np.mean([a for a in acc[40]])))
    net.cpu()


if __name__ == "__main__":
    main()
