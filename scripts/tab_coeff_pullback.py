r"""Coefficient curves over m, from the pullback of the fixed clock (tab:fiber-coeff-fixed).

The fixed clock F(t), t=0..78, is the centered pointwise mean over moduli of the class
means (see tab_clock_energy.py; in this file FAC stores F and F stores the raw mean
Ftilde).  Its per-modulus coefficient at frequency nu, read through the window s<m, is
the pullback coefficient
    C_nu(m) = (2/m) sum_{s<m} F(s) e^{-2 pi i nu s},
whose m-dependence comes only from the Dirichlet window D_m.  For each frequency nu we report
the DC / linear-drift / AC energy share of this curve over the 43 moduli, compare it against
the directly-measured curve (2/m) sum_{s<m} xbar(s,m) e^{-2 pi i nu s} (per-modulus class
mean, the old convention), and report the residual share of measured-vs-pullback to show the
m-dependence is pure windowing.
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
L = len(MODULI)
N = 80


def shares(c):
    c = np.asarray(c)                                  # [L, d] complex
    total = float((np.abs(c) ** 2).sum())
    mean = c.mean(0)
    dc = float((np.abs(mean) ** 2).sum() * L / total)
    centered = c - mean
    jc = np.arange(L) - (L - 1) / 2.0
    b = (jc[:, None] * centered).sum(0) / (jc ** 2).sum()
    drift = b[None, :] * jc[:, None]
    dr = float((np.abs(drift) ** 2).sum() / total)
    return dc, dr, 1.0 - dc - dr


def class_means(net, m):
    aa, bb = np.meshgrid(np.arange(m), np.arange(m), indexing="ij")
    A, B = aa.ravel().astype(np.int64), bb.ravel().astype(np.int64)
    seq_tok = torch.stack([torch.tensor(A, device=DEV), torch.tensor(B, device=DEV),
                           torch.full((len(A),), m, device=DEV),
                           torch.full((len(A),), EQU, device=DEV)], 1)
    keep = {}
    with torch.no_grad():
        net(seq_tok, keep)
    X = keep["resid_final"][:, POS, :].double().cpu().numpy().reshape(m, m, -1)
    sgrid = (aa + bb) % m
    means = np.zeros((m, X.shape[-1]), dtype=X.dtype)
    for s in range(m):
        means[s] = X[sgrid == s].mean(0)
    return means


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="Cfg3_s0")
    a = ap.parse_args()
    blob = torch.load(HERE.parent / "runs" / a.run / "ckpt.pt", map_location="cpu", weights_only=False)
    net = model_mod.Transformer(model_mod.Config(**blob["cfg"])).to(DEV)
    net.load_state_dict(blob["sd"]); net.eval()

    H = {m: class_means(net, m) for m in MODULI}        # m -> [m, d]
    d = H[MODULI[0]].shape[-1]
    T = N - 1
    F = np.zeros((T, d), dtype=np.float64)
    for t in range(T):
        F[t] = np.mean([H[m][t] for m in MODULI if m > t], axis=0)
    FAC = F - F.mean(0)[None, :]                         # centered clock F (paper: F; raw F is Ftilde) [78, d]

    # rows: (label, kind, q) where kind='fixed' uses nu=q/80, kind='moving' uses nu=1/m
    rows = [("fixed 1/80", "fixed", 1),
            ("fixed 2/80", "fixed", 2),
            ("fixed 0.075=6/80", "fixed", 6),
            ("fixed 0.15=12/80", "fixed", 12),
            ("moving p=1 (1/m)", "moving", 1)]

    print("\n  %s : coefficient curve over m, pullback vs measured" % a.run)
    print("    %-22s | pullback DC drift AC | measured DC drift AC | match resid" % "curve")
    for label, kind, q in rows:
        pull, meas = [], []
        for m in MODULI:
            s = np.arange(m)
            nu = q / N if kind == "fixed" else 1.0 / m
            pull.append((2.0 / m) * (FAC[s] * np.exp(-2j * np.pi * nu * s)[:, None]).sum(0))
            meas.append((2.0 / m) * (H[m] * np.exp(-2j * np.pi * nu * s)[:, None]).sum(0))
        pdc, pdr, pac = shares(pull)
        mdc, mdr, mac = shares(meas)
        resid = float((np.abs(np.array(meas) - np.array(pull)) ** 2).sum()
                      / (np.abs(np.array(meas)) ** 2).sum())
        print("    %-22s |    %.3f %.3f %.3f  |  %.3f %.3f %.3f  |  %.4f"
              % (label, pdc, pdr, pac, mdc, mdr, mac, resid))
    net.cpu()


if __name__ == "__main__":
    main()
