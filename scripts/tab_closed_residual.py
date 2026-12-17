r"""Residual of the leading-term closed form, DC magnitude, and the d_1 hypothesis.

Closed form under test:
    xbar(s,m) = x_0(m) + Re[(c_1 + d_1 m) e^{2 pi i s/m}]
                        + Re[c_0.15 e^{2 pi i 0.15 s}] + Re[c_0.075 e^{2 pi i 0.075 s}] + r
We (A) report the s-DC energy share, (B) fit the AC part of this form by least squares over
all (m,s) with GLOBAL coefficients and report the residual share, and (C) test whether the
drift d_1 m of the p=1 coefficient is really a fixed low-frequency mode leaking into the
moving 1/m bin: compare c_1(m) (p=1) with c_{1/80}(m) and c_{2/80}(m) (fixed frequencies).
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
L = len(MODULI)


def dc_drift_ac(c):
    c = np.asarray(c)
    total = float((np.abs(c) ** 2).sum())
    mean = c.mean(0)
    dc = float((np.abs(mean) ** 2).sum() * L / total)
    centered = c - mean
    jc = np.arange(L) - (L - 1) / 2.0
    b = (jc[:, None] * centered).sum(0) / (jc ** 2).sum()
    drift = b[None, :] * jc[:, None]
    dr = float((np.abs(drift) ** 2).sum() / total)
    return dc, dr, 1.0 - dc - dr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="Cfg3_s0")
    a = ap.parse_args()
    blob = torch.load(HERE.parent / "runs" / a.run / "ckpt.pt", map_location="cpu", weights_only=False)
    net = model_mod.Transformer(model_mod.Config(**blob["cfg"])).to(DEV)
    net.load_state_dict(blob["sd"]); net.eval()

    feats, ys = [], []
    x0_list, c1_list, c180_list, c280_list = [], [], [], []
    total_E = 0.0
    dc_E = 0.0
    for m in MODULI:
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

        total_E += float((means ** 2).sum())
        x0 = means.mean(0)
        dc_E += float((x0 ** 2).sum()) * m
        x0_list.append(x0)

        Xhat = np.fft.fft2(X, axes=(0, 1))
        c1_list.append(2.0 * Xhat[1, 1, :] / (m * m))

        s_arr = np.arange(m)
        c180_list.append((2.0 / m) * (means * np.exp(-2j * np.pi * s_arr / 80)[:, None]).sum(0))
        c280_list.append((2.0 / m) * (means * np.exp(-2j * np.pi * 2 * s_arr / 80)[:, None]).sum(0))

        for s in range(m):
            feats.append([1.0,
                          np.cos(2 * np.pi * s / m), np.sin(2 * np.pi * s / m),
                          m * np.cos(2 * np.pi * s / m), m * np.sin(2 * np.pi * s / m),
                          np.cos(2 * np.pi * 0.15 * s), np.sin(2 * np.pi * 0.15 * s),
                          np.cos(2 * np.pi * 0.075 * s), np.sin(2 * np.pi * 0.075 * s)])
            ys.append(means[s])

    A_mat = np.array(feats)          # [N, 9]
    Y = np.array(ys)                 # [N, d]
    N = Y.shape[0]

    print("\n  (A) s-DC of the fiber:")
    print("      DC share  sum_m m|x0(m)|^2 / total = %.4f" % (dc_E / total_E))
    dc, dr, ac = dc_drift_ac(np.array(x0_list))
    print("      x0(m) over m : DC %.3f, drift %.3f, AC %.3f (of |x0(m)|^2 energy)" % (dc, dr, ac))

    print("\n  (B) residual of the leading form (least squares, GLOBAL coefficients):")
    subsets = {"DC only (x0)": [0],
               "+ private c1+d1 m": [0, 1, 2, 3, 4],
               "+ shared 0.15": [0, 1, 2, 3, 4, 5, 6],
               "+ shared 0.075 (full)": [0, 1, 2, 3, 4, 5, 6, 7, 8]}
    for name, cols in subsets.items():
        As = A_mat[:, cols]
        Theta, *_ = np.linalg.lstsq(As, Y, rcond=None)
        resid = Y - As @ Theta
        print("      %-26s : residual share %.4f  (captured %.4f)"
              % (name, float((resid ** 2).sum() / (Y ** 2).sum()),
                 1.0 - float((resid ** 2).sum() / (Y ** 2).sum())))

    print("\n  (C) d_1 hypothesis (fixed low-frequency mode leaking into moving 1/m bin):")
    for name, arr in (("c_1(m)  p=1 (freq 1/m)", c1_list),
                      ("c_{1/80}(m) fixed 1/80", c180_list),
                      ("c_{2/80}(m) fixed 2/80", c280_list)):
        dc, dr, ac = dc_drift_ac(np.array(arr))
        print("      %-24s : DC %.3f, drift %.3f, AC %.3f" % (name, dc, dr, ac))
    net.cpu()


if __name__ == "__main__":
    main()
