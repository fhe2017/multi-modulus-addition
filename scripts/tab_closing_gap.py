r"""Closing-gap geometry: how the open arc F(0),...,F(m-1) becomes the fiber circle.

For each modulus m we measure (Euclidean norm in R^d):

  fiber (class mean h(s,m) = mean over a+b=s mod m of x(a,b,m)):
    typical step   mean_{s<m-1} || h(s+1,m) - h(s,m) ||
    closing step   || h(m-1,m) - h(0,m) ||                 (the wrap)
  clock (fixed F, all hands):
    chord          || F(m-1) - F(0) ||                     (the wrap chord)
    step           mean_{s<m-1} || F(s+1) - F(s) ||
  slow hand (q=1 only, F_1):
    slow chord     || F_1(m-1) - F_1(0) ||
    slow step      mean_{s<m-1} || F_1(s+1) - F_1(s) ||

Key ratios:
  closing/typical      = 1  -> fiber wraps smoothly (residue closed it)
  chord/closing        >1  -> absolute gap the residue must bridge
  chord/slow_chord     >1  -> fast hands GROW the chord (not shrink it)
  step/slow_step      >>1  -> fast hands inflate the step
  chord/step vs slow   -> fast hands reduce the chord/step RATIO via the denominator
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


def class_means(net, m):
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
    return means


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="Cfg3_s0")
    a = ap.parse_args()
    blob = torch.load(HERE.parent / "runs" / a.run / "ckpt.pt", map_location="cpu", weights_only=False)
    net = model_mod.Transformer(model_mod.Config(**blob["cfg"])).to(DEV)
    net.load_state_dict(blob["sd"]); net.eval()

    H = {m: class_means(net, m) for m in MODULI}
    d = H[MODULI[0]].shape[-1]

    # raw mean F(t) = mean_{m>t} H[m][t] (paper: Ftilde), then centered clock FAC (paper: F)
    F = np.zeros((T, d), dtype=np.float64)
    for t in range(T):
        F[t] = np.mean([H[m][t] for m in MODULI if m > t], axis=0)
    FAC = F - F.mean(0)[None, :]

    # q=1 hand only
    tt = np.arange(T)
    bc = (2.0 / T) * (FAC * np.cos(2 * np.pi * tt / N)[:, None]).sum(0)
    bs = (2.0 / T) * (FAC * np.sin(2 * np.pi * tt / N)[:, None]).sum(0)
    F1 = (np.outer(np.cos(2 * np.pi * tt / N), bc) + np.outer(np.sin(2 * np.pi * tt / N), bs))

    print("\n  closing-gap geometry (%s, R^%d)" % (a.run, d))
    print("    %3s | %8s %8s %8s | %8s %8s %8s %8s" %
          ("m", "typical", "closing", "chord", "step", "slow_ch", "slow_st", "F1ch/st"))
    R = {"cl_ty": [], "ch_cl": [], "ch_ty": [], "ch_slch": [], "st_slst": [],
         "ch_full_st": [], "sl_ch_st": []}
    for m in MODULI:
        h = H[m]
        typical = float(np.linalg.norm(h[1:] - h[:-1], axis=1).mean())
        closing = float(np.linalg.norm(h[m - 1] - h[0]))
        chord = float(np.linalg.norm(FAC[m - 1] - FAC[0]))
        step = float(np.linalg.norm(FAC[1:m] - FAC[:m - 1], axis=1).mean())
        slow_ch = float(np.linalg.norm(F1[m - 1] - F1[0]))
        slow_st = float(np.linalg.norm(F1[1:m] - F1[:m - 1], axis=1).mean())
        R["cl_ty"].append(closing / typical)
        R["ch_cl"].append(chord / closing)
        R["ch_ty"].append(chord / typical)
        R["ch_slch"].append(chord / slow_ch)
        R["st_slst"].append(step / slow_st)
        R["ch_full_st"].append(chord / step)
        R["sl_ch_st"].append(slow_ch / slow_st)
        print("    %3d | %8.4f %8.4f %8.4f | %8.4f %8.4f %8.4f %8.2f"
              % (m, typical, closing, chord, step, slow_ch, slow_st, slow_ch / slow_st))

    def rng(k):
        v = R[k]
        return min(v), sum(v) / len(v), max(v)

    print("\n  ratios (min, mean, max) over 43 moduli:")
    print("    closing/typical       %.3f %.3f %.3f   (1 = smooth wrap)" % rng("cl_ty"))
    print("    chord/closing         %.3f %.3f %.3f   (residue's absolute gap)" % rng("ch_cl"))
    print("    chord/typical         %.3f %.3f %.3f   (clock chord vs fiber step)" % rng("ch_ty"))
    print("    chord/slow_chord      %.3f %.3f %.3f   (>1 = fast hands GROW chord)" % rng("ch_slch"))
    print("    step/slow_step        %.3f %.3f %.3f   (>>1 = fast hands inflate step)" % rng("st_slst"))
    print("    clock chord/step      %.3f %.3f %.3f   (full clock's own ratio)" % rng("ch_full_st"))
    print("    slow  chord/step      %.3f %.3f %.3f   (q=1 hand alone)" % rng("sl_ch_st"))
    print("\n  -> fast hands reduce chord/step by ~%.1fx (slow/full), entirely via the 17x step."
          % (rng("sl_ch_st")[1] / rng("ch_full_st")[1]))
    net.cpu()


if __name__ == "__main__":
    main()
