r"""Verify the three-term ablation's 100% clock-only result (in-sample vs leave-one-out).

For the raw pointwise mean Ftilde(t)=mean_{m>t} H[m][t] and its centered version
F=Ftilde-Fbar (the clock used for the readout), we report, with full precision and
per-modulus min/max plus exact error counts:
  - full model accuracy,
  - clock-only (F read at the residue, in-sample),
  - leave-one-out clock-only (F^{(-m)} read at the residue, excluding modulus m from the mean),
  - keep x0 + clock (in-sample).
The leave-one-out clock is undefined at the top residue t=m-1 when no other modulus m'>t
exists (only t=78, realized by m=79 alone); those residues are skipped and counted.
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
    U = net.value_unembedding(N).double().cpu().numpy()

    H = {m: class_means(net, m) for m in MODULI}
    d = H[MODULI[0]].shape[-1]

    def fixed_clock(exclude=None):
        """pointwise mean over moduli (optionally excluding `exclude`) -> [T, d]."""
        F = np.full((T, d), np.nan, dtype=np.float64)
        for t in range(T):
            ms = [m for m in MODULI if m > t and m != exclude]
            if ms:
                F[t] = np.mean([H[m][t] for m in ms], axis=0)
        return F

    F = fixed_clock()  # raw mean (paper: Ftilde)
    FAC = F - np.nanmean(F, axis=0)[None, :]  # centered clock (paper: F)

    acc = {"full": [], "clock_in": [], "clock_loo": [], "x0clock_in": []}
    skip = 0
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
        z = logits[:, POS, :N].double().cpu().numpy()
        x = keep["resid_final"][:, POS, :].double().cpu().numpy()
        x0 = x.mean(0)

        # in-sample clock
        clk_in = FAC[s0]                                   # [m^2, d]
        # leave-one-out clock (centered by its own mean over defined residues)
        Fl = fixed_clock(exclude=m)
        mask = ~np.isnan(Fl).any(1)                        # residues where LOO is defined
        Flc = Fl - np.nanmean(Fl, axis=0)[None, :]
        ok = mask[s0]                                      # [m^2] bool, defined
        skip += int((~ok).sum())

        acc["full"].append((z.argmax(1) == s0).sum())
        acc["clock_in"].append(((clk_in @ U.T).argmax(1) == s0).sum())
        acc["x0clock_in"].append((((x0[None, :] + clk_in) @ U.T).argmax(1) == s0).sum())
        acc["clock_loo"].append(((Flc[s0][ok] @ U.T).argmax(1) == s0[ok]).sum())

    total_pairs = sum(m * m for m in MODULI)
    n_loo = total_pairs - skip
    print("\n  ablation verification (%s, over 43 moduli, %d pairs total)" % (a.run, total_pairs))
    print("    %-34s  acc       errors" % "test")
    print("    %-34s  %.6f   %d" % ("full model", sum(acc["full"]) / total_pairs, total_pairs - sum(acc["full"])))
    print("    %-34s  %.6f   %d" % ("clock only (in-sample)", sum(acc["clock_in"]) / total_pairs, total_pairs - sum(acc["clock_in"])))
    print("    %-34s  %.6f   %d" % ("keep x0+clock (in-sample)", sum(acc["x0clock_in"]) / total_pairs, total_pairs - sum(acc["x0clock_in"])))
    print("    %-34s  %.6f   %d   (skipped %d undefined residues)"
          % ("clock only (leave-one-out)", sum(acc["clock_loo"]) / n_loo, n_loo - sum(acc["clock_loo"]), skip))
    net.cpu()


if __name__ == "__main__":
    main()
