r"""Energy decomposition of the fiber under the fixed-clock decomposition.

x(a,b,m) = x_0(m) + (iota^*F)(s) + r(a,b,m),  s = (a+b) mod m,
where x_0(m) is the DC (mean over all m^2 pairs), iota^*F(s) = F(s) is the fixed clock
read at the residue s, and r is the residue.  The fixed clock is the centered pointwise
mean over moduli of the class means: F(t) = Ftilde(t) - Fbar, with
Ftilde(t) = mean_{m > t} h(t,m), t = 0..78 (residue 79 never occurs, since m <= 79),
Fbar = mean_t Ftilde(t), and h(s,m) the class mean over a+b = s mod m.  In this script,
F stores Ftilde and FAC stores the clock F.  The four-hand term is its projection onto
the four highest-energy modes (Q={12,1,11,6} for Cfg3_s0) at the unembedding
frequencies q/80.  Report the share of total energy (mean squared norm per pair) held
by each term, plus the diagonal ceiling (class mean) for reference.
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

    # pass 1: raw mean F(t) (paper: \tilde F), then centered clock FAC (paper: F)
    H = {m: class_means(net, m) for m in MODULI}                 # m -> [m, d]
    d = H[MODULI[0]].shape[-1]
    T = N - 1                                                     # residues 0..78
    F = np.zeros((T, d), dtype=np.float64)
    for t in range(T):
        F[t] = np.mean([H[m][t] for m in MODULI if m > t], axis=0)
    FAC = F - F.mean(0)[None, :]                                  # centered clock [78, d]

    # projection of the centered clock onto the q/80 cos/sin basis, t = 0..78
    tt = np.arange(T)
    bc, bs = {}, {}
    for q in range(1, 40):
        bc[q] = (2.0 / T) * (FAC * np.cos(2 * np.pi * q * tt / N)[:, None]).sum(0)
        bs[q] = (2.0 / T) * (FAC * np.sin(2 * np.pi * q * tt / N)[:, None]).sum(0)

    # top-4 modes by energy, and their share of the clock's AC energy (matches tab_clock_trim.py)
    emode = {q: float((bc[q] ** 2 + bs[q] ** 2).sum()) for q in range(1, 40)}
    top4 = sorted(range(1, 40), key=lambda q: -emode[q])[:4]
    clock_share4 = sum(emode[q] for q in top4) / sum(emode.values())
    print("  top-4 modes by energy: %s (share of clock AC energy %.3f)"
          % (top4, clock_share4))

    # pass 2: energy shares
    rows = {"dc": [], "q4": [], "full": [], "off": [], "mdep": [], "diag": []}
    print("\n  %s : share of total energy per modulus" % a.run)
    print("     m     DC      Q4       clock     off-diag  m-dep     diag")
    for m in MODULI:
        aa, bb = np.meshgrid(np.arange(m), np.arange(m), indexing="ij")
        A, B = aa.ravel().astype(np.int64), bb.ravel().astype(np.int64)
        s0 = (A + B) % m
        seq_tok = torch.stack([torch.tensor(A, device=DEV), torch.tensor(B, device=DEV),
                               torch.full((len(A),), m, device=DEV),
                               torch.full((len(A),), EQU, device=DEV)], 1)
        keep = {}
        with torch.no_grad():
            net(seq_tok, keep)
        x = keep["resid_final"][:, POS, :].double().cpu().numpy()  # [m^2, d]

        x0 = x.mean(0)                                           # [d] DC (diagonal DC)

        def clock(ql):
            iF = np.zeros((m, d), dtype=np.float64)
            s = np.arange(m)
            for q in ql:
                iF += np.outer(np.cos(2 * np.pi * q * s / N), bc[q]) \
                    + np.outer(np.sin(2 * np.pi * q * s / N), bs[q])
            return iF[s0]                                        # [m^2, d]

        iF4 = clock(top4)                                        # 4-hand truncation (fixed grid)
        fullc = FAC[s0]                                          # [m^2, d] full centered clock
        hsm = H[m][s0]                                           # [m^2, d] class mean
        off = x - hsm                                           # off-diagonal scatter
        mdep = hsm - x0[None, :] - fullc                         # diagonal residual m-dependence

        tot = (x ** 2).sum(1).mean()
        dc = (x0 ** 2).sum()
        q4 = (iF4 ** 2).sum(1).mean()                            # fiber energy of the 4-hand clock
        full = (fullc ** 2).sum(1).mean()
        offe = (off ** 2).sum(1).mean()
        mdepe = (mdep ** 2).sum(1).mean()
        diag = (hsm ** 2).sum(1).mean()

        # all rows are shares of the FIBER energy
        row = {"dc": dc / tot, "q4": q4 / tot, "full": full / tot,
               "off": offe / tot, "mdep": mdepe / tot, "diag": diag / tot}
        for k in ("dc", "q4", "full", "off", "mdep", "diag"):
            rows[k].append(row[k])
        print("    %3d   %.3f   %.3f   %.3f   %.3f   %.3f   %.3f"
              % (m, row["dc"], row["q4"], row["full"], row["off"], row["mdep"], row["diag"]))

    def rng(key):
        v = rows[key]
        return min(v), sum(v) / len(v), max(v)

    print("\n  summary (min, mean, max):")
    print("    DC x_0(m)          %.3f %.3f %.3f" % rng("dc"))
    print("    clock top-4 %s  %.3f %.3f %.3f (share of fiber energy)" % (top4, *rng("q4")))
    print("      (top-4 hold %.3f of the clock's energy, matching tab:trimmed-clock)" % clock_share4)
    print("    clock full          %.3f %.3f %.3f" % rng("full"))
    print("    off-diagonal        %.3f %.3f %.3f" % rng("off"))
    print("    diagonal m-dep      %.3f %.3f %.3f" % rng("mdep"))
    print("    diagonal (ceiling)  %.3f %.3f %.3f" % rng("diag"))
    # The components are not orthogonal per modulus, so their energy shares need not sum to 1.
    check = [rows["dc"][i] + rows["full"][i] + rows["mdep"][i] + rows["off"][i]
             for i in range(len(MODULI))]
    print("    sum of term shares  %.3f %.3f %.3f  (not additive; components are correlated)"
          % (min(check), sum(check) / len(check), max(check)))
    net.cpu()


if __name__ == "__main__":
    main()
