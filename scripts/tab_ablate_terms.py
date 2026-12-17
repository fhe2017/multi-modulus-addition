r"""Ablate the three terms x_0 (DC), iota^*F (the fixed N-clock), vr (residue).

x(a,b,m) = x_0(m) + (iota^*F)(a+b) + vr(a,b,m),
where iota^*F is the pullback of the fixed clock F, evaluated at the RAW sum a+b through the
leakage formula: its m-periodic basis cos(2 pi p t/m), sin(2 pi p t/m) reduces a+b
automatically (t -> t mod m), so the input is a+b, never the reduced sum.

The fixed clock is the centered pointwise mean over the 43 Cfg3 moduli of the class means:
F(t) = Ftilde(t) - Fbar, where Ftilde(t) = mean_{m>t} h(t,m), with fixed coefficients
bar c_q - i bar s_q = (2/T) sum_t F(t) e^{-2 pi i q t/N}.  In this file F stores Ftilde
and FAC stores the clock F.  The per-modulus coefficients are
    vc_p(m) - i vs_p(m) = sum_q (bar c_q - i bar s_q) D_m(q/N - p/m),
and iota^*F(a+b) = sum_p [ vc_p cos(2 pi p (a+b)/m) + vs_p sin(2 pi p (a+b)/m) ].

Report accuracy of: full, ablate x_0, ablate vr (keep x_0 + clock), ablate both (clock only),
for the four highest-energy hands (Q4={12,1,11,6} for Cfg3_s0) and the full clock.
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
T = N - 1                        # observable residues 0..78


def dirichlet(m, nu):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.abs(nu) < 1e-12, 1.0,
                        (np.sin(np.pi * nu * m) / (m * np.sin(np.pi * nu)))
                        * np.exp(1j * np.pi * nu * (m - 1)))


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


def leakage_clock(bar, m, d, qs):
    """Pullback iota^*F evaluated at raw sums t = 0..2(m-1), using fixed modes qs."""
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
    U = net.value_unembedding(N).double().cpu().numpy()          # [80, d]

    # pass 1: raw mean F (paper: Ftilde), centered clock FAC (paper: F), and fixed coefficients bar c_q - i bar s_q
    H = {m: class_means(net, m) for m in MODULI}
    d = H[MODULI[0]].shape[-1]
    F = np.zeros((T, d), dtype=np.float64)
    for t in range(T):
        F[t] = np.mean([H[m][t] for m in MODULI if m > t], axis=0)
    FAC = F - F.mean(0)[None, :]
    tt = np.arange(T)
    bar = {}
    for q in range(1, 40):
        bar[q] = (2.0 / T) * (FAC * np.exp(-2j * np.pi * q * tt / N)[:, None]).sum(0)
    Q4 = sorted(range(1, 40), key=lambda q: -float((np.abs(bar[q]) ** 2).sum()))[:4]

    # pass 2: ablations (clock evaluated at the RAW sum a+b)
    acc = {"full": [], "x0": []}
    acc.update({f"vr_{k}": [] for k in ("Q4", "full")})
    acc.update({f"both_{k}": [] for k in ("Q4", "full")})
    for m in MODULI:
        aa, bb = np.meshgrid(np.arange(m), np.arange(m), indexing="ij")
        A, B = aa.ravel().astype(np.int64), bb.ravel().astype(np.int64)
        t = A + B                                                # RAW sum, no % m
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

        r4 = leakage_clock(bar, m, d, Q4)
        rf = leakage_clock(bar, m, d, list(range(1, 40)))
        iF4 = r4[t]                                              # [m^2, d] clock at raw sum
        iFf = rf[t]

        acc["full"].append(float((z.argmax(1) == s0).mean()))
        acc["x0"].append(float((((x - x0) @ U.T).argmax(1) == s0).mean()))
        acc["vr_Q4"].append(float((((x0[None, :] + iF4) @ U.T).argmax(1) == s0).mean()))
        acc["both_Q4"].append(float(((iF4 @ U.T).argmax(1) == s0).mean()))
        acc["vr_full"].append(float((((x0[None, :] + iFf) @ U.T).argmax(1) == s0).mean()))
        acc["both_full"].append(float(((iFf @ U.T).argmax(1) == s0).mean()))

    f = float(np.mean(acc["full"]))
    print("\n  three-term ablation (%s, mean over 43 moduli; clock at raw sum a+b)" % a.run)
    print("    %-46s  accuracy   drop" % "ablation")
    print("    %-46s  %.4f     ---" % ("none", f))
    print("    %-46s  %.4f     %.1f" % ("ablate x_0 (DC)", float(np.mean(acc["x0"])), 100 * (f - float(np.mean(acc["x0"])))))
    print("    %-46s  %.4f     %.1f" % ("ablate vr, keep x_0 + clock (4 hands)", float(np.mean(acc["vr_Q4"])), 100 * (f - float(np.mean(acc["vr_Q4"])))))
    print("    %-46s  %.4f     %.1f" % ("ablate vr, keep x_0 + clock (full)", float(np.mean(acc["vr_full"])), 100 * (f - float(np.mean(acc["vr_full"])))))
    print("    %-46s  %.4f     %.1f" % ("ablate x_0 and vr, clock only (4 hands)", float(np.mean(acc["both_Q4"])), 100 * (f - float(np.mean(acc["both_Q4"])))))
    print("    %-46s  %.4f     %.1f" % ("ablate x_0 and vr, clock only (full)", float(np.mean(acc["both_full"])), 100 * (f - float(np.mean(acc["both_full"])))))
    net.cpu()


if __name__ == "__main__":
    main()
