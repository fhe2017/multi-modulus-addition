r"""Measured vs leakage-predicted frequencies of the fiber class-mean curve (tab:leakage-match).

For each modulus m the "m-clock" spectrum is the length-m DFT of the class-mean curve
    xbar(s,m) = mean_{a+b = s mod m} x(a,b,m),   s = 0..m-1 .
We report its top bins together with the top bins of the fixed centered N-clock F read through the
window [0,m), computed by the exact leakage identity eqn:windowleak (equivalently, the
windowed DFT of F).  A match between the two columns is the direct statement that the
per-modulus frequencies (the private 1/m and the shared ~0.15) are spectral leakage of the
fixed grid q/80, not independent per-modulus modes.

Code naming: F is the raw pointwise mean (paper: \tilde F); FAC is the centered clock F.

    python scripts/tab_leakage_match.py
"""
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
N = 80
T = N - 1
MODULI = list(range(37, 80))
SHOW = [40, 60, 79]
K = 3


def class_means(net, m):
    aa, bb = np.meshgrid(np.arange(m), np.arange(m), indexing="ij")
    A, B = aa.ravel().astype(np.int64), bb.ravel().astype(np.int64)
    seq = torch.stack([torch.tensor(A, device=DEV), torch.tensor(B, device=DEV),
                       torch.full((len(A),), m, device=DEV, dtype=torch.long),
                       torch.full((len(A),), EQU, device=DEV, dtype=torch.long)], 1)
    keep = {}
    with torch.no_grad():
        net(seq, keep)
    X = keep["resid_final"][:, POS, :].double().cpu().numpy().reshape(m, m, -1)
    sgrid = (aa + bb) % m
    means = np.zeros((m, X.shape[-1]), dtype=X.dtype)
    for s in range(m):
        means[s] = X[sgrid == s].mean(0)
    return means


def top_bins(Y, k):
    """Top-k AC frequency indices (index, freq, folded AC share) of a real length-L curve."""
    Yc = Y - Y.mean(0)
    F = np.fft.rfft(Yc, axis=0)
    L = Y.shape[0]
    e = (np.abs(F) ** 2).sum(1)
    e[1:] *= 2.0
    if L % 2 == 0:
        e[-1] /= 2.0
    order = np.argsort(-e[1:])[:k] + 1
    tot = e[1:].sum()
    return [(int(q), float(q) / L, float(e[q] / tot)) for q in order]


def ac_explained(Y, Fwindow):
    """Share of Y's centered energy explained by the windowed clock Fwindow (same centering)."""
    Yc = Y - Y.mean(0)
    Fc = Fwindow - Fwindow.mean(0)
    num = float((Yc ** 2).sum())
    res = float(((Yc - Fc) ** 2).sum())
    return 1.0 - res / num


def main():
    blob = torch.load(HERE.parent / "runs" / "Cfg3_s0" / "ckpt.pt",
                      map_location="cpu", weights_only=False)
    net = model_mod.Transformer(model_mod.Config(**blob["cfg"])).to(DEV)
    net.load_state_dict(blob["sd"])
    net.eval()

    H = {m: class_means(net, m) for m in MODULI}
    d = H[MODULI[0]].shape[-1]

    # raw mean Ftilde(t) = mean_{m>t} xbar(t,m), then centered clock F = FAC
    F = np.zeros((T, d), dtype=np.float64)
    for t in range(T):
        F[t] = np.mean([H[m][t] for m in MODULI if m > t], axis=0)
    FAC = F - F.mean(0)[None, :]

    print("\n  measured vs leakage-predicted top-%d bins of xbar(s,m)  (Cfg3_s0)" % K)
    print("     m   measured bins (p; p/m; share)        leakage of F (p; p/m; share)      AC energy by F")
    rows = []
    for m in SHOW:
        meas = top_bins(H[m], K)
        leak = top_bins(FAC[:m], K)
        expl = ac_explained(H[m], FAC[:m])
        rows.append((m, meas, leak, expl))
        ms = ", ".join("%d(%.3f, %.2f)" % (p, f, s) for p, f, s in meas)
        ls = ", ".join("%d(%.3f, %.2f)" % (p, f, s) for p, f, s in leak)
        print("    %2d   %-34s %-34s %.3f" % (m, ms, ls, expl))
    net.cpu()

    print(r"\begin{table}[htbp]")
    print(r"\centering\small")
    print(r"\setlength{\tabcolsep}{5pt}")
    print(r"\begin{tabular}{@{}l l l c@{}}")
    print(r"\toprule")
    print(r"window $m$ & measured top bins of $\bar\vx(s,m)$ (bin $p$; freq $p/m$; AC share) & leakage of $F$ (same convention) & AC energy held by $F$ \\")
    print(r"\midrule")
    for m, meas, leak, expl in rows:
        ms = ", ".join("$%d$ ($%.3f$, $%.2f$)" % (p, f, s) for p, f, s in meas)
        ls = ", ".join("$%d$ ($%.3f$, $%.2f$)" % (p, f, s) for p, f, s in leak)
        print(r"$%d$ & %s & %s & $%.2f$ \\" % (m, ms, ls, expl))
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\caption{Measured against leakage-predicted dominant frequencies of the fiber class-mean curve $\bar\vx(s,m)$, Cfg3\_s0, for three windows. The \emph{measured} column is the length-$m$ DFT of $\bar\vx(s,m)$ over $s=0,\dots,m-1$ (folded Hermitian shares of the AC energy); the \emph{leakage} column is the same transform applied to the fixed $N$-clock $F$ of \eqref{eqn:Nclock} read through the window $[0,m)$, i.e.\ the exact identity \eqref{eqn:windowleak}. The two leading bins agree in every window: the private $1/m$ is the fixed $1/80$ mode and the shared $\approx0.15$ is the fixed $12/80$ mode landing on the moving bin $\mathrm{round}(0.15\,m)$; the third bin is a near-tie between the $6/80$ and $11/80$ leakage modes, which the small residue can reorder. The last column is the share of the class mean's centered energy held by $F$ itself, so the windowed clock is most of the $m$-clock.}")
    print(r"\label{tab:leakage-match}")
    print(r"\end{table}")


if __name__ == "__main__":
    main()
