"""Visualize the "one clock read through many windows" idea as four alignment panels
(fig:one_clock_many_windows).

2 x 2 panels. Each panel shows one fixed hand of the N-clock as its own circle (black,
drawn in that hand's plane), together with one per-modulus Fourier mode projected onto
that same hand's plane (colored by m):

    (0,0)  private 1/m    ->  q=1  plane
    (0,1)  private 1/m    ->  q=2  plane
    (1,0)  shared 11/80   ->  q=11 plane
    (1,1)  shared 12/80   ->  q=12 plane

The private bin 1/m is the fixed mode q ~ N/m (q=2 at m=40, q~1 at m=79), and the shared
~0.15 bin is the fixed 12/80 mode (11/80 is its near-tie); the panels make this alignment
visible. m=40,60,79 are highlighted in the three thick colored ellipses.

    python scripts/fig_one_clock.py
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import model as model_mod  # noqa: E402

os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".mplcache"))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
EQU, POS = 80, 3
N = 80
T = N - 1
MODULI = list(range(37, 80))
OUT = HERE.parent / "figures"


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="Cfg3_s0")
    ap.add_argument("--highlight", type=int, nargs="*", default=[40, 60, 79])
    a = ap.parse_args()

    blob = torch.load(HERE.parent / "runs" / a.run / "ckpt.pt",
                      map_location="cpu", weights_only=False)
    net = model_mod.Transformer(model_mod.Config(**blob["cfg"])).to(DEV)
    net.load_state_dict(blob["sd"])
    net.eval()

    H = {m: class_means(net, m) for m in MODULI}
    d = H[MODULI[0]].shape[-1]

    # raw mean F(t) = mean_{m>t} xbar(t,m), t = 0..78 (paper: Ftilde)
    F = np.zeros((T, d), dtype=np.float64)
    for t in range(T):
        F[t] = np.mean([H[m][t] for m in MODULI if m > t], axis=0)
    Fbar = F.mean(0)
    Fc = F - Fbar  # centered clock (paper: F)

    # fixed coefficients  c_q - i s_q = (2/T) sum_t Fc(t) e^{-2 pi i q t/N}
    tt = np.arange(T)
    bar = {}
    for q in range(1, N // 2):
        bar[q] = (2.0 / T) * (Fc * np.exp(-2j * np.pi * q * tt / N)[:, None]).sum(0)

    # orthonormalized plane for a hand, plus its coefficient vectors
    def plane(q):
        c = np.real(bar[q])
        s = -np.imag(bar[q])
        u = c / np.linalg.norm(c)
        w = s - (s @ u) * u
        w = w / np.linalg.norm(w)
        return np.stack([u, w]), c, s

    # per-modulus Fourier modes: private bin p=1 and the two shared bins at 11/80 and 12/80
    modes = {}
    for m in MODULI:
        Y = H[m] - H[m].mean(0)
        s = np.arange(m)

        def coeff(p):
            C = (2.0 / m) * (Y * np.cos(2 * np.pi * p * s / m)[:, None]).sum(0)
            S = (2.0 / m) * (Y * np.sin(2 * np.pi * p * s / m)[:, None]).sum(0)
            return C, S

        modes[m] = {"1": coeff(1), "11": coeff(int(round(0.1375 * m))),
                    "12": coeff(int(round(0.15 * m)))}

    def ellipse(C, S, P, n=200):
        A = np.stack([C @ P.T, S @ P.T])            # [2, 2]
        th = np.linspace(0, 2 * np.pi, n)
        uv = np.stack([np.cos(th), np.sin(th)])     # [2, n]
        xy = A @ uv                                 # [2, n]
        return xy[0], xy[1]

    cmap = plt.get_cmap("viridis")
    hl = {40: "tab:red", 60: "tab:blue", 79: "tab:green"}
    # spread the three highlighted labels around their (concentric) ellipses
    label_angle = {40: 0.0, 60: 2.0 * np.pi / 3.0, 79: 4.0 * np.pi / 3.0}

    panels = [("$1/m$", "1", 1), ("$1/m$", "1", 2),
              ("$\\mathrm{round}(0.1375\\,m)$", "11", 11),
              ("$\\mathrm{round}(0.15\\,m)$", "12", 12)]

    fig, axes = plt.subplots(2, 2, figsize=(4.8, 4.3), constrained_layout=True)

    allxy = []
    for idx, (label, mode_key, q) in enumerate(panels):
        ri, ci = divmod(idx, 2)
        ax = axes[ri][ci]
        Pq, cq, sq = plane(q)

        # the hand itself, drawn in its own plane, in black
        xr, yr = ellipse(cq, sq, Pq)
        ax.plot(xr, yr, color="black", lw=1.8, zorder=6)

        # all 43 modes projected onto this hand's plane
        for m in MODULI:
            C, S = modes[m][mode_key]
            x, y = ellipse(C, S, Pq)
            ax.plot(x, y, color=cmap((m - 37) / 42), lw=0.5, alpha=0.35, zorder=3)
            allxy.append((x, y))

        # highlight m = 40, 60, 79, labels at well-separated angles
        for m in a.highlight:
            C, S = modes[m][mode_key]
            x, y = ellipse(C, S, Pq)
            ax.plot(x, y, color=hl.get(m, "tab:orange"), lw=1.6, zorder=5)
            A = np.stack([C @ Pq.T, S @ Pq.T])
            ang = label_angle.get(m, 0.0)
            pt = A @ np.array([np.cos(ang), np.sin(ang)])
            ax.annotate(f"$m={m}$", (pt[0], pt[1]), fontsize=8, color=hl.get(m, "tab:orange"),
                        fontweight="bold", textcoords="offset points", xytext=(4, 4))

        ax.set_title(f"{label} $\\to$ $q={q}$", fontsize=8)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])

    # common symmetric limits so ellipse sizes are comparable across panels
    lim = max(np.max(np.abs(np.asarray(allxy))), 1.0)
    for ax in axes.ravel():
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(37, 79))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes.ravel().tolist(), pad=0.02, shrink=0.95)
    cbar.set_label("modulus $m$", fontsize=9)
    cbar.ax.tick_params(labelsize=8)

    OUT.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"one_clock_many_windows.{ext}", dpi=200)
    print(f"written {OUT / 'one_clock_many_windows.png'}")
    net.cpu()


if __name__ == "__main__":
    main()
