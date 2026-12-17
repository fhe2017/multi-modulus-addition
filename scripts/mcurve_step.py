r"""Step size along the modulus direction, for three fixed operand pairs, raw and fitted.

The m-curve of a pair (a, b) is the family z(a, b, m) as m varies over 37..79.  Its step at m is the Euclidean
distance ||z(a, b, m+1) - z(a, b, m)|| in logit space, the same unit as the "one step" used for the fitted
curves elsewhere in the paper.

Each m-curve is also fitted by the Fourier curve with linear drift used in the paper,

    c(t) = a_0 + d t + sum_{p in S} [ A_p cos(2 pi p t / L) + B_p sin(2 pi p t / L) ],   t = m - 37,  L = 43,

with the index set S taken from the frequencies of largest share and |S| chosen to minimise the leave-one-out
distance.  The step of the fitted curve is ||c(t+1) - c(t)||, drawn dashed in the same colour, so the raw and
fitted steps can be compared point by point.

For a + b below the window the answer is a + b at every m, so the whole m-curve stays inside one dominance
cone; for a + b inside the window the answer is a + b - m below it and changes at every step, so the step
there also measures the jump between adjacent cones.

    python scripts/mcurve_step.py
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".mplcache"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import model as model_mod  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"

EQU, POS = 80, 3
RUN = "Cfg3_s0"
PAIRS = [(5, 7), (13, 18), (25,30), (35, 36)]
LO, HI = 37, 79
L = HI - LO + 1


def resolve(tag):
    for base in (HERE.parent / "runs", HERE.parent / "runs_archive"):
        if (base / tag).is_dir():
            return base / tag
    raise SystemExit(f"no such run: {tag}")


@torch.no_grad()
def logits(net, a, b, m):
    tok = torch.tensor([[a, b, m, EQU]], device=DEV)
    return net(tok)[0, POS, :].cpu().numpy()


def design(t, S):
    cols = [np.ones_like(t, dtype=float), np.asarray(t, dtype=float)]
    for p in S:
        cols.append(np.cos(2 * np.pi * p * np.asarray(t) / L))
        cols.append(np.sin(2 * np.pi * p * np.asarray(t) / L))
    return np.column_stack(cols)


def fit(Y, t, S):
    X = design(t, S)
    coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
    return coef


def loo_rms(Y, t, S):
    X = design(t, S)
    h = np.einsum("ij,jk,ik->i", X, np.linalg.pinv(X.T @ X), X)
    res = Y - X @ np.linalg.lstsq(X, Y, rcond=None)[0]
    d = res / (1 - h)[:, None]
    return float(np.sqrt((d ** 2).sum(1).mean()))


blob = torch.load(resolve(RUN) / "ckpt.pt", map_location="cpu", weights_only=False)
net = model_mod.Transformer(model_mod.Config(**blob["cfg"])).to(DEV)
net.load_state_dict(blob["sd"])
net.eval()

t_all = np.arange(L)
ms = np.arange(LO, HI)
print("\n  %s: step ||z(a,b,m+1) - z(a,b,m)|| along the modulus direction, raw and fitted" % RUN)
store = {}
for a, b in PAIRS:
    Z = np.stack([logits(net, a, b, m) for m in np.arange(LO, HI + 1)])[:, :80]
    raw = np.linalg.norm(np.diff(Z, axis=0), axis=1)
    # the frequencies of largest share, then |S| by leave-one-out
    F = np.fft.rfft(Z - Z.mean(0), axis=0)
    amp = np.array([np.sqrt((np.abs(F[q]) ** 2).sum()) for q in range(1, F.shape[0])])
    order = np.argsort(-amp) + 1
    best = (np.inf, None)
    for k in range(0, 13):
        S = order[:k]
        d = loo_rms(Z, t_all, S)
        if d < best[0]:
            best = (d, tuple(S))
    S = best[1]
    coef = fit(Z, t_all, S)
    tt = np.arange(L - 1)
    c0 = design(tt, S) @ coef
    c1 = design(tt + 1, S) @ coef
    fitstep = np.linalg.norm(c1 - c0, axis=1)
    store[(a, b)] = (raw, fitstep)
    print("\n  (%d, %d), a+b = %d, |S| = %d, LOO distance %.3f"
          % (a, b, a + b, len(S), best[0]))
    print("    raw    " + " ".join("%5.2f" % x for x in raw))
    print("    fitted " + " ".join("%5.2f" % x for x in fitstep))
    print("    first/last: raw %.2f, fitted %.2f" % (raw[0] / raw[-1], fitstep[0] / fitstep[-1]))

fig, ax = plt.subplots(figsize=(4.9, 2.9))
cols = ["tab:blue", "tab:red", "tab:olive", "tab:green"]
for (a, b), col in zip(PAIRS, cols):
    raw, fitstep = store[(a, b)]
    ax.plot(ms, raw, "-o", ms=2.4, lw=1.2, color=col,
            label="$a,b=%d,%d$  ($a{+}b=%d$)" % (a, b, a + b))
    ax.plot(ms, fitstep, "--", lw=1.3, color=col, alpha=0.95)
ax.set_xlabel("modulus $m$", fontsize=7)
ax.set_ylabel(r"$\Vert z(a,b,m+1)-z(a,b,m)\Vert$", fontsize=7)
ax.set_yscale("log")
ax.yaxis.set_major_locator(mticker.FixedLocator([1, 1.5, 2, 3, 5, 10, 20, 30, 50]))
ax.yaxis.set_minor_locator(mticker.NullLocator())
ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
ax.legend(fontsize=6, loc="upper right")
ax.grid(alpha=0.3)
ax.tick_params(labelsize=6)
fig.tight_layout()
OUT = HERE.parent / "figures"
OUT.mkdir(exist_ok=True)
fig.savefig(OUT / "mcurve_step.png", dpi=300)
fig.savefig(OUT / "mcurve_step.pdf")
print("\n  written %s" % (OUT / "mcurve_step.png"))



