r"""Wrap accuracy against the wrap depth d = a+b-m, unconfounded.

The naive depth axis confounds two things: (i) composition -- deep d only arises from large moduli, whose
mean wrap accuracy differs; (ii) the plain-adder fallback -- outputting a+b is representable only for
a+b <= 79, i.e. d <= 79-m.  This script therefore reports the wrap accuracy per modulus, split by whether
a+b <= 79, and plots the depth curve in the two strata separately.

    python scripts/tab_wrap_depth.py
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
DRAFT = HERE.parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".mplcache"))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import model as model_mod  # noqa: E402
import tab_heldout_wrap as hw  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
OUT = DRAFT / "figures"
BIN = 6


@torch.no_grad()
def wrap_grid(net, m):
    """(a+b, correctness) for the wrap pairs of modulus m."""
    idx = torch.arange(m * m, device=DEV)
    a, b = idx // m, idx % m
    seq = torch.stack([a, b, torch.full_like(a, m), torch.full_like(a, hw.EQU)], 1)
    pred = net(seq)[:, hw.POS, :80].argmax(-1)
    a, b = a.cpu().numpy(), b.cpu().numpy()
    s = a + b
    wrap = s >= m
    ok = (pred.cpu().numpy() == (s % m)) & wrap
    return s[wrap], ok[wrap]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["Cfg1_s0", "Cfg1_s1", "Cfg2_s1", "Cfg2_s2"])
    a = ap.parse_args()

    per_mod = {}
    hist = {0: {}, 1: {}}   # stratum 0 = a+b <= 79, 1 = a+b > 79, keyed by depth d
    for r in a.runs:
        blob = torch.load(hw.resolve(r) / "ckpt.pt", map_location="cpu", weights_only=False)
        net = model_mod.Transformer(model_mod.Config(**blob["cfg"])).to(DEV)
        net.load_state_dict(blob["sd"])
        net.eval()
        for m in sorted(int(x) for x in blob["meta"]["held_out"]):
            s, ok = wrap_grid(net, m)
            d = s - m
            strat = (s > 79).astype(int)
            per_mod.setdefault(m, [0, 0, 0, 0])   # ok<=79, n<=79, ok>79, n>79
            per_mod[m][0] += int(ok[strat == 0].sum()); per_mod[m][1] += int((strat == 0).sum())
            per_mod[m][2] += int(ok[strat == 1].sum()); per_mod[m][3] += int((strat == 1).sum())
            for st in (0, 1):
                for dd, o in zip(d[strat == st], ok[strat == st]):
                    hist[st].setdefault(int(dd), [0, 0])
                    hist[st][int(dd)][1] += 1
                    hist[st][int(dd)][0] += int(o)
        net.cpu()

    print("\n  per-modulus wrap accuracy, split by whether a+b <= 79")
    print("     m    all     a+b<=79   a+b>79    (n<=79, n>79)")
    for m in sorted(per_mod):
        o0, n0, o1, n1 = per_mod[m]
        print("    %3d   %.3f   %.3f     %.3f    (%d, %d)"
              % (m, (o0 + o1) / (n0 + n1), o0 / max(n0, 1), o1 / max(n1, 1), n0, n1))

    max_d = max(max(hist[0]), max(hist[1]))
    OUT.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    for st, colour, lab in ((0, "tab:blue", "$a+b \\leq 79$"), (1, "tab:red", "$a+b > 79$")):
        xs, ys = [], []
        for k in range(0, max_d + 1, BIN):
            lo, hi = k, min(k + BIN - 1, max_d)
            c = sum(hist[st].get(dd, [0, 0])[0] for dd in range(lo, hi + 1))
            t = sum(hist[st].get(dd, [0, 0])[1] for dd in range(lo, hi + 1))
            if t:
                xs.append((lo + hi) / 2)
                ys.append(100 * c / t)
        ax.plot(xs, ys, "-o", ms=4, lw=1.2, color=colour, label=lab)
    ax.set_xlabel("wrap depth  $a+b-m$")
    ax.set_ylabel("wrap accuracy (%)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax.set_ylim(-2, 102)
    fig.tight_layout()
    fig.savefig(OUT / "wrap_depth.png", dpi=160)
    fig.savefig(OUT / "wrap_depth.pdf")
    print("  written %s" % (OUT / "wrap_depth.png"))


if __name__ == "__main__":
    main()
