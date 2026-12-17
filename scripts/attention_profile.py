r"""Which slot receives attention, as a function of the token in it.

Four panels, one run (Cfg1_s0 by default), modulus m = 60, read-out position 3, one curve per head:

  A  sweep the token in the a slot, b held at 30  ->  weight on the a slot
  B  sweep the token in the b slot, a held at 30  ->  weight on the b slot
  C  sweep the modulus itself, a = b = 20         ->  weight on the m slot
  D  sweep the token in the a slot, b held at 30  ->  weight on the m slot

In A and B the three operand-routing heads oscillate in the token value; the dashed line is a
single sinusoid, c0 + A cos(2 pi q a / m) + B sin(2 pi q a / m), with q chosen to maximise the
variance explained, and q is printed with the wavelength in tokens, m / q.  In D the
m-attending head rises monotonically instead: it takes weight from the operand slot as that
operand grows.

    python scripts/attention_profile.py
    python scripts/attention_profile.py --run Cfg2_s1 --m 60
"""
from __future__ import annotations

import argparse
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

import model as model_mod  # noqa: E402

EQ, POS, LO, HI = 80, 3, 37, 79
DEV = "cuda" if torch.cuda.is_available() else "cpu"
COLOURS = ["tab:red", "tab:blue", "tab:green", "tab:orange"]
OUT = HERE.parent / "figures"


@torch.no_grad()
def pattern(net, seq):
    keep: dict = {}
    net(torch.tensor(seq, device=DEV), keep)
    return keep["attn_pattern"].double().cpu().numpy()


def fit_sinusoid(f, m):
    """Best single sinusoid in the token value; returns (curve, q, share, wavelength)."""
    x = np.arange(len(f), dtype=float)
    qs = np.arange(0.2, 12.0, 0.01)
    amp = np.array([abs(np.sum((f - f.mean()) * np.exp(-2j * np.pi * q * x / m))) for q in qs])
    q = float(qs[int(np.argmax(amp))])
    c = 2 * np.pi * q * x / m
    w = np.linalg.lstsq(np.stack([np.ones_like(c), np.cos(c), np.sin(c)], 1), f, rcond=None)[0]
    fit = w[0] + w[1] * np.cos(c) + w[2] * np.sin(c)
    share = 1 - ((f - fit) ** 2).sum() / ((f - f.mean()) ** 2).sum()
    return fit, q, float(share), m / q


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="Cfg1_s0")
    ap.add_argument("--m", type=int, default=60)
    args = ap.parse_args()

    blob = torch.load(HERE.parent / "runs" / args.run / "ckpt.pt", map_location="cpu",
                      weights_only=False)
    net = model_mod.Transformer(model_mod.Config(**blob["cfg"])).to(DEV)
    net.load_state_dict(blob["sd"])
    net.eval()
    m = args.m
    H = net.blocks[0].attn.n_heads

    # A and D: sweep a with b fixed
    a = np.arange(m)
    pa = pattern(net, np.stack([a, np.full(m, 30), np.full(m, m), np.full(m, EQ)], 1))
    # B: sweep b with a fixed
    pa_fixed = np.full(m, 30)
    pb = pattern(net, np.stack([pa_fixed, a, np.full(m, m), np.full(m, EQ)], 1))
    # C: sweep the modulus with the operands fixed
    ms = np.arange(LO, HI + 1)
    pm = pattern(net, np.stack([np.full(len(ms), 20), np.full(len(ms), 20), ms,
                                np.full(len(ms), EQ)], 1))
    held = [int(v) for v in blob["meta"].get("held_out", [])]
    barred = [int(v) for v in blob["meta"].get("barred", [])]
    net.cpu()

    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.4))
    (axA, axB), (axC, axD) = axes

    lambdas = {}
    for h in range(H):
        axA.plot(a, pa[:, h, POS, 0], "-", color=COLOURS[h], lw=1.4, label=f"head {h}")
    for h in range(H):
        f = pa[:, h, POS, 0]
        fit, q, share, lam = fit_sinusoid(f, m)
        lambdas[h] = (q, share, lam)
        if share > 0.5:
            axA.plot(a, fit, ":", color=COLOURS[h], lw=1.6)
    axA.set_title("A   weight on the $a$ slot, sweeping $a$   ($b=30$, $m=%d$)" % m, fontsize=9)
    axA.set_xlabel("token in the $a$ slot", fontsize=9)
    axA.set_ylabel("attention weight at position 3", fontsize=9)

    for h in range(H):
        axB.plot(a, pb[:, h, POS, 1], "-", color=COLOURS[h], lw=1.4)
    for h in range(H):
        f = pb[:, h, POS, 1]
        fit, q, share, lam = fit_sinusoid(f, m)
        if share > 0.5:
            axB.plot(a, fit, ":", color=COLOURS[h], lw=1.6)
    axB.set_title("B   weight on the $b$ slot, sweeping $b$   ($a=30$, $m=%d$)" % m, fontsize=9)
    axB.set_xlabel("token in the $b$ slot", fontsize=9)

    for h in range(H):
        axC.plot(ms, pm[:, h, POS, 2], "o-", ms=2.6, lw=1.2, color=COLOURS[h])
    axC.set_title("C   weight on the $m$ slot, sweeping $m$   ($a=b=20$)", fontsize=9)
    axC.set_xlabel("modulus $m$", fontsize=9)
    axC.set_ylabel("attention weight at position 3", fontsize=9)
    axC.set_ylim(0, 1)
    if held:
        hstar = int(np.argmax(pm[:, :, POS, 2].mean(0)))
        idx = [int(np.where(ms == v)[0][0]) for v in held if v in ms]
        axC.plot(ms[idx], pm[idx, hstar, POS, 2], "o", ms=6.5, mfc="none",
                 mec="black", mew=1.1, label="held-out modulus")

    for h in range(H):
        axD.plot(a, pa[:, h, POS, 2], "-", color=COLOURS[h], lw=1.4)
    axD.set_title("D   weight on the $m$ slot, sweeping $a$   ($b=30$, $m=%d$)" % m, fontsize=9)
    axD.set_xlabel("token in the $a$ slot", fontsize=9)
    axD.set_ylim(0, 1)

    for ax in (axA, axB, axD):
        for v in barred:
            ax.axvline(v, color="0.35", lw=0.9, ls="--", zorder=1)
    for ax in axes.ravel():
        ax.grid(alpha=0.3)
        ax.set_xlim(-1, None)
        ax.tick_params(labelsize=8)
    axA.set_ylim(0, 1)
    axB.set_ylim(0, 1)
    handles = [plt.Line2D([], [], color=COLOURS[h], lw=1.4) for h in range(H)]
    labels = [f"head {h}" for h in range(H)]
    if held:
        handles.append(plt.Line2D([], [], marker="o", ls="", ms=6, mfc="none",
                                  mec="black", mew=1.1))
        labels.append("held-out modulus (panel C)")
    if barred:
        handles.append(plt.Line2D([], [], color="0.35", lw=0.9, ls="--"))
        labels.append("barred token " + ", ".join(str(v) for v in barred))
    fig.legend(handles, labels, fontsize=7.5, ncol=len(labels), loc="lower center",
               frameon=False, bbox_to_anchor=(0.5, 0.0))

    fig.suptitle(f"{args.run}, $m={m}$:  solid = measured,  dotted = one fitted sinusoid",
                 fontsize=9.5)
    fig.tight_layout(rect=[0, 0.045, 1, 0.96])
    OUT.mkdir(exist_ok=True)
    name = f"attention_profile_{args.run}"
    fig.savefig(OUT / f"{name}.png", dpi=170)
    fig.savefig(OUT / f"{name}.pdf")
    print(f"written {OUT / (name + '.png')}")
    print(f"  fitted wavelength, panel A (a slot): "
          + "  ".join(f"head {h}: {lam:.1f} tokens ({100 * sh:.0f}% explained)"
                      for h, (q, sh, lam) in lambdas.items()))
    if held:
        hstar = int(np.argmax(pm[:, :, POS, 2].mean(0)))
        w = pm[:, hstar, POS, 2]
        diffs = []
        for v in held:
            i = int(np.where(ms == v)[0][0])
            if 0 < i < len(ms) - 1:
                diffs.append(float(w[i] - 0.5 * (w[i - 1] + w[i + 1])))
        print(f"  weight on the m slot at held-out moduli, minus the mean of the two neighbours: "
              + " ".join(f"{d:+.2f}" for d in diffs) + f"   (mean {np.mean(diffs):+.3f})")
    print(f"  as cycles per modulus: "
          + "  ".join(f"head {h}: q={q:.2f}" for h, (q, sh, lam) in lambdas.items()))


if __name__ == "__main__":
    main()



