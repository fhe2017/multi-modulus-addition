r"""Taxonomy of the wrap errors on the SIGNED offset, so the two hypotheses separate.

For each wrong wrap pair record the signed offset from the correct answer

    e = pred - (a+b-m),

so that the correct answer sits at e = 0, a calibration error at |e| <= 2, and the un-reduced sum a+b at
e = +m.  We count the two hypotheses separately:

    failure to reduce :  |pred - (a+b)| <= 2      (equivalently |e - m| <= 2),
    calibration error  :  |pred - (a+b-m)| <= 2   (equivalently |e| <= 2),

which are disjoint for m >= 5.  The "elsewhere" bucket is what remains.  Because the vocabulary ends at
79, |pred-(a+b)| <= 2 is nonempty only for a+b <= 81, i.e. the failure-to-reduce mass is identified only
where the un-reduced sum is (nearly) a token; on deeper pairs it is folded into "elsewhere".

    python scripts/tab_wrap_error_taxonomy.py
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


@torch.no_grad()
def wrap_errors(net, m):
    """(signed offset e, a+b) for the wrong wrap pairs of modulus m."""
    idx = torch.arange(m * m, device=DEV)
    a, b = idx // m, idx % m
    seq = torch.stack([a, b, torch.full_like(a, m), torch.full_like(a, hw.EQU)], 1)
    pred = net(seq)[:, hw.POS, :80].argmax(-1)
    a, b = a.cpu().numpy(), b.cpu().numpy()
    s = a + b
    wrong = (s >= m) & ~(pred.cpu().numpy() == (s % m))
    e = pred.cpu().numpy()[wrong] - (s[wrong] - m)
    return e.astype(int), s[wrong].astype(int), m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["Cfg1_s0", "Cfg1_s1", "Cfg2_s1", "Cfg2_s2"])
    a = ap.parse_args()

    E, M = [], []
    for r in a.runs:
        blob = torch.load(hw.resolve(r) / "ckpt.pt", map_location="cpu", weights_only=False)
        net = model_mod.Transformer(model_mod.Config(**blob["cfg"])).to(DEV)
        net.load_state_dict(blob["sd"])
        net.eval()
        for m in sorted(int(x) for x in blob["meta"]["held_out"]):
            e, _, mm = wrap_errors(net, m)
            E.append(e)
            M.append(np.full(len(e), mm))
        net.cpu()

    E = np.concatenate(E).astype(int)
    M = np.concatenate(M).astype(int)

    f_unreduced = float((np.abs(E - M) <= 2).mean())
    f_calibration = float((np.abs(E) <= 2).mean())
    f_other = 1.0 - f_unreduced - f_calibration

    print("  wrong wrap pairs: %d" % len(E))
    print("    failure to reduce (|pred-(a+b)| <= 2)   : %.3f" % f_unreduced)
    print("    calibration error (|pred-(a+b-m)| <= 2) : %.3f" % f_calibration)
    print("    elsewhere                                : %.3f" % f_other)
    other = ~((np.abs(E) <= 2) | (np.abs(E - M) <= 2))
    if other.any():
        eo = E[other]
        print("    elsewhere: mean e = %.1f, median e = %.1f, e in [3, m-3] share = %.3f"
              % (eo.mean(), np.median(eo), float(((eo >= 3) & (eo <= M[other] - 3)).mean())))

    u = E / np.maximum(M, 1)
    OUT.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    ax.hist(u, bins=60, range=(-1.15, 1.35), color="tab:blue", alpha=0.9, rwidth=0.92)
    ax.axvline(0.0, color="tab:green", lw=1.0, ls="-")
    ax.axvline(1.0, color="tab:red", lw=1.0, ls="--")
    ax.text(0.02, 0.92, "correct\n$e=0$", transform=ax.transAxes, fontsize=8, color="tab:green", va="top")
    ax.text(0.92, 0.92, "un-reduced\nsum $e=m$", transform=ax.transAxes, fontsize=8,
            color="tab:red", va="top", ha="right")
    ax.set_xlabel("signed offset  $(\\mathrm{pred}-(a+b-m))\\,/\\,m$")
    ax.set_ylabel("count (wrong wrap pairs)")
    ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(OUT / "wrap_error_hist.png", dpi=160)
    fig.savefig(OUT / "wrap_error_hist.pdf")
    print("  written %s" % (OUT / "wrap_error_hist.png"))


if __name__ == "__main__":
    main()
