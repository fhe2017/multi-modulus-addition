r"""The modulus-attention ablation of \S\ref{subsec:ablation} run on WRAP pairs:
what does the ablated readout output?

The no-wrap ablation shows the ablated model returns the un-reduced sum a+b.  On wrap pairs
that is a different statement: the correct answer is a+b-m, and for a+b >= 80 the sum a+b is not even a
token (the cones are D_0..D_79).  This script tabulates, over the wrap pairs of the withheld moduli, the
ablated prediction pred_abl against both a+b (where <= 79) and a+b-m, split by whether a+b <= 79.

    python scripts/tab_ablation_wrap.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import tab_cone_membership as cm          # noqa: E402
import tab_margin_bound_wrap as mbw       # noqa: E402  (reuses logits_batch and margin)

DEFAULT_RUNS = ["Cfg1_s0", "Cfg1_s1", "Cfg2_s1", "Cfg2_s2"]


def measure(tag):
    net, trained, held = cm.load(tag)
    ms = cm.Measurer(net)
    vbar = cm.SCALE * np.mean(np.stack([ms.value(m) for m in trained]), axis=0)
    acc = dict(le=dict(eq_sum=0, eq_corr=0, n=0), gt=dict(eq_corr=0, top=0, sum_pred=0, n=0))
    for m in held:
        aa, bb = np.meshgrid(np.arange(m), np.arange(m), indexing="ij")
        a, b = aa.ravel().astype(np.int64), bb.ravel().astype(np.int64)
        S = a + b
        wrap = S >= m
        aw, bw, sw = a[wrap], b[wrap], S[wrap]
        zabl = mbw.logits_batch(ms, aw, bw, m, repl=vbar)
        pred = zabl.argmax(1)
        corr = sw - m
        le = sw <= 79
        gt = ~le
        acc["le"]["eq_sum"] += int((pred[le] == sw[le]).sum())
        acc["le"]["eq_corr"] += int((pred[le] == corr[le]).sum())
        acc["le"]["n"] += int(le.sum())
        acc["gt"]["eq_corr"] += int((pred[gt] == corr[gt]).sum())
        acc["gt"]["top"] += int((pred[gt] >= 77).sum())
        acc["gt"]["sum_pred"] += int(pred[gt].sum())
        acc["gt"]["n"] += int(gt.sum())
    return acc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=DEFAULT_RUNS)
    a = ap.parse_args()

    tot = dict(le=dict(eq_sum=0, eq_corr=0, n=0), gt=dict(eq_corr=0, top=0, sum_pred=0, n=0))
    print("\n  ablated prediction on wrap pairs of the withheld moduli")
    print("     run         a+b<=79: P(ab=ab)  P(ab=a+b-m)   a+b>79: P(ab=a+b-m)  P(pred>=77)  mean pred")
    for tag in a.runs:
        r = measure(tag)
        for k in tot:
            for q in tot[k]:
                tot[k][q] += r[k][q]
        le, gt = r["le"], r["gt"]
        print("    %-9s   %.3f    %.3f          %.3f        %.3f        %.2f"
              % (tag, le["eq_sum"] / le["n"], le["eq_corr"] / le["n"],
                 gt["eq_corr"] / gt["n"], gt["top"] / gt["n"], gt["sum_pred"] / gt["n"]))
    le, gt = tot["le"], tot["gt"]
    print("\n  pooled")
    print("    a+b <= 79 : P(pred_abl = a+b) = %.3f,  P(pred_abl = a+b-m) = %.3f   (n=%d)"
          % (le["eq_sum"] / le["n"], le["eq_corr"] / le["n"], le["n"]))
    print("    a+b >  79 : P(pred_abl = a+b-m) = %.3f,  P(pred_abl >= 77) = %.3f,  mean pred = %.2f   (n=%d)"
          % (gt["eq_corr"] / gt["n"], gt["top"] / gt["n"], gt["sum_pred"] / gt["n"], gt["n"]))


if __name__ == "__main__":
    main()
