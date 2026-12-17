r"""Sweep the modulus-value ablation factor c and report how the two reference properties depend on it.

The paper uses c = 0.75 (``SCALE`` in tab_cone_membership.py): the modulus slot's value is
replaced by 0.75 * v_bar, with v_bar the average value over the trained moduli.  Here we vary
c and, on the no-wrap pairs of the withheld moduli, report for each c:

    cone rate  : fraction of pairs with argmax z_abl(c) == a+b, i.e. z_abl(c) in D_{a+b}
    mean cos   : mean of cos(z - z_int, z_abl(c) - z_int) over centred/unit-normalised logits
    mean t     : mean projection parameter <z~-z~_int, z~_abl-z~_int> / ||z~_abl-z~_int||^2

These are exactly the two properties the factor is chosen to control (Tables
tab:cone-membership and tab:displacement).  This script answers "what happens when c is too
small": as c -> 0 the ablated readout should leave the exact-sum cone and the mean cosine
should drop (possibly change sign), so the convexity argument of the no-wrap side would fail.

It reuses the model/ablation machinery of tab_cone_membership.py (``load``, ``Measurer``,
``value``, ``logits``) and the ``unit_centred`` normalisation of tab_displacement.py.

Usage:
    python scripts/sweep_ablation_factor.py
    python scripts/sweep_ablation_factor.py --runs Cfg1_s0 --factors 0 0.25 0.5 0.75 1.0
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent      # draft/scripts
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import tab_cone_membership as cm            # noqa: E402
import tab_displacement as disp             # noqa: E402

DEFAULT_RUNS = ["Cfg1_s0", "Cfg1_s1", "Cfg2_s1", "Cfg2_s2"]
DEFAULT_FACTORS = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]


def sweep(tag: str, factors: list[float]):
    net, trained, held = cm.load(tag)
    ms = cm.Measurer(net)
    vbar = np.mean(np.stack([ms.value(m) for m in trained]), axis=0)   # raw mean value, no factor

    # no-wrap pairs over the withheld moduli, on the same grid as tab_cone_membership
    pairs = []
    for m in held:
        if m - 1 not in trained or m + 1 not in trained:
            continue
        for a in range(0, m, 2):
            for b in range(0, m, 5):
                if a + b < m:
                    pairs.append((a, b, m))

    # z and z_int are independent of c, so compute them once
    zs, zis = [], []
    for (a, b, m) in pairs:
        zs.append(ms.logits(a, b, m))
        zis.append(0.5 * (ms.logits(a, b, m - 1) + ms.logits(a, b, m + 1)))
    zs = np.stack(zs)
    zis = np.stack(zis)

    rows = []
    for c in factors:
        v = c * vbar
        ok = 0
        cos_list, t_list = [], []
        for (a, b, m), z, zi in zip(pairs, zs, zis):
            za = ms.logits(a, b, m, repl=v)
            ok += int(np.argmax(za) == a + b)
            u = disp.unit_centred(z) - disp.unit_centred(zi)
            w = disp.unit_centred(za) - disp.unit_centred(zi)
            wn2 = float(w @ w)
            denom = float(np.linalg.norm(u) * np.linalg.norm(w))
            cos_list.append(float(u @ w) / denom if denom > 1e-30 else 0.0)
            t_list.append(float(u @ w) / wn2 if wn2 > 1e-30 else 0.0)
        n = len(pairs)
        rows.append((c, 100.0 * ok / n, float(np.mean(cos_list)), float(np.mean(t_list)), n))
    net.cpu()
    return rows, len(held)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=DEFAULT_RUNS)
    ap.add_argument("--factors", type=float, nargs="+", default=DEFAULT_FACTORS)
    a = ap.parse_args()

    print("\n  ablation-factor sweep: how c = factor * v_bar moves the ablated readout")
    print("  (no-wrap pairs, withheld moduli; the paper uses c = 0.75)")
    for tag in a.runs:
        rows, nheld = sweep(tag, a.factors)
        print("\n    %-8s  (%d withheld moduli, %d pairs)" % (tag, nheld, rows[0][4]))
        print("      %9s  %11s  %10s  %10s" % ("factor c", "cone rate %", "mean cos", "mean t"))
        for c, rate, cos, t, n in rows:
            print("      %9.2f  %10.1f  %+10.3f  %+10.3f" % (c, rate, cos, t))
    print("\n  note: 'cone rate' is P(z_abl(c) in D_{a+b}); the argument needs it high AND mean cos > 0.")


if __name__ == "__main__":
    main()
