r"""bound^* for the 2x2 margin table (tab:margin-bound-2x2), grid sample.

Same pair sample as tab_margin_bound_wrap.py (a,b < m with strides 3 and 4), split by {withheld,
trained} x {no-wrap, wrap}.  For each pair with correct answer c = (a+b) mod m we compute

    bound^* = min{ mu(z_t) + (r_c - r_{i*}),  min_{i != i*, c} (z_t,c - z_t,i) - delta_s(r) },

where i* attains mu(z_t), and report the fraction with bound^* > 0 alongside the old delta_s bound.

    python scripts/tab_boundstar_2x2.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import tab_cone_membership as cm  # noqa: E402
from tab_margin_bound_wrap import DEFAULT_RUNS, logits_batch  # noqa: E402


def margin(x, c):
    return float(x[c] - np.delete(x, c).max())


def bound_star(zt, r, c):
    gaps = zt[c] - zt
    gaps[c] = np.inf
    i_star = int(np.argmin(gaps))
    mu_zt = float(gaps[i_star])
    second_min = float(np.delete(gaps, i_star).min())
    dr = np.abs(r - r[c])
    dr[c] = -1.0
    delta_s = dr.max()
    return min(mu_zt + (r[c] - r[i_star]), second_min - delta_s)


def measure(tag, ka=3, kb=4):
    net, trained, held = cm.load(tag)
    ms = cm.Measurer(net)
    vbar = cm.SCALE * np.mean(np.stack([ms.value(m) for m in trained]), axis=0)
    out = {}
    for name, moduli in (("withheld", held), ("trained", [m for m in trained if 37 < m < 79])):
        res = {w: dict(old=0, bstar=0, n=0) for w in (0, 1)}
        for m in moduli:
            lo = max(t for t in trained if t < m)
            hi = min(t for t in trained if t > m)
            aa = np.arange(0, m, ka)
            bb = np.arange(0, m, kb)
            A, B = np.meshgrid(aa, bb, indexing="ij")
            A, B = A.ravel(), B.ravel()
            S = A + B
            wrap = (S >= m).astype(int)
            c = S % m
            z = logits_batch(ms, A, B, m)
            za = logits_batch(ms, A, B, m, repl=vbar)
            zlo = logits_batch(ms, A, B, lo)
            zhi = logits_batch(ms, A, B, hi)
            zi = ((hi - m) * zlo + (m - lo) * zhi) / (hi - lo)
            d = za - zi
            t = ((z - zi) * d).sum(1) / (d * d).sum(1)
            zt = zi + t[:, None] * d
            r = z - zt
            for i in range(len(A)):
                cc = c[i]
                w = wrap[i]
                dr = np.abs(r[i] - r[i][cc])
                dr[cc] = -1.0
                old = margin(zt[i], cc) - dr.max()
                bstar = bound_star(zt[i], r[i], cc)
                res[w]["old"] += old > 0
                res[w]["bstar"] += bstar > 0
                res[w]["n"] += 1
        out[name] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=DEFAULT_RUNS)
    args = ap.parse_args()
    print("\n  bound^* for the 2x2 table (grid sample)")
    print("     run        set        wrap   old(delta_s)>0  bound^*>0    n")
    rows = {}
    for tag in args.runs:
        r = measure(tag)
        rows[tag] = r
        for name in ("withheld", "trained"):
            for w, lab in ((0, "nowrap"), (1, "wrap  ")):
                v = r[name][w]
                print("    %-9s  %-9s  %-7s %.3f           %.3f      %6d"
                      % (tag, name, lab, v["old"] / v["n"], v["bstar"] / v["n"], v["n"]))
    print("\n  LaTeX rows  (run, set, nowrap old, nowrap bstar, wrap old, wrap bstar)")
    for tag in args.runs:
        for name in ("withheld", "trained"):
            r = rows[tag][name]
            print("  %s & %s & %.3f & %.3f & %.3f & %.3f \\\\"
                  % (tag.replace("_", r"\_"), name,
                     r[0]["old"] / r[0]["n"], r[0]["bstar"] / r[0]["n"],
                     r[1]["old"] / r[1]["n"], r[1]["bstar"] / r[1]["n"]))


if __name__ == "__main__":
    main()
