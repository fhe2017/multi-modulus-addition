r"""Compare the delta_s-seminorm bound with a sharper split bound.

Write z = z_t + r with r perp to d = z_abl - z_int, and let s be the answer.  Let i* be the index at
which mu(z_t) = min_{i != s} (z_t,s - z_t,i) is attained.  Then

    z_s - z_{i*} = mu(z_t) + (r_s - r_{i*})                          (exact, at the minimizer),
    z_s - z_i    >= z_t,s - z_t,i - delta_s(r)   for  i != i*, s.

Hence, splitting the min over i != s into i* and the rest,

    mu(z) >= min{ mu(z_t) + (r_s - r_{i*}),  min_{i != i*, s} (z_t,s - z_t,i) - delta_s(r) }.

This "split" bound is >= the old bound mu(z_t) - delta_s(r) (both terms dominate it), so it is never
looser.  Reported per run and set: the positivity rate of each bound, and which is larger.

    python scripts/tab_margin_bound_sharp.py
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

PAIRS = [(a, b) for a in range(0, 37, 3) for b in range(0, 37, 4)]
DEFAULT_RUNS = ["Cfg1_s0", "Cfg1_s1", "Cfg2_s1", "Cfg2_s2"]
N = 80


def measure(tag):
    net, trained, held = cm.load(tag)
    ms = cm.Measurer(net)
    vbar = cm.SCALE * np.mean(np.stack([ms.value(m) for m in trained]), axis=0)
    out = {}
    for name, moduli in (("withheld", held), ("trained", [m for m in trained if 37 < m < 79])):
        old_pos = split_pos = n = 0
        split_better = old_better = 0
        old_sum = split_sum = 0.0
        for m in moduli:
            lo = max(t for t in trained if t < m)
            hi = min(t for t in trained if t > m)
            for (a, b) in PAIRS:
                if a >= lo or b >= lo:
                    continue
                s_ = a + b
                if s_ >= m:
                    continue
                c = s_ % m
                z = ms.logits(a, b, m)
                za = ms.logits(a, b, m, repl=vbar)
                zi = ((hi - m) * ms.logits(a, b, lo) + (m - lo) * ms.logits(a, b, hi)) / (hi - lo)
                d = za - zi
                t = float((z - zi) @ d / (d @ d))
                zt = zi + t * d
                r = z - zt

                gaps = zt[c] - zt                     # [N], gaps[c] = 0
                gaps[c] = np.inf                      # exclude c
                i_star = int(np.argmin(gaps))
                mu_zt = float(gaps[i_star])

                dr = np.abs(r - r[c])
                dr[c] = -1.0
                delta_s = dr.max()

                # old bound
                old = mu_zt - delta_s

                # split bound
                term1 = mu_zt + (r[c] - r[i_star])
                second_min = float(np.delete(gaps, i_star).min())
                term2 = second_min - delta_s
                split = min(term1, term2)

                old_pos += old > 0
                split_pos += split > 0
                split_better += split > old
                old_better += old > split
                old_sum += old
                split_sum += split
                n += 1
        out[name] = (old_pos / n, split_pos / n, old_sum / n, split_sum / n,
                     split_better / n, old_better / n, n)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=DEFAULT_RUNS)
    args = ap.parse_args()
    print("\n  no-wrap: old (delta_s) vs split bound")
    print("     run        set        old>0   split>0  mean old   mean split  split>old  old>split   n")
    for tag in args.runs:
        r = measure(tag)
        for name in ("withheld", "trained"):
            v = r[name]
            print("    %-9s  %-9s  %.3f   %.3f    %7.3f    %7.3f     %.3f     %.3f    %4d"
                  % (tag, name, v[0], v[1], v[2], v[3], v[4], v[5], v[6]))


if __name__ == "__main__":
    main()
