r"""The margin bound of Appendix app:margin, measured per pair on the checkpoints.

For a no-wrap pair (a+b < m) write

    z = z_int + s (z_abl - z_int) + r,      r perpendicular to (z_abl - z_int),

where z is the actual logits, z_int the midpoint of the bracketing trained moduli, and z_abl the logits with the
modulus value replaced by 0.75 * v_bar.  With the margin mu(x) = min_{i != a+b} (x_{a+b} - x_i), which is concave,

    mu(z) >= (1-s) mu_int + s mu_abl - sqrt(2) ||r||,

and the right-hand side is the bound reported here.  Fractions are over sampled no-wrap pairs, per run and per
modulus set (withheld or trained).

    python scripts/tab_margin_bound.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import tab_cone_membership as cm  # noqa: E402

PAIRS = [(a, b) for a in range(0, 37, 3) for b in range(0, 37, 4)]   # legal at every modulus
DEFAULT_RUNS = ["Cfg1_s0", "Cfg1_s1", "Cfg2_s1", "Cfg2_s2"]


def margin(x, c):
    """mu(x) = min over the other answers of x_c - x_i."""
    others = np.delete(x, c)
    return float(x[c] - others.max())


def measure(tag):
    net, trained, held = cm.load(tag)
    ms = cm.Measurer(net)
    vbar = cm.SCALE * np.mean(np.stack([ms.value(m) for m in trained]), axis=0)
    out = {}
    for name, moduli in (("withheld", held), ("trained", [m for m in trained if 37 < m < 79])):
        pos = pos_exact = mi_le0 = proj_ok = ball_neg = bstar = correct = n = 0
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
                s = float((z - zi) @ d / (d @ d))
                r = (z - zi) - s * d
                z_proj = zi + s * d
                dr = np.abs(r - r[c])
                dr[c] = -1.0
                exact = margin(z_proj, c) - dr.max()
                bound = margin(z_proj, c) - 2.0 * np.abs(r).max()
                gaps = z_proj[c] - z_proj
                gaps[c] = np.inf
                i_star = int(np.argmin(gaps))
                mu_zt = float(gaps[i_star])
                second_min = float(np.delete(gaps, i_star).min())
                bound_star = min(mu_zt + (r[c] - r[i_star]), second_min - dr.max())
                ok = int(np.argmax(z)) == c
                pos += bound > 0
                pos_exact += exact > 0
                proj_ok += int(np.argmax(z_proj)) == c
                mi = margin(zi, c)
                mi_le0 += mi <= 0
                ball_neg += mi - np.sqrt(2.0) * np.linalg.norm(z - zi) < 0
                bstar += bound_star > 0
                correct += ok
                n += 1
        out[name] = (pos / max(n, 1), pos_exact / max(n, 1), mi_le0 / max(n, 1), proj_ok / max(n, 1),
                     ball_neg / max(n, 1), bstar / max(n, 1), correct / max(n, 1), n)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=DEFAULT_RUNS)
    args = ap.parse_args()
    print("\n  margin bound of the appendix, over sampled no-wrap pairs")
    print("     run        set        2|r|inf>0   exact>0   mu_int<=0   ball<0    bound*>0   no-wrap acc   n")
    rows = {}
    for tag in args.runs:
        r = measure(tag)
        rows[tag] = r
        for name in ("withheld", "trained"):
            v = r[name]
            print("    %-9s  %-9s  %.3f       %.3f     %.3f       %.3f     %.3f             %.3f         %4d"
                  % (tag, name, v[0], v[1], v[2], v[3], v[4], v[5], v[6]))
    print("\n  LaTeX rows  (run, set, bound>0, mu_int<=0, P(z_t in D_s), ball<0, bound*>0, acc)")
    for tag in args.runs:
        for name in ("withheld", "trained"):
            v = rows[tag][name]
            print("  %s & %s & %.3f & %.3f & %.3f & %.3f & %.3f & %.3f \\\\"
                  % (tag.replace("_", r"\_"), name, v[1], v[2], v[3], v[4], v[5], v[6]))


if __name__ == "__main__":
    main()






