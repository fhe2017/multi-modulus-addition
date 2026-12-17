r"""Per-run quantities for the no-wrap vs wrap mechanism table (tab:wrap-mechanism).

For a pair with answer index s = (a+b) mod m, write z = z_int + t (z_abl - z_int) + r with r perp to
d = z_abl - z_int, and z_t = (1-t) z_int + t z_abl the projection point.  Reported per run, per modulus
set, for no-wrap and wrap (combined) pairs:

    P(z_int in D_s), P(z_abl in D_s), P(z_t in D_s), mean |r|,
    bound>0  (the delta_s-seminorm bound of eq:marginbound),
    destroy  = z_t in D_s but z not in D_s,
    rescue   = z_t not in D_s but z in D_s,
    accuracy = z in D_s.

    python scripts/tab_wrap_cone_geometry.py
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

KEYS = (("nowrap", "all"), ("wrap", "le79"), ("wrap", "gt79"))


def margin(x, c):
    others = np.delete(x, c)
    return float(x[c] - others.max())


def stat():
    return dict(n=0, zint_ok=0, zint_succ=0, abl_c=0, seg_ok=0, seg_succ=0,
                r_sum=0.0, bound_ok=0, destroy=0, rescue=0, corr=0)


def merge(a, b):
    return {k: a[k] + b[k] for k in a}


def measure(tag, ka=3, kb=4):
    net, trained, held = cm.load(tag)
    ms = cm.Measurer(net)
    vbar = cm.SCALE * np.mean(np.stack([ms.value(m) for m in trained]), axis=0)
    out = {}
    for name, moduli in (("withheld", held), ("trained", [m for m in trained if 37 < m < 79])):
        S = {k: stat() for k in KEYS}
        for m in moduli:
            lo = max(t for t in trained if t < m)
            hi = min(t for t in trained if t > m)
            aa = np.arange(0, m, ka)
            bb = np.arange(0, m, kb)
            A, B = np.meshgrid(aa, bb, indexing="ij")
            A, B = A.ravel(), B.ravel()
            Sm = A + B
            c = Sm % m
            z = logits_batch(ms, A, B, m)
            za = logits_batch(ms, A, B, m, repl=vbar)
            zlo = logits_batch(ms, A, B, lo)
            zhi = logits_batch(ms, A, B, hi)
            zi = ((hi - m) * zlo + (m - lo) * zhi) / (hi - lo)
            d = za - zi
            t = ((z - zi) * d).sum(1) / (d * d).sum(1)
            p = zi + t[:, None] * d              # projection point z_t
            r = z - p                             # residual
            rnorm = np.linalg.norm(r, axis=1)
            for i in range(len(A)):
                cc = c[i]
                p_corr = int(np.argmax(p[i])) == cc
                z_corr = int(np.argmax(z[i])) == cc
                dr = np.abs(r[i] - r[i][cc])
                dr[cc] = -1.0
                bound_ok = (margin(p[i], cc) - dr.max()) > 0
                if Sm[i] < m:
                    key = ("nowrap", "all")
                elif Sm[i] <= 79:
                    key = ("wrap", "le79")
                else:
                    key = ("wrap", "gt79")
                st = S[key]
                st["n"] += 1
                zi_corr = int(np.argmax(zi[i])) == cc
                st["zint_ok"] += zi_corr
                st["zint_succ"] += zi_corr and z_corr
                st["abl_c"] += int(np.argmax(za[i])) == cc
                st["seg_ok"] += p_corr
                st["seg_succ"] += p_corr and z_corr
                st["r_sum"] += rnorm[i]
                st["bound_ok"] += bound_ok
                st["destroy"] += (p_corr and not z_corr)
                st["rescue"] += (not p_corr and z_corr)
                st["corr"] += z_corr
        out[name] = S
    return out


def q(st):
    n = st["n"]
    if n == 0:
        return None
    return (st["zint_ok"] / n, st["abl_c"] / n, st["seg_ok"] / n, st["r_sum"] / n,
            st["bound_ok"] / n, st["destroy"] / n, st["rescue"] / n, st["corr"] / n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=DEFAULT_RUNS)
    args = ap.parse_args()
    rows = {}
    for tag in args.runs:
        rows[tag] = measure(tag)

    labels = ["P(z_int in D_s)", "P(z_abl in D_s)", "P(z_t in D_s)", "mean |r|",
              "bound>0", "destroy", "rescue", "accuracy"]
    print("\n  per-run (withheld), no-wrap | wrap, 4 runs")
    for qi, lab in enumerate(labels):
        nw = [q(rows[tag]["withheld"][("nowrap", "all")]) for tag in args.runs]
        wr = [q(merge(rows[tag]["withheld"][("wrap", "le79")],
                      rows[tag]["withheld"][("wrap", "gt79")])) for tag in args.runs]
        if qi == 3:
            vals = ["%.1f" % v[qi] for v in nw] + ["%.1f" % v[qi] for v in wr]
        else:
            vals = ["%.3f" % v[qi] for v in nw] + ["%.3f" % v[qi] for v in wr]
        print("  %-16s | %s" % (lab, "  ".join(vals)))

    print("\n  conditionals among successful wrap pairs, P(. | success)")
    def pc(st, k):
        return st[k] / st["corr"] if st["corr"] else float("nan")
    print("    %-9s  z_int|s (withheld, trained)   z_t|s (withheld, trained)" % "run")
    for tag in args.runs:
        wr = merge(rows[tag]["withheld"][("wrap", "le79")],
                   rows[tag]["withheld"][("wrap", "gt79")])
        tr = merge(rows[tag]["trained"][("wrap", "le79")],
                   rows[tag]["trained"][("wrap", "gt79")])
        print("    %-9s  %.3f  %.3f          %.3f  %.3f"
              % (tag, pc(wr, "zint_succ"), pc(tr, "zint_succ"),
                 pc(wr, "seg_succ"), pc(tr, "seg_succ")))


if __name__ == "__main__":
    main()
