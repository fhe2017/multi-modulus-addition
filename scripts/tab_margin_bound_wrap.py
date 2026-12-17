r"""The margin bound, split into a 2x2 of {trained, withheld} x {no-wrap, wrap}.

The no-wrap half is a sanity check: there almost everything is correct, so the sufficient condition has
no discriminating power (it is at best as good as the constant predictor "correct").  The wrap half is
where the mechanism is testable.  For a pair with correct answer c = (a+b) mod m the bound is

    mu(zi + s (za - zi)) - max_{i != c} |r_i - r_c|  <=  mu(z),

where zi is the interpolated position, za the ablated position (modulus value replaced by 0.75 vbar),
z = zi + s (za - zi) + r with r perpendicular to za - zi, and mu(x) = min_{i != c} (x_c - x_i); this is
the same delta-seminorm bound as tab:marginlowerbound.
The prediction of the displacement story: on wrap pairs the bound>0 rate should fall toward the wrap
accuracy at withheld moduli and stay high at trained moduli.

    python scripts/tab_margin_bound_wrap.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import tab_cone_membership as cm  # noqa: E402

DEFAULT_RUNS = ["Cfg1_s0", "Cfg1_s1", "Cfg2_s1", "Cfg2_s2"]


def margin(x, c):
    """mu(x) = min over the other answer slots of x_c - x_i."""
    others = np.delete(x, c)
    return float(x[c] - others.max())


def logits_batch(ms, a, b, m, repl=None):
    """Batched logits for pairs (a, b) at modulus m; repl ablate the modulus value."""
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    tok = torch.tensor(np.stack([a, b, np.full(len(a), m), np.full(len(a), cm.EQU)], 1))
    if repl is None:
        with torch.no_grad():
            return ms.net(tok, {})[:, cm.POSQ, :cm.N].detach().double().numpy()

    dv = repl - ms.value(m)  # numpy [d]
    WO = ms.WO

    def hook(mod, inp, out):
        oa, pat = out
        new = oa.clone()
        delta = torch.zeros(oa.shape[0], oa.shape[-1], dtype=torch.float64)
        for h in range(4):
            w = pat[:, h, cm.POSQ, cm.POSM].double()
            delta += (torch.tensor(dv[32 * h:32 * (h + 1)] @ WO[32 * h:32 * (h + 1), :])
                      * w.unsqueeze(-1))
        new[:, cm.POSQ, :] += delta.to(oa.dtype)
        return (new, pat)

    handle = ms.blk.attn.register_forward_hook(hook)
    try:
        with torch.no_grad():
            return ms.net(tok, {})[:, cm.POSQ, :cm.N].detach().double().numpy()
    finally:
        handle.remove()


def measure(tag, ka=3, kb=4):
    net, trained, held = cm.load(tag)
    ms = cm.Measurer(net)
    vbar = cm.SCALE * np.mean(np.stack([ms.value(m) for m in trained]), axis=0)
    out = {}
    for name, moduli in (("withheld", held), ("trained", [m for m in trained if 37 < m < 79])):
        res = {w: dict(pos=0, corr=0, mi=0, zok=0, dist=0.0, rdist=0.0, mint=0.0, ballneg=0, n=0) for w in (0, 1)}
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
            s = ((z - zi) * d).sum(1) / (d * d).sum(1)
            r = (z - zi) - s[:, None] * d
            z_proj = zi + s[:, None] * d
            dist = np.linalg.norm(z - zi, axis=1)
            rnorm = np.linalg.norm(r, axis=1)
            for i in range(len(A)):
                cc = c[i]
                dr = np.abs(r[i] - r[i][cc])
                dr[cc] = -1.0
                exact = margin(z_proj[i], cc) - dr.max()
                bound = margin(z_proj[i], cc) - 2.0 * np.abs(r[i]).max()
                ok = int(np.argmax(z[i])) == cc
                w = wrap[i]
                mi_val = margin(zi[i], cc)
                res[w]["pos"] += exact > 0
                res[w]["mi"] += mi_val <= 0
                res[w]["ballneg"] += mi_val - np.sqrt(2.0) * dist[i] < 0
                res[w]["zok"] += (exact <= 0) and ok
                res[w]["corr"] += ok
                res[w]["dist"] += dist[i]
                res[w]["rdist"] += rnorm[i]
                res[w]["mint"] += mi_val
                res[w]["n"] += 1
        out[name] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=DEFAULT_RUNS)
    args = ap.parse_args()
    print("\n  margin bound, 2x2 = {trained, withheld} x {no-wrap, wrap}")
    print("     run        set        wrap   bound>0   acc     mu_int<=0  ball<0   dist     |r|      mu(z_int)   n")
    rows = {}
    for tag in args.runs:
        r = measure(tag)
        rows[tag] = r
        for name in ("withheld", "trained"):
            for w, lab in ((0, "nowrap"), (1, "wrap  ")):
                v = r[name][w]
                print("    %-9s  %-9s  %-7s %.3f    %.3f    %.3f      %.3f    %.2f    %.2f    %.3f      %6d"
                      % (tag, name, lab, v["pos"] / max(v["n"], 1), v["corr"] / max(v["n"], 1),
                         v["mi"] / max(v["n"], 1), v["ballneg"] / max(v["n"], 1),
                         v["dist"] / max(v["n"], 1), v["rdist"] / max(v["n"], 1),
                         v["mint"] / max(v["n"], 1), v["n"]))
    print("\n  LaTeX rows  (run, set, nowrap bound>0, mu_int<=0, acc, dist, wrap bound>0, mu_int<=0, acc, dist)")
    for tag in args.runs:
        for name in ("withheld", "trained"):
            r = rows[tag][name]
            n0, n1 = max(r[0]["n"], 1), max(r[1]["n"], 1)
            print("  %s & %s & %.3f & %.3f & %.3f & %.1f & %.3f & %.3f & %.3f & %.1f \\\\"
                  % (tag.replace("_", r"\_"), name,
                     r[0]["pos"] / n0, r[0]["mi"] / n0, r[0]["corr"] / n0, r[0]["dist"] / n0,
                     r[1]["pos"] / n1, r[1]["mi"] / n1, r[1]["corr"] / n1, r[1]["dist"] / n1))


if __name__ == "__main__":
    main()
