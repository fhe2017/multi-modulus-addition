r"""Geometry behind the margin bound: how large is the off-segment residual r, and is s inside [0,1]?

For each sampled no-wrap pair, with z the logits, z_int the bracketing midpoint, z_abl the value-ablated logits,
d = z_abl - z_int, and s the raw projection of z - z_int onto d:

    r = (z - z_int) - s d          the off-segment residual
    |r| / |d|                      how much of the displacement the segment fails to capture
    s in [0,1]?                    whether the projection lands on the segment at all
    mu(z), mu(z_proj)              margins at the logits and at the projection point

    python scripts/diag_margin_residual.py
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import tab_cone_membership as cm  # noqa: E402

PAIRS = [(10, 5), (20, 10), (25, 15), (30, 20)]
RUNS = ["Cfg1_s0", "Cfg1_s1", "Cfg2_s1", "Cfg2_s2"]


def margin(x, c):
    return float(x[c] - np.delete(x, c).max())


print("\n  residual geometry of the displacement, over sampled no-wrap pairs")
print("     run        set        |r|     |d|    |z-zi|   |r|/|d|   |r|/|z-zi|   s in [0,1]   mu(z)   mu(zproj)")
for tag in RUNS:
    net, trained, held = cm.load(tag)
    ms = cm.Measurer(net)
    vbar = cm.SCALE * np.mean(np.stack([ms.value(m) for m in trained]), axis=0)
    for name, moduli in (("withheld", held), ("trained", [m for m in trained if 37 < m < 79])):
        rs, ds, zs, ss, mus, mups = [], [], [], [], [], []
        for m in moduli:
            lo = max(t for t in trained if t < m)
            hi = min(t for t in trained if t > m)
            for (a, b) in PAIRS:
                if a >= lo or b >= lo or a + b >= m:
                    continue
                c = (a + b) % m
                z = ms.logits(a, b, m)
                za = ms.logits(a, b, m, repl=vbar)
                zi = ((hi - m) * ms.logits(a, b, lo) + (m - lo) * ms.logits(a, b, hi)) / (hi - lo)
                d = za - zi
                s = float((z - zi) @ d / (d @ d))
                r = (z - zi) - s * d
                rs.append(np.linalg.norm(r)); ds.append(np.linalg.norm(d))
                zs.append(np.linalg.norm(z - zi)); ss.append(s)
                mus.append(margin(z, c)); mups.append(margin(zi + s * d, c))
        if not rs:
            continue
        print("    %-9s  %-9s  %.2f   %.2f    %.2f     %.2f      %.2f          %.2f        %5.2f    %5.2f"
              % (tag, name, np.mean(rs), np.mean(ds), np.mean(zs),
                 np.mean(np.array(rs) / np.maximum(ds, 1e-12)),
                 np.mean(np.array(rs) / np.maximum(zs, 1e-12)),
                 np.mean([(x >= 0) and (x <= 1) for x in ss]),
                 np.mean(mus), np.mean(mups)))
