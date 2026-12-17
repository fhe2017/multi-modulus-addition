r"""Displacement of the logits from the interpolated position, under the 0.75 * v_bar ablation.

For each withheld modulus m and each sampled operand pair, with z_int the interpolated position between the
bracketing trained moduli and z_abl(a,b,m) the logits obtained by replacing the modulus slot's value by
0.75 * v_bar (v_bar the average over the trained moduli, attention untouched), the table reports

    cos   = cos( z - z_int , z_abl - z_int )
    s     = <z^ - z_int^, z_abl^ - z_int^> / |z_abl^ - z_int^|^2

both on centred, unit-normalised logits, averaged over the pairs.  s > 0 places the mixture between the
interpolated and the ablated positions; s < 0 places it beyond the interpolation.  Trained moduli with brackets
one step apart give the control.

Usage:
    python scripts/tab_displacement.py
    python scripts/tab_displacement.py --runs Cfg1_s0 Cfg5_s0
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

PAIRS = [(10, 5), (20, 10), (25, 15), (30, 20)]
DEFAULT_RUNS = ["Cfg1_s0", "Cfg1_s1", "Cfg2_s1", "Cfg2_s2", "Cfg5_s0"]


def unit_centred(x):
    c = x - x.mean()
    return c / (np.linalg.norm(c) + 1e-30)


def measure(tag: str):
    net, trained, held = cm.load(tag)
    ms = cm.Measurer(net)
    vbar = cm.SCALE * np.mean(np.stack([ms.value(m) for m in trained]), axis=0)

    def one(m, lo, hi):
        cs, ss = [], []
        for (a, b) in PAIRS:
            if a >= lo or b >= lo:
                continue
            z = ms.logits(a, b, m)
            za = ms.logits(a, b, m, repl=vbar)
            zi = ((hi - m) * ms.logits(a, b, lo) + (m - lo) * ms.logits(a, b, hi)) / (hi - lo)
            u = unit_centred(z) - unit_centred(zi)
            v = unit_centred(za) - unit_centred(zi)
            cs.append(float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v))))
            ss.append(float(u @ v) / float(v @ v))
        return (float(np.mean(cs)), float(np.mean(ss))) if cs else (np.nan, np.nan)

    out = {}
    for m in held:
        lo = max(t for t in trained if t < m)
        hi = min(t for t in trained if t > m)
        out[m] = one(m, lo, hi)
    ctrl = []
    for m in trained[2:-2]:
        if m - 1 in trained and m + 1 in trained:
            ctrl.append(one(m, m - 1, m + 1))
    return out, held, (float(np.nanmean([c[0] for c in ctrl])), float(np.nanmean([c[1] for c in ctrl])))


def latex(res: dict, runs: list[str]) -> str:
    """transposed layout: rows are the withheld moduli, columns are the runs; the runs are grouped by the
    size of their withheld set, since Cfg5 withholds two blocks of five."""
    groups: dict[int, list[str]] = {}
    for t in runs:
        groups.setdefault(len(res[t][1]), []).append(t)
    out = [
        r"\begin{table}[t]",
        r"  \centering\small",
        r"  \setlength{\tabcolsep}{4pt}",
        r"  \begin{tabular}{l" + "c" * len(runs) + "}",
        r"    \toprule",
        "    & " + " & ".join(t.replace("_", r"\_") for t in runs) + r" \\",
        r"    \midrule",
    ]
    for width, ts in groups.items():
        moduli = res[ts[0]][1]
        for j, m in enumerate(moduli):
            row = "    $m{=}%d$" % m
            for t in runs:
                row += (" & $%+.2f$ / $%+.2f$" % res[t][0][m]) if t in ts else " &"
            out.append(row + r" \\")
            if j + 1 < len(moduli):
                continue
            out.append(r"    \midrule")
    out.append("    trained & " + " & ".join("$%+.2f$ / $%+.2f$" % res[t][2] for t in runs) + r" \\")
    out += [
        r"    \bottomrule",
        r"  \end{tabular}",
        r"  \caption{Displacement of the logits from the interpolated position, in units of the direction",
        r"    toward the ablated logits. Each cell gives the cosine between $\vz(a,b,m)-\vz_{\mathrm{int}}$",
        r"    and $\vz_{\mathrm{abl}}(a,b,m)-\vz_{\mathrm{int}}$ followed by the projection parameter $s$,",
        r"    both computed on centred and unit-normalised logits and averaged over the operand pairs.",
        r"    Rows are the withheld moduli; the last row gives the same measurement at trained moduli with",
        r"    brackets one step apart. $\vz_{\mathrm{abl}}$ is obtained by replacing the modulus slot's",
        r"    value with $0.75\,\bar v$, the attention patterns being unchanged.}",
        r"  \label{tab:displacement}",
        r"\end{table}",
    ]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=DEFAULT_RUNS)
    args = ap.parse_args()
    res = {}
    for tag in args.runs:
        out, held, ctrl = measure(tag)
        res[tag] = (out, held, ctrl)
    print("\n  displacement from the interpolated position, ablation = 0.75 * v_bar")
    print("     run        modulus  cosine      s")
    for tag in args.runs:
        out, held, ctrl = res[tag]
        for m in held:
            print("    %-9s  %2d       %+.3f    %+.3f" % (tag, m, out[m][0], out[m][1]))
        print("    %-9s  trained  %+.3f    %+.3f" % (tag, ctrl[0], ctrl[1]))
    print("\n" + latex(res, args.runs))


if __name__ == "__main__":
    main()

