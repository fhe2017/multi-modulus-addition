r"""Table: accuracy of the withheld moduli on wrapping and non-wrapping pairs, and overall.

Every pair (a, b) over every withheld modulus is enumerated, so each entry is an exact accuracy.  A pair
wraps when a + b >= m, which is exactly when the answer is not the sum itself.  For each run the table
reports min, max and mean over the ten withheld moduli of the per-modulus accuracy on no-wrap pairs, wrap
pairs, and all pairs; the mean is over moduli, not over pairs.

Columns:
  held out          the two withheld blocks
  no wrap/wrap/all  per-modulus accuracy (min, max, mean over the ten withheld moduli)

    python scripts/tab_heldout_cfg5.py
"""
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import model as model_mod  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"

EQU, POS = 80, 3
RUNS = ["Cfg5_s0", "Cfg5_s2"]


def resolve(tag):
    for base in (HERE.parent / "runs", HERE.parent / "runs_archive"):
        if (base / tag).is_dir():
            return base / tag
    raise SystemExit(f"no such run: {tag}")


@torch.no_grad()
def grid(net, m):
    idx = torch.arange(m * m, device=DEV)
    a, b = idx // m, idx % m
    tok = torch.stack([a, b, torch.full_like(a, m), torch.full_like(a, EQU)], 1)
    pr = net(tok)[:, POS, :80].argmax(-1)
    return (pr == (a + b) % m).cpu().numpy(), (a + b).cpu().numpy()


def span(mods):
    """'45--49, 62--66' from a sorted list, compressing runs of consecutive moduli."""
    out, i = [], 0
    while i < len(mods):
        j = i
        while j + 1 < len(mods) and mods[j + 1] == mods[j] + 1:
            j += 1
        out.append(str(mods[i]) if i == j else "%d--%d" % (mods[i], mods[j]))
        i = j + 1
    return ", ".join(out)


rows = []
for tag in RUNS:
    blob = torch.load(resolve(tag) / "ckpt.pt", map_location="cpu", weights_only=False)
    net = model_mod.Transformer(model_mod.Config(**blob["cfg"])).to(DEV)
    net.load_state_dict(blob["sd"])
    net.eval()
    ho = sorted(int(x) for x in blob["meta"]["held_out"])
    hit, s, mm = [], [], []
    for m in ho:
        ok, sab = grid(net, m)
        hit.append(ok)
        s.append(sab)
        mm.append(np.full(len(ok), m))
    hit, s, mm = np.concatenate(hit), np.concatenate(s), np.concatenate(mm)
    nw = s < mm
    per = {}
    for m in ho:
        sel = mm == m
        per[m] = (hit[sel & nw].mean(), hit[sel & ~nw].mean(), hit[sel].mean())
    def stat(i):
        v = [x[i] for x in per.values()]
        return min(v), max(v), sum(v) / len(v)
    rows.append(dict(tag=tag, ho=span(ho), per=per,
                     nw=stat(0), w=stat(1), all=stat(2)))
    print("  %-9s per modulus: %s" % (tag, "  ".join(
        "%d %.3f/%.3f" % (m, v[0], v[1]) for m, v in sorted(per.items()))))

print(r"""
\begin{table}[htbp]
\centering
\footnotesize
\setlength{\tabcolsep}{5pt}
\begin{tabular}{@{}l l rrr rrr rrr@{}}
\toprule
 & & \multicolumn{3}{c}{no wrap, $a+b<m$} & \multicolumn{3}{c}{wrap, $a+b\ge m$}
 & \multicolumn{3}{c}{overall} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}
run & held out & min & max & mean & min & max & mean & min & max & mean \\
\midrule""")
for r in rows:
    print(r"%-9s & %-14s & %5.2f\%% & %5.2f\%% & %5.2f\%% & %5.2f\%% & %5.2f\%% & %5.2f\%% & %5.2f\%% & %5.2f\%% & %5.2f\%% \\"
          % (r["tag"].replace("_", r"\_"), r["ho"],
             100 * r["nw"][0], 100 * r["nw"][1], 100 * r["nw"][2],
             100 * r["w"][0], 100 * r["w"][1], 100 * r["w"][2],
             100 * r["all"][0], 100 * r["all"][1], 100 * r["all"][2]))
print(r"""\bottomrule
\end{tabular}
\caption{Accuracy on the withheld moduli of Cfg5, where two blocks of five moduli are held out and the other
thirty-three are trained. Every pair over every withheld modulus is enumerated, so each entry is an exact
count and not a sample; a pair wraps when $a+b\ge m$, which is when the answer is no longer the sum itself.
\emph{min}, \emph{max} and \emph{mean} are taken over the ten withheld moduli, each modulus first scored
over all of its own pairs; the mean is therefore a mean over moduli and not over pairs.}
\label{tab:heldout-wrap-cfg5}
\end{table}""")


