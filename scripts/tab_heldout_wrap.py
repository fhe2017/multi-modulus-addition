r"""Print the LaTeX table of withheld-modulus accuracy split by whether the sum wraps.

For every withheld modulus m each pair (a, b) with a, b < m is classified as no-wrap (a + b < m) or wrap
(a + b >= m), and the exact-match accuracy is reported for the two classes.  The table emits rows of moduli
and columns of runs, with a mean row over the moduli.

    python scripts/tab_heldout_wrap.py
    python scripts/tab_heldout_wrap.py --runs Cfg1_s0 Cfg2_s1
"""
import argparse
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


def resolve(run):
    for base in (HERE.parent / "runs", HERE.parent / "runs_archive"):
        if (base / run).is_dir():
            return base / run
    raise SystemExit(f"no such run: {run}")


@torch.no_grad()
def grid(net, m):
    """Per-pair correctness for modulus m, and the wrap mask."""
    idx = torch.arange(m * m, device=DEV)
    a, b = idx // m, idx % m
    seq = torch.stack([a, b, torch.full_like(a, m), torch.full_like(a, EQU)], 1)
    pred = net(seq)[:, POS, :80].argmax(-1)
    ok = (pred == (a + b) % m).cpu().numpy()
    a, b = a.cpu().numpy(), b.cpu().numpy()
    return ok, (a + b) >= m


def measure(run):
    blob = torch.load(resolve(run) / "ckpt.pt", map_location="cpu", weights_only=False)
    net = model_mod.Transformer(model_mod.Config(**blob["cfg"])).to(DEV)
    net.load_state_dict(blob["sd"])
    net.eval()
    out = {}
    for m in sorted(int(x) for x in blob["meta"]["held_out"]):
        ok, wrap = grid(net, m)
        out[m] = dict(acc_n=float(ok[~wrap].mean()), acc_w=float(ok[wrap].mean()),
                      n_n=int((~wrap).sum()), n_w=int(wrap.sum()))
    meta = dict(held_out=sorted(int(x) for x in blob["meta"]["held_out"]),
                barred=[int(x) for x in blob["meta"].get("barred", [])])
    return out, meta


def emit(runs, data, ms, caps):
    w = 4 + 9 * len(runs)
    L = []
    L.append(r"\\begin{table}[htbp]".replace("\\\\", "\\"))
    L.append(r"\centering")
    L.append(r"\footnotesize")
    L.append(r"\setlength{\tabcolsep}{4.5pt}")
    L.append(r"\begin{tabular}{@{}r r" + " rr" * len(runs) + r"@{}}")
    L.append(r"\toprule")
    head = "& & " + " & ".join(
        r"\multicolumn{2}{c}{%s}" % r.replace("_", r"\_") for r in runs) + r" \\"
    L.append(head)
    cmid = "".join(r"\cmidrule(lr){%d-%d}" % (3 + 2 * i, 4 + 2 * i) for i in range(len(runs)))
    L.append(cmid)
    L.append(r"$m$ & pairs" + " & nowrap & wrap" * len(runs) + r" \\")
    L.append(r"\midrule")
    for m in ms:
        cells = []
        for r in runs:
            cells.append("%6.2f\\%% & %6.2f\\%%" % (100 * data[r][m]["acc_n"],
                                                    100 * data[r][m]["acc_w"]))
        L.append("%3d & %d & " % (m, data[runs[0]][m]["n_n"] + data[runs[0]][m]["n_w"])
                 + " & ".join(cells) + r" \\")
    L.append(r"\midrule")
    mean = []
    for r in runs:
        mean.append("%6.2f\\%% & %6.2f\\%%"
                    % (100 * np.mean([data[r][m]["acc_n"] for m in ms]),
                       100 * np.mean([data[r][m]["acc_w"] for m in ms])))
    L.append("mean & & " + " & ".join(mean) + r" \\")
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    L.append(r"\caption{" + caps + "}")
    L.append(r"\label{tab:heldout-wrap}")
    L.append(r"\end{table}")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["Cfg1_s0", "Cfg1_s1", "Cfg2_s1", "Cfg2_s2"])
    a = ap.parse_args()
    data, metas = {}, {}
    for r in a.runs:
        data[r], metas[r] = measure(r)
    ms = sorted(data[a.runs[0]])
    for r in a.runs[1:]:
        if sorted(data[r]) != ms:
            raise SystemExit("the runs withhold different moduli")

    shares = [data[a.runs[0]][m]["n_w"] / sum(data[a.runs[0]][m][k] for k in ("n_n", "n_w"))
              for m in ms]
    avg_n = np.mean([100 * data[r][m]["acc_n"] for r in a.runs for m in ms])
    avg_w = np.mean([100 * data[r][m]["acc_w"] for r in a.runs for m in ms])
    mss = "\\{" + ",".join(str(m) for m in ms) + "\\}"
    barred_runs = [r for r in a.runs if metas[r]["barred"]]
    barred_tok = sorted({b for r in barred_runs for b in metas[r]["barred"]})
    where = "The withheld set is $%s$" % mss
    if barred_runs:
        where += "; %s additionally bars token%s $%s$ from the operand slots" % (
            ", ".join(r.replace("_", r"\_") for r in barred_runs),
            "s" if len(barred_tok) > 1 else "",
            ",".join(str(b) for b in barred_tok))
    cap = (
        r"Exact-match accuracy on the moduli withheld from training, split by whether "
        r"the sum wraps. \emph{nowrap} collects the pairs with $a+b<m$ and \emph{wrap} those with "
        r"$a+b\ge m$; the two classes are $%.1f$--$%.1f\%%$ of each modulus's grid, so the overall "
        r"accuracy on a withheld modulus is to first order their average. The \emph{mean} row is "
        r"the average over the %d moduli. %s. Averaging "
        r"over the $%d$ cells, the non-wrapping pairs are answered at $%.1f\%%$ and the wrapping "
        r"pairs at $%.1f\%%$; the wrapping pairs carry the whole of the loss, and which moduli "
        r"survive does not agree between runs."
        % (100 * min(shares), 100 * max(shares), len(ms), where,
           len(a.runs) * len(ms), avg_n, avg_w))
    emit(a.runs, data, ms, cap)

    print("\n  checks")
    for r in a.runs:
        print("  %-9s nowrap %.2f%%  wrap %.2f%%  overall %.2f%%"
              % (r, 100 * np.mean([data[r][m]["acc_n"] for m in ms]),
                 100 * np.mean([data[r][m]["acc_w"] for m in ms]),
                 100 * np.mean([data[r][m]["acc_n"] * data[r][m]["n_n"]
                                + data[r][m]["acc_w"] * data[r][m]["n_w"]
                                for m in ms]) / np.mean(
                     [data[r][m]["n_n"] + data[r][m]["n_w"] for m in ms])))


if __name__ == "__main__":
    main()

