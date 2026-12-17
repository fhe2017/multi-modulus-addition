r"""The two tables of section 3 (shown in the appendix): how well each run trained, and what happens to token 50 in an
operand slot.

tab:train-quality (run quality).  Read from runs/<tag>/metrics.json, which train_pairs.py writes, so no
forward pass is needed:

  pairs seen        the mean over the trained moduli of each modulus's accuracy on its trainable
                    pairs, every modulus weighted equally.
  pairs withheld    the same on the 20% withheld pairs of the same moduli.
  held-out min/max  the worst and the best of the five unseen moduli, each on its whole grid,
                    labelled with the modulus.
  verdict           above threshold means a trained median of at least 96% with a minimum of at
                    least 85%, the two thresholds used everywhere in the paper.

tab:token50acc (token 50 as an operand).  Cfg2 bars token 50 from the operand slots, so every pair with
a = 50 or b = 50 inside a trained modulus is trained on never (those pairs are deleted before
the 20% split and belong to neither part).  The bar only bites at m > 50, where 50 is a legal
operand, so the measurement covers the trained moduli above 50.  Reported per run for Cfg2,
pooled over the seeds for the configurations that were allowed to train on those rows:

  a=50, b=50   accuracy on the rows with 50 in that slot.
  clean rows   accuracy on the same moduli with neither operand equal to 50.
  gap          clean minus a-slot, in points.

    python scripts/setup_tables.py
    python scripts/setup_tables.py --table quality
    python scripts/setup_tables.py --table operand50
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent          # scripts
REPO = HERE.parent                              # repository root
sys.path.insert(0, str(HERE))

import model as model_mod  # noqa: E402

RUNS_DIR = REPO / "runs"
NUM, EQ, POS = 80, 80, 3
BAR = 50
THRESHOLD_MED, THRESHOLD_MIN = 0.96, 0.85
CFGS = ["Cfg1", "Cfg2", "Cfg3"]
SEEDS = [0, 1, 2]
DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------- tab:train-quality

def quality_rows():
    rows = []
    for cfg in CFGS:
        for seed in SEEDS:
            f = RUNS_DIR / f"{cfg}_s{seed}" / "metrics.json"
            if not f.exists():
                print(f"  missing {f}")
                continue
            m = json.loads(f.read_text(encoding="utf-8"))
            tr = [float(v) for v in m["trained"].values()]
            ho = {int(k): float(v) for k, v in m["held_out"].items()}
            med, mn = float(np.median(tr)), float(min(tr))
            rows.append(dict(
                run=f"{cfg}_s{seed}", cfg=cfg,
                seen=float(np.mean([float(v) for v in m["pairs_seen"].values()])),
                held=float(np.mean([float(v) for v in m["pairs_hold"].values()])),
                med=med, mn=mn,
                lo=(min(ho, key=ho.get), ho[min(ho, key=ho.get)]) if ho else None,
                hi=(max(ho, key=ho.get), ho[max(ho, key=ho.get)]) if ho else None,
                ok=(med >= THRESHOLD_MED and mn >= THRESHOLD_MIN)))
    return rows


def table_quality(rows) -> str:
    body = []
    for r in rows:
        lo = f"${r['lo'][0]}$: ${100 * r['lo'][1]:.1f}\\%$" if r["lo"] else "---"
        hi = f"${r['hi'][0]}$: ${100 * r['hi'][1]:.1f}\\%$" if r["hi"] else "---"
        verdict = "pass" if r["ok"] else r"\textbf{fail}"
        body.append(f"{r['run'].replace('_', chr(92) + '_')} & ${100 * r['seen']:.2f}\\%$ & ${100 * r['held']:.2f}\\%$"
                    f" & {lo} & {hi} & {verdict} \\\\")
    return "\n".join([
        r"\begin{center}",
        r"\small",
        r"\begin{tabular}{@{}lrrccc@{}}",
        r"\toprule",
        r"run & pairs seen & pairs withheld & held-out min & held-out max & verdict \\",
        r"\midrule",
        *body,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{center}",
    ])


# ---------------------------------------------------------------- tab:token50acc

@torch.no_grad()
def grid(net, m):
    idx = torch.arange(m * m, device=DEV)
    a, b = idx // m, idx % m
    seq = torch.stack([a, b, torch.full_like(a, m), torch.full_like(a, EQ)], 1)
    return a.cpu().numpy(), b.cpu().numpy(), net(seq)[:, POS, :NUM].argmax(-1).cpu().numpy()


def operand_rows():
    """Per run: accuracy where 50 is the first operand, the second, and on the clean rows."""
    out = []
    for cfg in CFGS:
        for seed in SEEDS:
            d = RUNS_DIR / f"{cfg}_s{seed}"
            if not (d / "ckpt.pt").exists():
                continue
            blob = torch.load(d / "ckpt.pt", map_location=DEV, weights_only=False)
            net = model_mod.Transformer(model_mod.Config(**blob["cfg"])).to(DEV)
            net.load_state_dict(blob["sd"])
            net.eval()
            hit = {k: [0, 0] for k in ("a", "b", "clean")}
            for m in [m for m in blob["meta"]["trained"] if m > BAR]:
                a, b, pred = grid(net, m)
                correct = (a + b) % m
                ma, mb = a == BAR, b == BAR
                for key, sel in (("a", ma), ("b", mb), ("clean", ~ma & ~mb)):
                    hit[key][0] += int((pred[sel] == correct[sel]).sum())
                    hit[key][1] += int(sel.sum())
            acc = {k: v[0] / v[1] for k, v in hit.items()}
            out.append(dict(run=f"{cfg}_s{seed}", cfg=cfg, **acc))
            net.cpu()
    return out


def table_operand50(rows) -> str:
    body = []
    for r in rows:
        if r["cfg"] == "Cfg2":
            body.append(f"{r['run'].replace('_', chr(92) + '_')} & ${100 * r['a']:.2f}\\%$ & ${100 * r['b']:.2f}\\%$"
                        f" & ${100 * r['clean']:.2f}\\%$"
                        f" & ${100 * (r['clean'] - r['a']):+.1f}$ \\\\")
    body.append(r"\midrule")
    for cfg in ("Cfg1", "Cfg3"):
        sub = [r for r in rows if r["cfg"] == cfg]
        a = float(np.mean([r["a"] for r in sub]))
        b = float(np.mean([r["b"] for r in sub]))
        c = float(np.mean([r["clean"] for r in sub]))
        body.append(f"{cfg} mean & ${100 * a:.2f}\\%$ & ${100 * b:.2f}\\%$ & ${100 * c:.2f}\\%$"
                    f" & ${100 * (c - a):+.2f}$ \\\\")
    return "\n".join([
        r"\begin{center}",
        r"\small",
        r"\begin{tabular}{@{}lrrrr@{}}",
        r"\toprule",
        r"run & $a{=}50$ & $b{=}50$ & clean rows & gap \\",
        r"\midrule",
        *body,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{center}",
    ])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="all", choices=["all", "quality", "operand50"])
    args = ap.parse_args()

    if args.table in ("all", "quality"):
        rows = quality_rows()
        print("=" * 92)
        print("  run quality")
        print("=" * 92)
        print(f"  {'run':<10}{'seen':>9}{'withheld':>10}{'median':>9}{'min':>9}"
              f"{'held-out min':>15}{'held-out max':>15}  verdict")
        for r in rows:
            lo = f"{r['lo'][0]}: {100 * r['lo'][1]:.1f}%" if r["lo"] else "---"
            hi = f"{r['hi'][0]}: {100 * r['hi'][1]:.1f}%" if r["hi"] else "---"
            print(f"  {r['run']:<10}{100 * r['seen']:>8.2f}%"
                  f"{100 * r['held']:>9.2f}%{100 * r['med']:>8.2f}%{100 * r['mn']:>8.2f}%"
                  f"{lo:>15}{hi:>15}  {'pass' if r['ok'] else 'FAIL'}")
        print()
        print(table_quality(rows))

    if args.table in ("all", "operand50"):
        rows = operand_rows()
        print()
        print("=" * 92)
        print("  token 50 in an operand slot (moduli above 50 only)")
        print("=" * 92)
        print(f"  {'run':<10}{'a=50':>9}{'b=50':>9}{'clean':>9}{'gap':>9}")
        for r in rows:
            print(f"  {r['run']:<10}{100 * r['a']:>8.2f}%"
                  f"{100 * r['b']:>8.2f}%{100 * r['clean']:>8.2f}%"
                  f"{100 * (r['clean'] - r['a']):>+8.2f}")
        print()
        print(table_operand50(rows))


if __name__ == "__main__":
    main()
