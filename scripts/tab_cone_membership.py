r"""Cone membership of the two reference positions, split by trained and withheld moduli.

For every sampled pair with a+b < m (no reduction needed, so the correct answer is a+b) two reference
positions are compared with the dominance cone

    D_{a+b} = { z : index a+b is the largest coordinate of z },

namely

    z_int          the interpolated position (z(a,b,m-1) + z(a,b,m+1)) / 2
    z_abl(a,b,m)   the logits of the same pair at the same m when the modulus slot's value is replaced by
                   0.75 * v_bar, with v_bar the average value over the trained moduli

The attention is untouched in the second, only the value is replaced, so the notation keeps the dependence on m.

Usage:
    python scripts/tab_cone_membership.py                 # LaTeX table to stdout
    python scripts/tab_cone_membership.py --runs Cfg1_s0 Cfg2_s1
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
DRAFT = HERE.parent
REPO = DRAFT.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import model as model_mod  # noqa: E402

EQU, POSQ, POSM, N = 80, 3, 2, 80
SCALE = 0.75
DEFAULT_RUNS = ["Cfg1_s0", "Cfg1_s1", "Cfg2_s1", "Cfg2_s2"]


def runs_dir() -> Path:
    for cand in (DRAFT / "runs", DRAFT / "pairs20" / "runs", DRAFT / "pairs20" / "runs_archive"):
        if cand.is_dir():
            return cand
    raise SystemExit("no runs directory found")


def load(tag: str):
    for base in (DRAFT / "runs", DRAFT / "pairs20" / "runs", DRAFT / "pairs20" / "runs_archive"):
        path = base / tag / "ckpt.pt"
        if path.is_file():
            blob = torch.load(path, map_location="cpu", weights_only=False)
            net = model_mod.Transformer(model_mod.Config(**blob["cfg"]))
            net.load_state_dict(blob["sd"])
            net.eval()
            return (net,
                    sorted(int(m) for m in blob["meta"]["trained"]),
                    sorted(int(m) for m in blob["meta"]["held_out"]))
    raise SystemExit(f"no such run: {tag}")


class Measurer:
    """computes z_int and z_abl for one run"""

    def __init__(self, net):
        self.net = net
        self.blk = net.blocks[0]
        self.WV = self.blk.attn.W_V.detach().double().numpy()
        self.WO = self.blk.attn.W_O.detach().double().numpy()

    def value(self, m):
        with torch.no_grad():
            return (self.blk.ln1(self.net.tok_emb[m] + self.net.pos_emb[POSM])
                    .detach().double().numpy() @ self.WV)

    def logits(self, a, b, m, repl=None):
        tok = torch.tensor([[a, b, m, EQU]])
        if repl is None:
            with torch.no_grad():
                return self.net(tok, {})[0, POSQ, :N].detach().double().cpu().numpy()
        dv = repl - self.value(m)

        def hook(mod, inp, out):
            oa, pat = out
            new = oa.clone()
            delta = torch.zeros(1, oa.shape[-1], dtype=torch.float64)
            for h in range(4):
                w = pat[:, h, POSQ, POSM].double()
                delta += (torch.tensor(dv[32 * h:32 * (h + 1)] @ self.WO[32 * h:32 * (h + 1), :])
                          * w.unsqueeze(-1))
            new[:, POSQ, :] += delta.to(oa.dtype)
            return (new, pat)

        handle = self.blk.attn.register_forward_hook(hook)
        try:
            with torch.no_grad():
                return self.net(tok, {})[0, POSQ, :N].detach().double().cpu().numpy()
        finally:
            handle.remove()


def measure(tag: str) -> dict:
    net, trained, held = load(tag)
    ms = Measurer(net)
    vbar = SCALE * np.mean(np.stack([ms.value(m) for m in trained]), axis=0)
    out = {}
    for name, moduli in (("trained", [m for m in trained if 37 < m < 79]), ("withheld", held)):
        ok_i = ok_a = n = 0
        for m in moduli:
            for a in range(0, m, 2):
                for b in range(0, m, 5):
                    s = a + b
                    if s >= m:
                        continue
                    c = s % m
                    zi = 0.5 * (ms.logits(a, b, m - 1) + ms.logits(a, b, m + 1))
                    za = ms.logits(a, b, m, repl=vbar)
                    ok_i += int(np.argmax(zi) == c)
                    ok_a += int(np.argmax(za) == c)
                    n += 1
        out[name] = (100.0 * ok_i / max(n, 1), 100.0 * ok_a / max(n, 1), n)
    return out


def latex(res: dict, runs: list[str]) -> str:
    cols = "".join(r"\multicolumn{2}{c}{%s} " % t.replace("_", r"\_") for t in runs)
    cmid = "".join(r"\cmidrule(lr){%d-%d} " % (2 + 2 * i, 3 + 2 * i) for i in range(len(runs)))
    head = "& trained & withheld " * len(runs) + r"\\"
    body_i = "".join(" & $%.1f$ & $%.1f$" % (res[t]["trained"][0], res[t]["withheld"][0]) for t in runs)
    body_a = "".join(" & $%.1f$ & $%.1f$" % (res[t]["trained"][1], res[t]["withheld"][1]) for t in runs)
    return "\n".join([
        r"\begin{table}[t]",
        r"  \centering\small",
        r"  \setlength{\tabcolsep}{4pt}",
        r"  \begin{tabular}{l" + "cc" * len(runs) + "}",
        r"    \toprule",
        "    & " + cols + r"\\",
        "    " + cmid,
        "    " + head,
        r"    \midrule",
        r"    $\vz_{\mathrm{int}}\in D_{a+b}$" + body_i + r" \\",
        r"    $\vz_{\mathrm{abl}}(a,b,m)\in D_{a+b}$" + body_a + r" \\",
        r"    \bottomrule",
        r"  \end{tabular}",
        r"  \caption{Percentage of sampled pairs with $a+b<m$, so that the correct answer is $a+b$, whose",
        r"    reference logits have $a+b$ as their largest coordinate, i.e.\ lie in the dominance cone",
        r"    $D_{a+b}$, over the trained and the withheld moduli.",
        r"    $\vz_{\mathrm{int}}=\tfrac12(\vz(a,b,m-1)+\vz(a,b,m+1))$ is the interpolated position and",
        r"    $\vz_{\mathrm{abl}}(a,b,m)$ the logits of the same pair at the same $m$ when the modulus slot's",
        r"    value is replaced by $0.75\,\bar v$, with $\bar v$ its average over the trained moduli; the",
        r"    attention patterns are unchanged, so only the value is ablated.}",
        r"  \label{tab:cone-membership}",
        r"\end{table}",
    ])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=DEFAULT_RUNS)
    args = ap.parse_args()
    res = {tag: measure(tag) for tag in args.runs}
    print("\n  percentage of pairs with a+b < m whose reference position lies in D_{a+b}")
    print("     run        set        z_int    z_abl    pairs")
    for tag in args.runs:
        for name in ("trained", "withheld"):
            i, a, n = res[tag][name]
            print("    %-9s  %-9s  %5.1f    %5.1f    %5d" % (tag, name, i, a, n))
    print("\n" + latex(res, args.runs))


if __name__ == "__main__":
    main()

