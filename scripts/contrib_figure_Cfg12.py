r"""Figure: the modulus slot's contribution |contrib| against the modulus, for two configurations and two seeds.

    contrib(a,b,m) = sum_h w^h_m v^h(m) W_O^h     the additive contribution of the modulus slot to the
                                                 attention output at the read-out position
    |contrib|      its Euclidean length, averaged over a fixed sample of operand pairs

The withheld moduli are marked with vertical dotted lines in both panels (the same five in Cfg1 and Cfg2).
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".mplcache"))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import model as model_mod  # noqa: E402

EQU, POSQ, POSM = 80, 3, 2
PAIRS = [(10, 5), (20, 10), (25, 15), (30, 20), (35, 30)]


def load(tag):
    d = HERE.parent / "runs" / tag
    if not d.is_dir():
        d = HERE.parent / "runs_archive" / tag
    blob = torch.load(d / "ckpt.pt", map_location="cpu", weights_only=False)
    net = model_mod.Transformer(model_mod.Config(**blob["cfg"]))
    net.load_state_dict(blob["sd"])
    net.eval()
    return net, sorted(int(m) for m in blob["meta"]["trained"]), sorted(int(m) for m in blob["meta"]["held_out"])


def curve(tag):
    net, trained, held = load(tag)
    blk = net.blocks[0]
    WO = blk.attn.W_O.detach().double().numpy()
    ms, cs = [], []
    for m in range(37, 80):
        vals = []
        with torch.no_grad():
            for (a, b) in PAIRS:
                if a >= m or b >= m:
                    continue
                keep = {}
                net(torch.tensor([[a, b, m, EQU]]), keep)
                v = (blk.ln1(keep["resid_embed"])[0] @ blk.attn.W_V).view(4, 4, 32).double().cpu().numpy()
                at = keep["attn_pattern"][0, :, POSQ, :].double().cpu().numpy()
                mod = np.zeros(WO.shape[1])
                for h in range(4):
                    mod += (at[h, POSM] * v[POSM, h, :]) @ WO[32 * h:32 * (h + 1), :]
                vals.append(np.linalg.norm(mod))
        if vals:
            ms.append(m)
            cs.append(float(np.mean(vals)))
    return np.array(ms), np.array(cs), sorted(int(h) for h in held)


fig, ax = plt.subplots(figsize=(7.0, 3.4))
held = None
STYLE = {"Cfg1_s0": ("tab:blue", "-", "o"), "Cfg1_s1": ("tab:cyan", "-", "s"),
         "Cfg2_s1": ("tab:red", "--", "o"), "Cfg2_s2": ("tab:orange", "--", "s")}
for tag in ("Cfg1_s0", "Cfg1_s1", "Cfg2_s1", "Cfg2_s2"):
    ms, cs, held = curve(tag)
    col, ls, mk = STYLE[tag]
    ax.plot(ms, cs, ls, lw=1.1, color=col, label=tag)
    hm = np.isin(ms, held)
    ax.plot(ms[hm], cs[hm], mk, ms=4.5, mfc="white", mec=col, mew=1.2)
for h in held:
    ax.axvline(h, color="0.6", ls=":", lw=0.8)
ax.set_title("|contribution| of the modulus slot; open markers and dotted lines mark the withheld moduli",
             fontsize=7.5)
ax.set_xlabel("modulus $m$", fontsize=8)
ax.set_ylabel("|contribution|", fontsize=8)
ax.tick_params(labelsize=7)
ax.grid(alpha=0.3, lw=0.5)
ax.legend(fontsize=7, frameon=False, ncol=2)
fig.tight_layout()
OUT = HERE.parent / "figures"
OUT.mkdir(exist_ok=True)
fig.savefig(OUT / "contrib_curves_one_panel.png", dpi=300)
print("\n  written", OUT / "contrib_curves_one_panel.png")
for tag in ("Cfg1_s0", "Cfg1_s1", "Cfg2_s1", "Cfg2_s2"):
    ms, cs, held = curve(tag)
    hm = np.isin(ms, held)
    print("    %-8s held-out mean %.4f, trained mean %.4f, ratio %.2f, n_held %d"
          % (tag, cs[hm].mean(), cs[~hm].mean(), cs[hm].mean() / cs[~hm].mean(), hm.sum()))


