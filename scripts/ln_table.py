r"""The three layernorms with their natural inputs, during training, with LaTeX rows.

    ln1        at position 0   h = tok_emb[a] + pos_emb[0]      (depends on a alone)
    ln2        at position 3   h = h(a,b,m)                      (after the attention)
    ln_final   at position 3   h = h(a,b,m)                      (after the MLP)

For each, pooled over the m^2 pairs (b,k=a) of a modulus and averaged over the trained moduli:
    mean ||h||,  rel.sd = std(||h||)/mean(||h||),  mean|mu|/mean||h||
with mu the coordinate mean of the vector.  The layernorm inputs are captured with forward hooks, so no
intermediate residual is reconstructed by hand.

    python scripts/ln_table.py --run Cfg3_s0
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import model as model_mod

EQU, POS = 80, 3
STEPS = [None, 500, 1000, 2000, 5000, 20000, 50000, 100000, 300000]
# (tag, position) for the three inputs, in table order
COLS = (("ln1", 0), ("ln2", POS), ("ln_final", POS))


def resolve(name):
    p = Path(name)
    if p.is_absolute():
        return p
    for base in (HERE.parent / "runs", HERE.parent / "runs_archive"):
        if (base / name).is_dir():
            return base / name
    raise SystemExit(f"no such run: {name}")


def attach(net):
    got = {}

    def make(tag):
        def hook(module, inp, out):
            got[tag] = inp[0]
        return hook

    net.blocks[0].ln1.register_forward_hook(make("ln1"))
    net.blocks[0].ln2.register_forward_hook(make("ln2"))
    net.ln_final.register_forward_hook(make("ln_final"))
    return got


@torch.no_grad()
def stats(net, got, m, pos, chunk=4096):
    """mean ||h||, rel.sd, mean|mu|/mean||h|| for the three layers at position pos."""
    bb, kk = np.meshgrid(np.arange(m), np.arange(m), indexing="ij")
    bb, kk = bb.ravel(), kk.ravel()
    tags = ("ln1", "ln2", "ln_final")
    out = {t: [] for t in tags}
    for s in range(0, len(bb), chunk):
        e = min(s + chunk, len(bb))
        tok = torch.tensor(np.stack([kk[s:e], bb[s:e], np.full(e - s, m),
                                     np.full(e - s, EQU)], 1))
        net(tok)
        for t in tags:
            out[t].append(got[t][:, pos, :].detach().double().cpu().numpy())
    res = {}
    for t in tags:
        H = np.concatenate(out[t], 0)
        nh = np.linalg.norm(H, axis=1)
        res[t] = (nh.mean(), nh.std() / nh.mean(), np.abs(H.mean(1)).mean() / nh.mean())
    return res


def fmt_step(tag):
    if tag == "init":
        return "init"
    n = int(tag)
    return f"{n // 1000}\\,{n % 1000:03d}" if n >= 1000 else str(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="Cfg3_s0")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    run = resolve(a.run)
    blob = torch.load(run / "ckpt.pt", map_location="cpu", weights_only=False)
    trained = sorted(int(x) for x in blob["meta"]["trained"])
    net = model_mod.Transformer(model_mod.Config(**blob["cfg"]))
    got = attach(net)

    rows = []
    for s in STEPS:
        if s is None:
            torch.manual_seed(a.seed)
            tmp = model_mod.Transformer(model_mod.Config(**blob["cfg"]))
            net.load_state_dict(tmp.state_dict())
            tag = "init"
        else:
            f = run / "snap" / ("%07d.pt" % s)
            if not f.exists():
                continue
            net.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
            tag = str(s)
        net.eval()
        cells = {}
        # one pass per (layer, position) pair; the hook records all layers anyway
        for pos in sorted({p for _, p in COLS}):
            acc = {t: [] for t in ("ln1", "ln2", "ln_final")}
            for m in trained:
                r = stats(net, got, m, pos)
                for t in acc:
                    acc[t].append(r[t])
            for t in acc:
                cells[(t, pos)] = tuple(np.array(acc[t]).mean(0))
        rows.append((tag, [cells[c] for c in COLS]))

    print("\n  %s   h-entry: mean ||h||, rel.sd, mean|mu|/mean||h||" % a.run)
    head = "  %8s" % "step"
    for (t, pos) in COLS:
        head += "%28s" % ("%s at position %d" % (t, pos))
    print(head)
    for tag, vals in rows:
        print("  %8s" % tag + "".join("%28s" % ("%.3g  %.3f  %.3f" % v) for v in vals))

    print("\n  LaTeX rows")
    for tag, vals in rows:
        print("  %-10s & %s \\\\" % (fmt_step(tag),
                                     " & ".join("%.3g & %.3f & %.3f" % v for v in vals)))


if __name__ == "__main__":
    main()

