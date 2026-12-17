r"""Verify tab_clock_raw.py forward passes against training-time metrics.json.

For every run and every modulus (trained + held-out) we recompute the full-model accuracy with
the same forward pass used by tab_clock_raw.py and compare it to the per-modulus accuracy
the training script stored in metrics.json (a different code path).  A max discrepancy ~0
certifies that the representations x -- and hence the class means and the fixed clock built
from them -- are the right ones.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import model as model_mod  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
EQU, POS = 80, 3
N = 80

RUNS = ["Cfg1_s0", "Cfg1_s1", "Cfg1_s2",
        "Cfg2_s0", "Cfg2_s1", "Cfg2_s2",
        "Cfg3_s0", "Cfg3_s1", "Cfg3_s2",
        "Cfg4_s0", "Cfg4_s1", "Cfg4_s2",
        "Cfg5_s0", "Cfg5_s1", "Cfg5_s2",
        "CfgM_s0", "CfgM_s1", "CfgM_s2"]


def full_acc(net, m, sep, mod0):
    aa, bb = np.meshgrid(np.arange(m), np.arange(m), indexing="ij")
    A, B = aa.ravel().astype(np.int64), bb.ravel().astype(np.int64)
    mt = (mod0 + (m - 37)) if sep else m
    seq = torch.stack([torch.tensor(A, device=DEV), torch.tensor(B, device=DEV),
                       torch.full((len(A),), mt, device=DEV, dtype=torch.long),
                       torch.full((len(A),), EQU, device=DEV, dtype=torch.long)], 1)
    with torch.no_grad():
        logits = net(seq)
    z = logits[:, POS, :N].double().cpu().numpy()
    s0 = (A + B) % m
    return float((z.argmax(1) == s0).mean())


def main():
    print("\n  forward-pass verification against metrics.json")
    print("    %-9s  max |mine - metrics|   #moduli checked" % "run")
    worst = 0.0
    for run in RUNS:
        ck = HERE.parent / "runs" / run / "ckpt.pt"
        mj = HERE.parent / "runs" / run / "metrics.json"
        if not (ck.exists() and mj.exists()):
            print("    %-9s  MISSING" % run)
            continue
        blob = torch.load(ck, map_location="cpu", weights_only=False)
        net = model_mod.Transformer(model_mod.Config(**blob["cfg"])).to(DEV)
        net.load_state_dict(blob["sd"]); net.eval()
        meta = blob["meta"]
        trained = [int(m) for m in meta["trained"]]
        held = [int(m) for m in meta["held_out"]]
        sep = bool(meta.get("separate_modulus", False))
        mod0 = meta.get("MOD0")
        stored = json.loads(mj.read_text(encoding="utf-8"))

        maxdiff, n = 0.0, 0
        for m in trained + held:
            key = "trained" if m in trained else "held_out"
            theirs = stored[key][str(m)]
            mine = full_acc(net, m, sep, mod0)
            maxdiff = max(maxdiff, abs(mine - theirs))
            n += 1
        worst = max(worst, maxdiff)
        flag = "  <-- CHECK" if maxdiff > 1e-4 else ""
        print("    %-9s  %.2e            %d%s" % (run, maxdiff, n, flag))
        net.cpu()
    print("\n  worst discrepancy over all runs: %.2e" % worst)
    print("  (should be ~1e-7 or smaller; anything >1e-4 means a forward-pass bug)")
    if worst > 1e-4:
        raise SystemExit(f"forward-pass verification failed: worst discrepancy {worst:.2e}")


if __name__ == "__main__":
    main()
