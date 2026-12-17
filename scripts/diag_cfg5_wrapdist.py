"""Cfg5 wrap-distance correlation: withheld moduli are two consecutive blocks 45-49, 62-66."""
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent          # draft/scripts
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import tables_emb as hf  # noqa: E402
import tab_heldout_wrap as hw  # noqa: E402


def pearson(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    xc, yc = x - x.mean(), y - y.mean()
    den = np.sqrt((xc ** 2).sum() * (yc ** 2).sum())
    return float((xc * yc).sum() / den) if den > 1e-12 else 0.0


def fit_cfg5(cfg, seed):
    """Distance to predicted position for Cfg5's withheld moduli, using the Cfg1-style fit."""
    run = f"{cfg}_s{seed}"
    blob = torch.load(HERE.parent / "runs" / run / "ckpt.pt", map_location="cpu", weights_only=False)
    WE = blob["sd"]["tok_emb"].numpy().astype(np.float64)
    trained = sorted(int(m) for m in blob["meta"]["trained"])
    held = sorted(int(m) for m in blob["meta"]["held_out"])

    X = np.stack([WE[m] for m in trained])
    t = np.array([m - hf.LO for m in trained], dtype=float)
    out = hf.fit_window(X, t, hf.L_MOD)  # L_MOD = 43

    def at(m):
        return float(np.linalg.norm(
            WE[m] - hf.pred(out["W"], out["freqs"], np.array([float(m - hf.LO)]), hf.L_MOD)[0])) / out["step"]

    return run, held, {m: at(m) for m in held}, out["Q"], out["loo"]


def main():
    rows = []
    for seed in (0, 1, 2):
        run, held, dist, Q, loo = fit_cfg5("Cfg5", seed)
        acc, _ = hw.measure(run)
        print(f"\n{run}: |S|={Q}, LOO={loo:.2f}")
        print(f"   {'m':>3}  {'dist':>6}  {'wrap%':>6}  {'nowrap%':>7}")
        for m in held:
            d = dist[m]
            w = 100.0 * acc[m]["acc_w"]
            n = 100.0 * acc[m]["acc_n"]
            rows.append((run, m, d, w, n))
            print(f"   {m:>3}  {d:>6.2f}  {w:>6.2f}  {n:>7.2f}")

    # pooled correlation over all (run, modulus) cells
    dist = np.array([r[2] for r in rows])
    wrap = np.array([r[3] for r in rows])
    nowrap = np.array([r[4] for r in rows])
    print(f"\npooled over {len(rows)} cells:")
    print(f"  distance vs wrap     r={pearson(dist, wrap):+.3f}")
    print(f"  distance vs no-wrap  r={pearson(dist, nowrap):+.3f}")

    # per-run (10 cells each)
    for seed in (0, 1, 2):
        sel = [i for i, r in enumerate(rows) if r[0] == f"Cfg5_s{seed}"]
        d = [rows[i][2] for i in sel]
        w = [rows[i][3] for i in sel]
        n = [rows[i][4] for i in sel]
        print(f"  Cfg5_s{seed}: wrap r={pearson(d, w):+.3f}  no-wrap r={pearson(d, n):+.3f}  (n={len(sel)})")


if __name__ == "__main__":
    main()
