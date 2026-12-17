r"""The hybrid rotational model of the rotationality appendix, measured on P and on R = P - E.

For a fixed modulus m and second operand b the matrix is M[a, l] with rows the first operand a = 0..m-1
and columns the answer index l = 0..N-1.  The hybrid fit is

    Mhat[a, l] = phi_blk((l - a) mod m)      for l <= m-1, the top-left m x m block
    Mhat[a, l] = phi_out                     for l >= m,   a single constant

with

    phi_blk(d) = (1/m) sum_a M[a, (a + d) mod m],     phi_out = mean of M over the outside block,

so the block is rotational in the usual sense and the outside is constant.  The two fitted parts are
disjoint supports, so their energies add and

    expl(M) = ||Mhat||^2 / ||M||^2 = 1 - ||M - Mhat||^2 / ||M||^2

is the explained fraction reported for the whole matrix.  Rows of the table: expl(R), expl(P) and the rms
per element of each matrix; entries are averaged over the second operand b and over the trained moduli of
the run.

    python scripts/rot_hybrid.py --config Cfg3 --seeds 0 1 2
    python scripts/rot_hybrid.py --config Cfg3 --seeds 0 --steps 500
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import model as model_mod  # noqa: E402

EQU, POS, N = 80, 3, 80
STEPS = [None, 500, 1000, 2000, 5000, 20000, 50000, 100000, 300000]


def resolve(name):
    p = Path(name)
    if p.is_absolute():
        return p
    for base in (HERE.parent / "runs", HERE.parent / "runs_archive"):
        if (base / name).is_dir():
            return base / name
    raise SystemExit(f"no such run: {name}")


@torch.no_grad()
def probs(net, m, chunk=8192):
    """P[a, b, l], the answer distribution at modulus m for operands (a, b)."""
    aa, bb = np.meshgrid(np.arange(m), np.arange(m), indexing="ij")
    aa, bb = aa.ravel(), bb.ravel()
    P = np.zeros((len(aa), N))
    for s in range(0, len(aa), chunk):
        e = min(s + chunk, len(aa))
        tok = torch.tensor(np.stack([aa[s:e], bb[s:e], np.full(e - s, m),
                                     np.full(e - s, EQU)], 1))
        P[s:e] = torch.softmax(net(tok)[:, POS, :], -1).double().cpu().numpy()[:, :N]
    return P.reshape(m, m, N)


def explained(M):
    """explained fraction of the hybrid fit and the rms per element of M."""
    m, n = M.shape
    a = np.arange(m)[:, None]
    blk = M[:, :m]
    d = (np.arange(m)[None, :] - a) % m
    # phi_blk(d) is the mean of the block entries on the level set d
    s = np.zeros(m)
    c = np.zeros(m)
    np.add.at(s, d.ravel(), blk.ravel())
    np.add.at(c, d.ravel(), 1.0)
    phi = s / np.maximum(c, 1.0)
    fit = np.zeros_like(M)
    fit[:, :m] = phi[d]
    if n > m:
        fit[:, m:] = M[:, m:].mean()
    tot = float((M ** 2).sum())
    res = float(((M - fit) ** 2).sum())
    return 1.0 - res / max(tot, 1e-300), np.sqrt(tot / (m * n))


def measure(net, trained):
    acc = np.zeros(6)
    n = 0
    for m in trained:
        P = probs(net, m)
        a = np.arange(m)
        for b in range(m):
            Pb = P[:, b, :]
            e = np.zeros_like(Pb)
            e[a, (a + b) % m] = 1.0
            for j, M in enumerate((Pb - e, Pb)):
                ex, rms = explained(M)
                acc[2 * j] += ex
                acc[2 * j + 1] += rms
                acc[4 + j] += float(M[:, m:].mean()) if M.shape[1] > m else 0.0
            n += 1
    return acc / n


def fmt(tag):
    if tag == "init":
        return "init"
    k = int(tag)
    return f"{k // 1000}\\,{k % 1000:03d}" if k >= 1000 else str(k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="Cfg3")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--steps", nargs="+", default=["init"] + [x for x in STEPS[1:]])
    ap.add_argument("--latex", action="store_true", help="print the table rows instead of the readable table")
    args = ap.parse_args()
    res = {}
    for seed in args.seeds:
        run = resolve(f"{args.config}_s{seed}")
        blob = torch.load(run / "ckpt.pt", map_location="cpu", weights_only=False)
        trained = sorted(int(x) for x in blob["meta"]["trained"])
        for s in [x if x == "init" else int(x) for x in args.steps]:
            if s == "init":
                torch.manual_seed(seed)
                net = model_mod.Transformer(model_mod.Config(**blob["cfg"]))
                tag = "init"
            else:
                f = run / "snap" / ("%07d.pt" % s)
                if not f.exists():
                    continue
                net = model_mod.Transformer(model_mod.Config(**blob["cfg"]))
                net.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
                tag = str(s)
            net.eval()
            res.setdefault(tag, []).append(measure(net, trained))
    print("\n  %s   hybrid fit: rotational on the block, constant outside" % args.config)
    print("  %8s   expl(R)   expl(P)   |R|      |P|      phi_out(R)  phi_out(P)" % "step")
    print("  " + " " * 8 + "   (mean over the %d seeds)" % len(args.seeds))
    for tag, vs in res.items():
        v = np.mean(vs, axis=0)
        print("  %8s   %.3f     %.3f     %.4f   %.4f    %.2e    %.2e"
              % (fmt(tag), v[0], v[2], v[1], v[3], v[4], v[5]))
    if args.latex:
        print("\n  LaTeX rows")
        for tag, vs in res.items():
            per = [x[0] for x in vs]
            perP = [x[2] for x in vs]
            rms = np.mean([x[1] for x in vs])
            rmsP = np.mean([x[3] for x in vs])
            po = np.mean([x[4] for x in vs]); poP = np.mean([x[5] for x in vs])
            print("  %-8s & %s & %s & %.3f & %.3f & %.2e & %.2e \\\\"
                  % (fmt(tag), " / ".join("%.3f" % x for x in per), " / ".join("%.3f" % x for x in perP),
                     rms, rmsP, po, poP))


if __name__ == "__main__":
    main()


