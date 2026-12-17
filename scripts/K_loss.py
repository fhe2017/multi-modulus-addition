r"""Cfg3_s0 during training: K_90, K_95, K_99 of the unembeddings and of the representation, with the
zero mode included, and the loss.

Notation.  For a spectrum e_0, e_1, ... (e_0 the zero mode) let

    K_f = the number of harmonics, sorted from largest and counting the zero mode,
          needed to reach the fraction f of the TOTAL energy.

So K_f includes the mean: if the mean alone exceeds f, then K_f = 1.

Quantity 1, the unembeddings: U_i = W_U[i,:], i = 0..N-1 with N = 80, transformed over the answer index,
    Uhat_q = sum_i U_i e^{-2 pi i q i / N} ,   e_q = ||Uhat_q||^2    (one-sided).
Quantity 2, the representation: x_alpha = final_3(alpha,b,m) at fixed b, transformed over the operand
index, e_p = || sum_alpha x_alpha e^{-2 pi i p alpha / m} ||^2, averaged over b and over the trained
moduli.  Quantity 3, the loss: the cross-entropy of the correct answer, averaged over all pairs of a
modulus and then over the trained moduli.  DC share is e_0 as a fraction of the total.

    python scripts/K_loss.py --run Cfg3_s0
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


def Kf(e, frac):
    """Number of frequencies, the zero mode included, sorted from largest, needed to reach the
    fraction `frac` of the TOTAL energy.  Matches the paper's K_alpha definition."""
    t = np.cumsum(np.sort(e)[::-1])
    return int(np.searchsorted(t, frac * t[-1]) + 1)


def onesided(F, n):
    """Fold a real length-n signal's rfft (shape [n//2+1, d]) to one-sided per-bin energy.

    Bins 1..n//2-1 are doubled for their Hermitian pairs; the Nyquist bin (even n) is not.
    """
    e = np.linalg.norm(F, axis=1) ** 2
    e[1:] *= 2.0
    if n % 2 == 0:
        e[-1] /= 2.0
    return e


@torch.no_grad()
def unembed(net):
    U = net.unembed.detach().double().cpu().numpy()[:N]
    A = np.fft.rfft(U, axis=0)
    e = np.abs(A) ** 2
    e[1:-1] *= 2.0
    tot = e.sum(1)
    qpk = int(np.argmax(tot[1:])) + 1
    return (Kf(tot, 0.90), Kf(tot, 0.95), Kf(tot, 0.99), float(tot[0] / tot.sum()), qpk / N)


@torch.no_grad()
def curve(net, m, chunk=4096):
    bb, kk = np.meshgrid(np.arange(m), np.arange(m), indexing="ij")
    bb, kk = bb.ravel(), kk.ravel()
    X = np.zeros((len(bb), net.cfg.d_model))
    lo = np.zeros(len(bb))
    for s in range(0, len(bb), chunk):
        e = min(s + chunk, len(bb))
        tok = torch.tensor(np.stack([kk[s:e], bb[s:e], np.full(e - s, m),
                                     np.full(e - s, EQU)], 1))
        keep: dict = {}
        logits = net(tok, keep)
        X[s:e] = keep["resid_final"][:, POS, :].double().cpu().numpy()
        tgt = (torch.tensor(kk[s:e]) + torch.tensor(bb[s:e])) % m
        lo[s:e] = torch.nn.functional.cross_entropy(logits[:, POS, :], tgt,
                                                   reduction="none").double().cpu().numpy()
    return X.reshape(m, m, -1), float(lo.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="Cfg3_s0")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    run = resolve(a.run)
    blob = torch.load(run / "ckpt.pt", map_location="cpu", weights_only=False)
    trained = sorted(int(x) for x in blob["meta"]["trained"])
    net = model_mod.Transformer(model_mod.Config(**blob["cfg"]))
    print("\n  %s   K_90, K_95, K_99 with the zero mode included, and the loss" % a.run)
    print("  %8s%7s%7s%7s%10s%8s%7s%7s%7s%10s%8s%9s"
          % ("step", "K90 U", "K95 U", "K99 U", "DC U", "top f U",
             "K90 x", "K95 x", "K99 x", "DC x", "top f x", "loss"))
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
        u90, u95, u99, du, qu = unembed(net)
        x90, x95, x99, dx, xq, loss = [], [], [], [], [], []
        for m in trained:
            X, lo = curve(net, m)
            loss.append(lo)
            sh = []
            for b in range(m):
                e = onesided(np.fft.rfft(X[b], axis=0), m)
                sh.append(e / e.sum())
            S = np.mean(sh, 0)
            x90.append(Kf(S, 0.90))
            x95.append(Kf(S, 0.95))
            x99.append(Kf(S, 0.99))
            dx.append(S[0])
            xq.append((int(np.argmax(S[1:])) + 1) / m)
        print("  %8s%7d%7d%7d%10.3f%8.3f%7.1f%7.1f%7.1f%10.3f%8.3f%9.4f"
              % (tag, u90, u95, u99, du, qu, float(np.mean(x90)), float(np.mean(x95)),
                 float(np.mean(x99)), float(np.mean(dx)), float(np.mean(xq)),
                 float(np.mean(loss))))


if __name__ == "__main__":
    main()






