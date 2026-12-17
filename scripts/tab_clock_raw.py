r"""Single source for tab:clock-all-runs (clock + full accuracy, and the clock energy share).

For every run, split by trained vs withheld moduli:
  * clock accuracy    -- the fixed clock F read at the RAW sum a+b through the leakage
                         formula (the m-periodic basis reduces a+b), pooled over all m^2 pairs;
  * full accuracy     -- the model's own argmax over the N answer tokens, pooled over all m^2 pairs;
  * clock energy share -- the "clock, all hands" row of tab:fiber-coverage:
                         mean over moduli of  mean_s ||F(s)||^2 / mean_{(a,b)} ||x(a,b,m)||^2 ,
                         evaluated separately on the trained and the withheld moduli.

Accuracies are pooled over the m^2 pairs of each modulus set (each pair counts once),
rather than averaged over the moduli.  Class means and the fiber energy use all m^2
pairs (seen or not); in Cfg2 this includes the token-50 operand pairs.  Code naming: `F` stores the raw pointwise
mean (the paper's \tilde F) and `FAC` stores the centered clock (the paper's F).
"""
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
T = N - 1

RUNS = ["Cfg1_s0", "Cfg1_s1", "Cfg1_s2",
        "Cfg2_s0", "Cfg2_s1", "Cfg2_s2",
        "Cfg3_s0", "Cfg3_s1", "Cfg3_s2",
        "Cfg4_s0", "Cfg4_s1", "Cfg4_s2",
        "Cfg5_s0", "Cfg5_s1", "Cfg5_s2",
        "CfgM_s0", "CfgM_s1", "CfgM_s2"]


def dirichlet(m, nu):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.abs(nu) < 1e-12, 1.0,
                        (np.sin(np.pi * nu * m) / (m * np.sin(np.pi * nu)))
                        * np.exp(1j * np.pi * nu * (m - 1)))


def forward_pass(net, m, sep, mod0):
    """One forward pass over all m^2 pairs.

    Returns (full accuracy, class means [m, d], mean squared norm over pairs).
    """
    aa, bb = np.meshgrid(np.arange(m), np.arange(m), indexing="ij")
    A = aa.ravel().astype(np.int64)
    B = bb.ravel().astype(np.int64)
    mt = (mod0 + (m - 37)) if sep else m
    seq = torch.stack([torch.tensor(A, device=DEV),
                       torch.tensor(B, device=DEV),
                       torch.full((len(A),), mt, device=DEV, dtype=torch.long),
                       torch.full((len(A),), EQU, device=DEV, dtype=torch.long)], 1)
    keep = {}
    with torch.no_grad():
        logits = net(seq, keep)
    z = logits[:, POS, :N].double().cpu().numpy()
    s0 = (A + B) % m
    acc = float((z.argmax(1) == s0).mean())
    x = keep["resid_final"][:, POS, :].double().cpu().numpy()  # [m^2, d]
    tot = float((x ** 2).sum(1).mean())
    X = x.reshape(m, m, -1)
    sgrid = (aa + bb) % m
    means = np.zeros((m, X.shape[-1]), dtype=X.dtype)
    for s in range(m):
        means[s] = X[sgrid == s].mean(0)
    return acc, means, tot


def main():
    rows = []
    print("\n  clock accuracy, full accuracy, clock energy share  (trained | withheld)")
    for run in RUNS:
        ck = HERE.parent / "runs" / run / "ckpt.pt"
        blob = torch.load(ck, map_location="cpu", weights_only=False)
        net = model_mod.Transformer(model_mod.Config(**blob["cfg"])).to(DEV)
        net.load_state_dict(blob["sd"])
        net.eval()
        U = net.value_unembedding(N).double().cpu().numpy()
        meta = blob["meta"]
        trained = [int(m) for m in meta["trained"]]
        held = [int(m) for m in meta["held_out"]]
        sep = bool(meta.get("separate_modulus", False))
        mod0 = meta.get("MOD0")

        acc, H, tot = {}, {}, {}
        for m in trained + held:
            acc[m], H[m], tot[m] = forward_pass(net, m, sep, mod0)
        d = next(iter(H.values())).shape[-1]

        # raw pointwise mean F (paper: \tilde F); centered clock is FAC (paper: F)
        F = np.zeros((T, d), dtype=np.float64)
        for t in range(T):
            F[t] = np.mean([H[m][t] for m in trained if m > t], axis=0)
        FAC = F - F.mean(0)[None, :]

        tt = np.arange(T)
        bar = {}
        for q in range(1, 40):
            bar[q] = (2.0 / T) * (FAC * np.exp(-2j * np.pi * q * tt / N)[:, None]).sum(0)

        # per-modulus leakage reconstruction of the pullback, evaluated on raw sums
        recon = {}
        for m in trained + held:
            ts = np.arange(2 * m - 1)
            r = np.zeros((len(ts), d), dtype=np.float64)
            for p in range(1, m // 2 + 1):
                ap = np.zeros(d, dtype=np.complex128)
                for q in range(1, 40):
                    ap += bar[q] * dirichlet(m, q / N - p / m)
                vc = np.real(ap)
                vs = -np.imag(ap)
                r += (np.outer(np.cos(2 * np.pi * p * ts / m), vc)
                      + np.outer(np.sin(2 * np.pi * p * ts / m), vs))
            recon[m] = r

        def clock_acc(moduli):
            num = den = 0
            for m in moduli:
                aa, bb = np.meshgrid(np.arange(m), np.arange(m), indexing="ij")
                A = aa.ravel()
                B = bb.ravel()
                t = A + B
                num += int(((recon[m][t] @ U.T).argmax(1) == (A + B) % m).sum())
                den += len(t)
            return num / den if den else None

        def full_acc(moduli):
            num = sum(acc[m] * m * m for m in moduli)
            den = sum(m * m for m in moduli)
            return num / den if den else None

        def share(moduli):
            vals = [(FAC[:m] ** 2).sum(1).mean() / tot[m] for m in moduli]
            return float(np.mean(vals)) if vals else None

        ct, ft = clock_acc(trained), full_acc(trained)
        ch, fh = clock_acc(held), full_acc(held)
        st, sh = share(trained), share(held)
        rows.append((run, ct, ft, ch, fh, st, sh))

        def f4(x):
            return "   ---  " if x is None else "%7.4f" % x

        def f3(x):
            return "  --- " if x is None else "%5.3f" % x

        print("    %-9s  %s %s | %s %s | %s %s"
              % (run, f4(ct), f4(ft), f4(ch), f4(fh), f3(st), f3(sh)))
        net.cpu()

    print("\n  LaTeX rows (clock tr, full tr, clock ho, full ho, share tr, share ho)")
    for run, ct, ft, ch, fh, st, sh in rows:
        def f4(x):
            return "---" if x is None else "$%.4f$" % x

        def f3(x):
            return "---" if x is None else "$%.3f$" % x

        print("    %-9s & %s & %s & %s & %s & %s & %s \\\\"
              % (run, f4(ct), f4(ft), f4(ch), f4(fh), f3(st), f3(sh)))


if __name__ == "__main__":
    main()
