r"""When does each layer acquire its Fourier content, and in what order?

The run is followed through the snapshots of its weights, and for each one the quantities that end up
"sparse" in Fourier are measured:

  the embedding E (81 x 128).  k90 is the number of frequency indices, along the token index, needed for
  90% of the energy; the dominant share is the fraction of the energy in the largest single frequency.
  A random embedding gives k90 = 36 of 41 and a dominant share of 2.4%, which is what the dotted
  reference line marks.

  the unembedding U, measured the same way.

  the attention matrices and W_in: their ordinary rank (the count of singular values above 1e-6 of the
  largest) and their effective rank (exp of the entropy of the normalised singular values).  Ordinary
  ranks are drawn dashed, effective ranks solid.

  the transformed embedding E W_V, which asks whether the Fourier content of the token direction is
  created by the value map or merely carried through it.

  the cross-entropy and the accuracy, on a fixed 4096-pair sample drawn once, so that the structural
  quantities can be read against the phase in which the model learns the task at all.

Three decisions about the presentation.  The horizontal axis is logarithmic, because the structure forms
within the first few thousand steps while the loss and accuracy settle only by a hundred thousand, and on a
linear axis the first phase is invisible.  Grey vertical lines mark the four transitions the figure is
about, computed from the data rather than placed by hand.  Each curve is drawn twice, faint for the raw
snapshot values and heavy for a running median of five, since after 2e4 steps the snapshot-to-snapshot
variation is much larger than the trend.

    python scripts/development.py --run Cfg3_s0            # every 5th snapshot (default)
    python scripts/development.py --run Cfg3_s0 --stride 1 # every snapshot
"""
from __future__ import annotations

import argparse
import json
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

EQU, POS = 80, 3
DEV = "cuda" if torch.cuda.is_available() else "cpu"
OUT = HERE.parent / "figures"


def fourier_stats(Y):
    """k90, k99 (the zero mode included, counting from the largest share), the dominant share, the
    dominant index, and the share-weighted centroid of the two leading bins.  The centroid is used
    for the pitch panel because the true frequency is generally not an integer multiple of 1/N, so
    the energy splits across two adjacent bins and the argmax jumps between them."""
    L = Y.shape[0]
    F = np.fft.rfft(Y, axis=0)
    e = (np.abs(F) ** 2).sum(1)
    e[1:] *= 2.0
    if L % 2 == 0:
        e[-1] /= 2.0
    amp = np.sqrt(e)
    sh = e / e.sum()
    # the peak cluster: bins carrying at least half the largest share, which is the split line when the
    # true frequency falls between two bins, and a single bin when it does not
    peak = sh.max()
    idx = np.where(sh >= 0.5 * peak)[0] + 1
    cen = float((idx * sh[idx - 1]).sum() / sh[idx - 1].sum() / L)
    cum = np.cumsum(np.sort(sh)[::-1])
    return (int(np.searchsorted(cum, 0.90)) + 1,
            int(np.searchsorted(cum, 0.99)) + 1,
            float(sh.max()), int(np.argmax(amp)) + 1, cen)


def rank_stats(A):
    s = np.linalg.svd(A, compute_uv=False)
    s = s[s > s[0] * 1e-12]
    rk = int((s > s[0] * 1e-6).sum())
    p = s / s.sum()
    eff = float(np.exp(-(p * np.log(p)).sum()))
    return rk, eff


def running_median(x, k=5):
    x = np.asarray(x, dtype=float)
    if len(x) < k:
        return x
    pad = k // 2
    xp = np.pad(x, pad, mode="edge")
    return np.array([np.median(xp[i:i + k]) for i in range(len(x))])


def draw(ax, st, y, color, label, lw=1.6):
    """Faint raw curve with the running median on top."""
    ax.plot(st, y, "-", color=color, lw=0.7, alpha=0.25)
    ax.plot(st, running_median(y), "-", color=color, lw=lw, label=label)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="Cfg3_s0")
    ap.add_argument("--stride", type=int, default=5, help="use every Nth snapshot")
    ap.add_argument("--until", type=int, default=None, help="stop at this step")
    ap.add_argument("--linear-x", action="store_true", help="use a linear rather than a log x axis")
    args = ap.parse_args()
    snapdir = HERE.parent / "runs" / args.run / "snap"
    grid = snapdir.parent / "snap_grid.json"
    if grid.exists():
        g = json.loads(grid.read_text(encoding="utf-8"))
        steps = range(g["first"], g["last"] + 1, g["interval"] * args.stride)
        files = [f for s in steps if (f := snapdir / f"{s:07d}.pt").exists()]
    else:
        files = sorted(snapdir.glob("*.pt"))[::args.stride]
    if args.until:
        files = [f for f in files if int(f.stem) <= args.until]
    blob = torch.load(HERE.parent / "runs" / args.run / "ckpt.pt", map_location="cpu",
                      weights_only=False)
    cfg = model_mod.Config(**blob["cfg"])
    meta = blob["meta"]

    rng = np.random.default_rng(0)
    tr = [int(m) for m in meta["trained"]]
    barred = [int(v) for v in meta["barred"]]
    probes = []
    for _ in range(4096):
        m = tr[rng.integers(len(tr))]
        a = rng.integers(m)
        b = rng.integers(m)
        while a in barred or b in barred:
            a = rng.integers(m)
            b = rng.integers(m)
        probes.append((int(a), int(b), m))
    probe = torch.tensor([[a, b, m, EQU] for a, b, m in probes], device=DEV)
    a_all = torch.tensor([a for a, b, m in probes], device=DEV)
    b_all = torch.tensor([b for a, b, m in probes], device=DEV)
    m_all = torch.tensor([m for a, b, m in probes], device=DEV)
    truth = torch.tensor([(a + b) % m for a, b, m in probes], device=DEV)

    rows = []
    for f in files:
        sd = torch.load(f, map_location="cpu", weights_only=True)
        E = sd["tok_emb"].numpy().astype(np.float64)
        U = sd["unembed"].numpy().astype(np.float64)
        W = {k: sd[f"blocks.0.attn.{k}"].numpy().astype(np.float64)
             for k in ("W_Q", "W_K", "W_V", "W_O")}
        Win = sd["blocks.0.mlp.W_in"].numpy().astype(np.float64)
        net = model_mod.Transformer(cfg).to(DEV)
        net.load_state_dict(sd)
        net.eval()
        with torch.no_grad():
            lg = net(probe)[:, POS, :]
            hit = (lg[:, :80].argmax(-1) == truth)
            nw = (a_all + b_all) < m_all
            acc = float(hit.double().mean())
            acc_nw = float(hit[nw].double().mean())
            acc_w = float(hit[~nw].double().mean())
            loss = float(torch.nn.functional.cross_entropy(lg, truth, reduction="mean"))
        net.cpu()
        k90e, k99e, she, qe, ce = fourier_stats(E)
        k90u, k99u, shu, qu, cu = fourier_stats(U)
        k90v, _, _, _, _ = fourier_stats(E @ W["W_V"])
        rq, eq = rank_stats(W["W_Q"])
        rk, ek = rank_stats(W["W_K"])
        rv, ev = rank_stats(W["W_V"])
        ro, eo = rank_stats(W["W_O"])
        ri, ei = rank_stats(Win)
        ru, eu = rank_stats(U)
        rows.append(dict(step=int(f.stem), acc=acc, loss=loss, k90e=k90e, k99e=k99e, she=she,
                         k90u=k90u, k99u=k99u, shu=shu, k90v=k90v,
                         rq=rq, eq=eq, rk=rk, ek=ek, rv=rv, ev=ev, ro=ro, eo=eo,
                         ri=ri, ei=ei, ru=ru, eu=eu,
                         acc_nw=acc_nw, acc_w=acc_w))

    hdr = (f"\n  {args.run}: {len(files)} snapshots, {files[0].stem} to {files[-1].stem}\n"
           f"  {'step':>7}{'loss':>7}{'acc':>7}{'k90 E':>7}{'share E':>9}{'k90 U':>7}"
           f"{'share U':>9}{'rank U':>8}{'eff U':>7}{'rank K':>8}{'eff K':>7}{'eff V':>7}"
           f"{'eff O':>7}{'eff in':>8}")
    print(hdr)
    for r in rows:
        print(f"  {r['step']:>7}{r['loss']:>7.3f}{100 * r['acc']:>6.1f}%{r['k90e']:>7}"
              f"{100 * r['she']:>8.0f}%{r['k90u']:>7}{100 * r['shu']:>8.0f}%{r['ru']:>8}"
              f"{r['eu']:>7.1f}{r['rk']:>8}{r['ek']:>7.1f}{r['ev']:>7.1f}{r['eo']:>7.1f}"
              f"{r['ei']:>8.1f}")

    # --- the four transitions, read off the data -----------------------------
    def first(key, pred):
        for r in rows:
            if pred(r[key]):
                return r["step"]
        return None

    t_u = first("k90u", lambda v: v <= 6)          # the unembedding's spectrum forms
    t_e = first("k90e", lambda v: v <= 8)          # the embedding's spectrum forms
    t_k = first("rk", lambda v: v <= 10)           # the ordinary rank of W_K reaches 4
    t_a = first("acc", lambda v: v >= 0.5)         # accuracy passes one half
    marks = [(t, lab) for t, lab in ((t_u, "unembedding spectral"), (t_e, "embedding spectral"),
                                     (t_k, "attention rank"), (t_a, "accuracy 50\\%"))
             if t is not None]
    print("\n  transitions:")
    for t, lab in marks:
        print("    step %6d  %s" % (t, lab))

    st = [r["step"] for r in rows]
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.5))
    axes = axes.ravel()

    def vlines(ax):
        for t, _ in marks:
            ax.axvline(t, color="0.55", ls="--", lw=0.8, zorder=0)

    # --- panel 1: sparsity of the embedding and the unembedding --------------
    ax = axes[0]
    draw(ax, st, [r["k90e"] for r in rows], "tab:blue", "embedding $E$")
    draw(ax, st, [r["k90u"] for r in rows], "tab:red", "unembedding $U$")
    draw(ax, st, [r["k90v"] for r in rows], "tab:green", "$E\\,W_V$", lw=1.2)
    ax.axhline(37.5, color="0.4", ls=":", lw=1.0, label="random $E$ (37-38 of 41)")
    vlines(ax)
    ax.plot([], [], ls="--", color="0.55", lw=0.8, label="transitions")
    ax.set_ylabel("frequencies for 90% of energy", fontsize=7)
    ax.legend(fontsize=5.8, loc="upper right"); ax.grid(alpha=0.3)

    # --- panel 2: rank and effective rank -----------------------------------
    ax = axes[1]
    for key, lab, col, dashed in (("rk", "rank $W_K$", "tab:purple", True),
                                  ("ru", "rank $U$", "tab:red", True),
                                  ("eq", "eff. rank $W_Q$", "tab:orange", False),
                                  ("ek", "eff. rank $W_K$", "tab:purple", False),
                                  ("ev", "eff. rank $W_V$", "tab:green", False),
                                  ("eo", "eff. rank $W_O$", "tab:brown", False),
                                  ("ei", "eff. rank $W_{\\rm in}$", "tab:gray", False),
                                  ("eu", "eff. rank $U$", "tab:red", False)):
        draw(ax, st, [r[key] for r in rows], col,
             ("--  " if False else "") + lab, lw=1.0 if dashed else 1.4)
        if dashed:
            ax.lines[-2].set_linestyle("--")
            ax.lines[-1].set_linestyle("--")
    vlines(ax)
    ax.set_ylabel("rank / effective rank", fontsize=7)
    ax.legend(fontsize=5.2, ncol=2, loc="upper right"); ax.grid(alpha=0.3)

    # --- panel 3: where the accuracy comes from ------------------------------
    ax = axes[2]
    draw(ax, st, [100 * r["acc_nw"] for r in rows], "tab:blue",
         "$a+b<m$ (no reduction)", lw=1.4)
    draw(ax, st, [100 * r["acc_w"] for r in rows], "tab:red",
         r"$a+b \geq m$ (reduction)", lw=1.4)
    vlines(ax)
    ax.set_ylabel("accuracy on the same sample (%)", fontsize=7)
    ax.set_ylim(-3, 103)
    ax.legend(fontsize=5.5, loc="center right", framealpha=0.9); ax.grid(alpha=0.3)

    # --- panel 4: loss and accuracy -----------------------------------------
    ax = axes[3]
    draw(ax, st, [r["loss"] for r in rows], "tab:red", "cross-entropy")
    ax.set_ylabel("cross-entropy on the sample", fontsize=7, color="tab:red")
    ax.set_yscale("log")
    ax.tick_params(axis="y", labelsize=7, colors="tab:red")
    ax2 = ax.twinx()
    draw(ax2, st, [100 * r["acc"] for r in rows], "black", "accuracy", lw=1.6)
    ax2.set_ylabel("accuracy (%)", fontsize=7)
    ax2.tick_params(axis="y", labelsize=7)
    vlines(ax)
    ax.set_xlabel("step", fontsize=7)
    l1, lab1 = ax.get_legend_handles_labels()
    l2, lab2 = ax2.get_legend_handles_labels()
    ax.legend(l1[::2] + l2[::2], lab1[::2] + lab2[::2], fontsize=5.8, loc="center right")
    ax.grid(alpha=0.3)

    for a in axes:
        if args.linear_x:
            a.set_xscale("linear")
        else:
            a.set_xscale("log")
            a.set_xlim(st[0], st[-1])
        a.tick_params(labelsize=6)
    fig.tight_layout(w_pad=1.0, h_pad=0.6)
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"development_{args.run}.png", dpi=300)
    fig.savefig(OUT / f"development_{args.run}.pdf")
    print(f"\n  written {OUT / (f'development_{args.run}.png')}")


if __name__ == "__main__":
    main()











