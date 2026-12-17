r"""Train one run of a configuration on a 20% pair-level hold-out.

Every trained modulus withholds 20% of its (post-bar) pairs, using pairsplit.py.  The split is
deterministic from the configuration, seed and barred set, and the analysis rebuilds it from
the same module.  The training objective and optimization match the paper: the model (one
block, d=128, d_mlp=1024, 4 heads, LayerNorm in the block, GELU, untied unembedding, context
4; for CfgM the input vocabulary is 124 with an 81-row unembedding), the optimiser (AdamW,
lr 1e-3, betas (0.9, 0.98), decoupled weight decay 1.0), 300,000 steps of batch 512, and the
target (a + b) mod m supervised at the EQ position alone.
The sampling distribution is unchanged: draw a modulus uniformly from the trained set, then
draw a pair uniformly from that modulus's trainable pairs.  The batch is assembled on the GPU
from a device-resident trainable-pair table, so no data crosses the bus during training.

Configurations.

    Cfg1   hold out {40, 47, 55, 64, 73}; 38 moduli trained
    Cfg2   hold out the same five and bar token 50 from the operand slots; 38 trained
    Cfg3   hold out nothing; 43 trained, the control
    Cfg4   all 43 moduli trained, with tokens {45, 50, 55, 60, 65, 70, 75, 79} barred as operands
    Cfg5   hold out two blocks of five consecutive moduli (45--49 and 62--66)
    CfgM   all 43 moduli trained, with dedicated modulus tokens 81--123

    python scripts/train_pairs.py --cfg Cfg1 --seed 0
    python scripts/train_pairs.py --cfg Cfg1 --seed 0 --steps 2000
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve()          # scripts/train_pairs.py
REPO = HERE.parents[1]                   # repository root
CODE = HERE                              # the model definition
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(HERE.parent))     # the pairsplit.py that sits beside this file

import model as model_mod  # noqa: E402
import pairsplit as psplit  # noqa: E402

NUM, EQ, VOCAB, CTX, POS = 80, 80, 81, 4, 3
LO, HI = 37, 79
UNSEEN = [40, 47, 55, 64, 73]
BAR_TOKEN = 50
# Cfg4: these tokens are never operands, but all of them are still moduli.  Token 79 is in the
# list only for symmetry: operands satisfy a, b < m <= 79, so 79 can never occupy an operand slot
# and barring it changes nothing.
MODULUS_ONLY = [45, 50, 55, 60, 65, 70, 75, 79]
# Cfg5 holds out two runs of five consecutive moduli instead of the five scattered ones of Cfg1, so that a
# withheld modulus is surrounded by withheld neighbours on both sides and the curve has to interpolate
# through a gap rather than extrapolate beside a hole.
UNSEEN_RUNS = [45, 46, 47, 48, 49, 62, 63, 64, 65, 66]
DEV = "cuda" if torch.cuda.is_available() else "cpu"

# Every tensor here is tiny, so a large intra-op thread pool costs more in synchronisation than
# it saves, and the runs are meant to share the machine. One thread each.
torch.set_num_threads(1)


def config_spec(name: str) -> tuple[list[int], set[int]]:
    """(held-out moduli, tokens barred from the operand slots)."""
    if name == "Cfg1":
        return sorted(UNSEEN), set()
    if name == "Cfg2":
        return sorted(UNSEEN), {BAR_TOKEN}
    if name == "Cfg3":
        return [], set()
    if name == "Cfg4":
        return [], set(MODULUS_ONLY)
    if name == "Cfg5":
        return sorted(UNSEEN_RUNS), set()
    if name == "CfgM":
        return [], set()
    raise SystemExit(f"unknown configuration {name!r}")


# CfgM keeps every training detail of Cfg3 and changes one thing: the modulus slot holds a token of
# its own, ids 81..123 for m = 37..79, instead of the number token m.  The number tokens 0..79 are then
# operands only.  The input vocabulary grows to 124 while the unembedding keeps its 81 rows, because a
# modulus token can never be an answer and the read-out is unchanged.
MOD0 = VOCAB                              # first id of the dedicated modulus tokens
def separate_modulus(name: str) -> bool:
    return name == "CfgM"


def mod_token(m, sep: bool):
    """The token that occupies the modulus slot for modulus m."""
    return MOD0 + (m - LO) if sep else m


def make_net(seed: int, vocab_in: int = VOCAB, n_out: int = 0) -> model_mod.Transformer:
    """Model with `vocab_in` input rows and `n_out` unembedding rows (0 = same as vocab_in)."""
    torch.manual_seed(seed)
    cfg = model_mod.Config(vocab_size=vocab_in, n_out=n_out,
                           n_ctx=CTX, d_model=128, n_heads=4, n_layers=1,
                           d_mlp=1024, layernorm="block", act="gelu")
    return model_mod.Transformer(cfg).to(DEV)


@torch.no_grad()
def grid_pred(net, m: int, sep: bool = False) -> torch.Tensor:
    """The model's answer for every (a, b) of modulus m, ordered by a * m + b."""
    idx = torch.arange(m * m, device=DEV)
    a = idx // m
    b = idx % m
    mt = mod_token(m, sep)
    seq = torch.stack([a, b, torch.full_like(a, int(mt)), torch.full_like(a, EQ)], 1)
    return net(seq)[:, POS, :NUM].argmax(-1)


@torch.no_grad()
def evaluate(net, tr, ho, keep_idx, hold_idx, sep: bool = False) -> dict:
    """Per-modulus accuracy on the whole grid, on the seen pairs and on the withheld pairs."""
    out = {"trained": {}, "held_out": {}, "pairs_seen": {}, "pairs_hold": {}}
    for m in tr:
        pred = grid_pred(net, m, sep)
        idx = torch.arange(m * m, device=DEV)
        correct = ((idx // m) + (idx % m)) % m
        k, h = keep_idx[m], hold_idx[m]
        out["trained"][int(m)] = float((pred == correct).float().mean())
        out["pairs_seen"][int(m)] = float((pred[k] == correct[k]).float().mean())
        out["pairs_hold"][int(m)] = float((pred[h] == correct[h]).float().mean())
    for m in ho:
        pred = grid_pred(net, m)
        idx = torch.arange(m * m, device=DEV)
        correct = ((idx // m) + (idx % m)) % m
        out["held_out"][int(m)] = float((pred == correct).float().mean())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True,
                    choices=["Cfg1", "Cfg2", "Cfg3", "Cfg4", "Cfg5", "CfgM"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=300_000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1.0)
    ap.add_argument("--frac", type=float, default=0.2)
    ap.add_argument("--split-seed", type=int, default=None)
    ap.add_argument("--eval-every", type=int, default=25_000)
    ap.add_argument("--moment-every", type=int, default=0,
                    help="also save the Adam moments every N steps (0 = never)")
    ap.add_argument("--ckpt-every", type=int, default=0,
                    help="every N steps, write a snapshot of the WEIGHTS ONLY to "
                         "<out>/snap/<step>.pt.  The optimiser state is not saved, so a "
                         "snapshot is about 1.4 MB and cannot be used to resume.")
    ap.add_argument("--resume", action="store_true",
                    help="continue from runs/<tag>/ckpt.pt if it exists.  The checkpoint "
                         "now carries the optimiser state as well, so a resumed run is the "
                         "same run up to floating point; checkpoints written before this "
                         "flag existed have no optimiser state, and resuming from one "
                         "restarts Adam's moments at zero.")
    ap.add_argument("--compile", action="store_true",
                    help="torch.compile the model with reduce-overhead (CUDA graphs).  The "
                         "step is launch-bound at this size: this cuts the launches per step "
                         "from roughly a hundred to a handful and changes nothing else.")
    ap.add_argument("--outdir", default=str(REPO / "runs"))
    args = ap.parse_args()

    ho, barred = config_spec(args.cfg)
    sep = separate_modulus(args.cfg)
    tr = [m for m in range(LO, HI + 1) if m not in set(ho)]
    split_seed = args.split_seed if args.split_seed is not None else 10_000 + args.seed
    tag = f"{args.cfg}_s{args.seed}"
    out = Path(args.outdir) / tag
    out.mkdir(parents=True, exist_ok=True)
    snapdir = out / "snap"

    split = psplit.build(tr, args.frac, split_seed, barred=sorted(barred))
    bad = psplit.verify(split, tr, args.frac, barred=sorted(barred))
    if bad:
        raise SystemExit("pair split failed verification:\n  " + "\n  ".join(bad))
    info = psplit.counts(split)

    # --- the trainable-pair table, on the device -------------------------------
    n_max = max(len(v[0]) for v in split.values())
    tab = torch.full((len(tr), n_max), 0, dtype=torch.long)
    size = torch.zeros(len(tr), dtype=torch.long)
    for i, m in enumerate(tr):
        t = torch.from_numpy(split[m][0])
        tab[i, :len(t)] = t
        size[i] = len(t)
    tab, size = tab.to(DEV), size.to(DEV)
    tr_t = torch.tensor(tr, device=DEV, dtype=torch.long)
    keep_idx = {m: torch.from_numpy(split[m][0]).to(DEV) for m in tr}
    hold_idx = {m: torch.from_numpy(split[m][1]).to(DEV) for m in tr}

    net = make_net(args.seed, VOCAB + (HI - LO + 1) if sep else VOCAB, VOCAB if sep else 0)
    cfg_dict = dict(vars(net.cfg))
    if args.compile:
        net = torch.compile(net, mode="reduce-overhead", dynamic=False)
    # fused=True runs the whole update in one CUDA kernel instead of roughly a hundred small
    # ones over the 14 parameter tensors.  The update rule is unchanged -- it is the same
    # AdamW arithmetic -- so this affects speed only.
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, betas=(0.9, 0.98),
                            weight_decay=args.wd, fused=(DEV == "cuda"))
    meta = dict(cfg=args.cfg, seed=args.seed, steps=args.steps, batch=args.batch,
                lr=args.lr, wd=args.wd, frac=args.frac, split_seed=split_seed,
                range=[LO, HI], trained=tr, held_out=ho, barred=sorted(barred),
                pair_counts=info["per_modulus"], total_train=info["total_train"],
                total_hold=info["total_hold"], hold_share=info["hold_share"],
                NUM=NUM, EQ=EQ, VOCAB=(VOCAB + (HI - LO + 1) if sep else VOCAB),
                n_out=VOCAB, separate_modulus=sep, MOD0=(MOD0 if sep else None),
                CTX=CTX, POS_PRED=POS,
                d_model=128, d_mlp=1024, n_heads=4, n_layers=1, layernorm="block",
                act="gelu", optimiser="AdamW", betas=[0.9, 0.98])
    (out / "config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    np.savez_compressed(out / "pairs.npz",
                        **{f"train_{m}": split[m][0] for m in tr},
                        **{f"hold_{m}": split[m][1] for m in tr})

    print(f"{tag}: {len(tr)} trained, {len(ho)} held out {ho}"
          + (f", operand slots barred for {sorted(barred)}" if barred else ""))
    print(f"  pairs: trainable {info['total_train']:,}  withheld {info['total_hold']:,} "
          f"({100 * info['hold_share']:.2f}%)  split seed {split_seed}")
    print(f"  {sum(p.numel() for p in net.parameters()):,} parameters, device {DEV}", flush=True)

    t0 = time.time()
    hist = []
    start_step = 0
    ck = out / "ckpt.pt"
    if args.resume and ck.exists():
        blob = torch.load(ck, map_location=DEV, weights_only=False)
        net.load_state_dict(blob["sd"])
        start_step = int(blob.get("step", 0))
        if "opt" in blob:
            opt.load_state_dict(blob["opt"])
            note = "restored"
        else:
            note = "absent from this checkpoint, so Adam's moments restart at zero"
        if (out / "history.json").exists():
            hist = json.loads((out / "history.json").read_text(encoding="utf-8"))
        print(f"  resumed at step {start_step}; optimiser state {note}", flush=True)
    for step in range(start_step + 1, args.steps + 1):
        i = torch.randint(len(tr), (args.batch,), device=DEV)
        m = tr_t[i]
        pick = (torch.rand(args.batch, device=DEV) * size[i]).long()
        packed = tab[i, pick]
        a = packed // m
        b = packed - a * m
        seq = torch.stack([a, b, mod_token(m, sep), torch.full_like(a, EQ)], 1)
        loss = F.cross_entropy(net(seq)[:, POS, :], (a + b) % m)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        if args.ckpt_every and step % args.ckpt_every == 0:
            snapdir.mkdir(exist_ok=True)
            inner = getattr(net, "_orig_mod", net)
            torch.save(inner.state_dict(), snapdir / f"{step:07d}.pt")
            if args.moment_every and step % args.moment_every == 0:
                st = opt.state
                mom = {}
                for name, prm in inner.named_parameters():
                    s = st.get(prm, None)
                    if not s:
                        continue
                    mom[name + ".m"] = s["exp_avg"].detach().cpu().clone()
                    mom[name + ".v"] = s["exp_avg_sq"].detach().cpu().clone()
                torch.save(mom, snapdir / f"{step:07d}.mom.pt")

        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate(net, tr, ho, keep_idx, hold_idx, sep)
            now = time.time()
            rate = (step - start_step) / (now - t0) if now > t0 else 0.0
            med = float(np.median(list(ev["trained"].values())))
            msg = (f"  step {step:>7}  loss {loss.item():.4f}  trained med {100 * med:.2f}% "
                   f"min {100 * min(ev['trained'].values()):.2f}%  "
                   f"seen {100 * np.mean(list(ev['pairs_seen'].values())):.2f}%  "
                   f"withheld {100 * np.mean(list(ev['pairs_hold'].values())):.2f}%")
            if ho:
                msg += (f"  held-out {100 * np.mean(list(ev['held_out'].values())):.2f}%")
            msg += f"  [{now - t0:.0f}s, {rate:.0f} steps/s]"
            print(msg, flush=True)
            hist.append(dict(step=step, loss=float(loss.item()), **ev,
                             elapsed=now - t0))
            torch.save(dict(sd=net.state_dict(), cfg=cfg_dict, meta=meta, step=step,
                            opt=opt.state_dict()), out / "ckpt.pt")
            (out / "history.json").write_text(json.dumps(hist, indent=2), encoding="utf-8")

    ev = evaluate(net, tr, ho, keep_idx, hold_idx, sep)
    (out / "metrics.json").write_text(json.dumps(
        dict(meta=meta, step=args.steps, **ev, elapsed=time.time() - t0), indent=2),
        encoding="utf-8")
    med = float(np.median(list(ev["trained"].values())))
    print(f"\n  {tag} final: trained med {100 * med:.2f}%  min "
          f"{100 * min(ev['trained'].values()):.2f}%  "
          f"seen {100 * np.mean(list(ev['pairs_seen'].values())):.2f}%  withheld "
          f"{100 * np.mean(list(ev['pairs_hold'].values())):.2f}%"
          + (f"  held-out {100 * np.mean(list(ev['held_out'].values())):.2f}%" if ho else "")
          + f"  [{time.time() - t0:.0f}s]")
    if ho:
        print("  held out: " + "  ".join(f"m={m}: {100 * v:.1f}%"
                                         for m, v in ev["held_out"].items()))
    print(f"  wrote {out}")


if __name__ == "__main__":
    main()






