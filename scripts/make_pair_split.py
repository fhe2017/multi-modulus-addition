r"""Generation of the pair split used to train any configuration, written out so it can be inspected.

The model never sees a stored file: train_pairs.py rebuilds this split from the configuration
and the seed, which is why the mask is reproducible without being shipped.  This script writes
the same thing to disk and checks it, so the partition can be looked at, counted, and compared
against an earlier build.

For each trained modulus m the procedure is, in this order:

  1. enumerate all m^2 pairs (a, b) in row-major order;
  2. delete every pair in which a barred token occupies an operand slot;
  3. permute the remainder with a generator seeded at 10 000 plus the training seed, advanced
     through the moduli in ascending order, so each modulus gets a different permutation;
  4. withhold the first 20% of that permutation and keep the rest as trainable.

Output, unless --check is given:

    splits/<cfg>_s<seed>_pairs20.npz    trainable and withheld pairs, per modulus
    splits/<cfg>_s<seed>_pairs20.json  the recipe, the counts, and the verification

The check compares a rebuild against the stored file and reports every modulus that differs.

    python scripts/make_pair_split.py --cfg Cfg1 --seed 0
    python scripts/make_pair_split.py --cfg Cfg2 --seed 1 --frac 0.2
    python scripts/make_pair_split.py --cfg Cfg1 --seed 0 --check
    python scripts/make_pair_split.py --cfg Cfg1 --seed 0 --show 37 55
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent          # draft/scripts
DRAFT = HERE.parent                             # draft
REPO = HERE.parents[1]                          # repository root
sys.path.insert(0, str(HERE))                   # the pairsplit.py beside this file

import pairsplit as psplit  # noqa: E402
from train_pairs import LO, HI, config_spec  # noqa: E402

OUTDIR = DRAFT / "splits"


def split_for(cfg: str, seed: int, frac: float):
    ho, barred = config_spec(cfg)
    tr = [m for m in range(LO, HI + 1) if m not in set(ho)]
    split_seed = 10_000 + seed
    split = psplit.build(tr, frac, split_seed, barred=sorted(barred))
    bad = psplit.verify(split, tr, frac, barred=sorted(barred))
    if bad:
        raise SystemExit("pair split failed verification:\n  " + "\n  ".join(bad))
    return tr, ho, sorted(barred), split_seed, split


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="Cfg1",
                    choices=["Cfg1", "Cfg2", "Cfg3", "Cfg4", "Cfg5", "CfgM"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frac", type=float, default=0.2)
    ap.add_argument("--check", action="store_true",
                    help="rebuild and compare against the stored file instead of writing it")
    ap.add_argument("--show", type=int, nargs="*", default=None,
                    help="print the first few pairs of these moduli and stop")
    ap.add_argument("--outdir", default=str(OUTDIR))
    args = ap.parse_args()

    tr, ho, barred, split_seed, split = split_for(args.cfg, args.seed, args.frac)
    info = psplit.counts(split)
    npz = Path(args.outdir) / f"{args.cfg}_s{args.seed}_pairs20.npz"
    meta = Path(args.outdir) / f"{args.cfg}_s{args.seed}_pairs20.json"

    print(f"{args.cfg}_s{args.seed}: {len(tr)} trained moduli {tr[0]}..{tr[-1]}, "
          f"held out {ho if ho else 'nothing'}, barred operands {barred if barred else 'none'}")
    print(f"  split seed {split_seed}, fraction {args.frac}")
    print(f"  pairs: trainable {info['total_train']:,}  withheld {info['total_hold']:,}  "
          f"({100 * info['hold_share']:.2f}% withheld)")
    lo = min(info["per_modulus"]), max(info["per_modulus"])
    print(f"  pairs per modulus: {lo[0]} to {lo[1]}")

    if args.show:
        for m in args.show:
            if m not in split:
                print(f"\n  m = {m}: not in the split (held out, or outside {LO}..{HI})")
                continue
            train, hold = split[m]
            print(f"\n  m = {m}: {len(train):,} trainable, {len(hold):,} withheld")
            print(f"    first trainable pairs: {[divmod(int(i), m) for i in train[:6]]}")
            print(f"    first withheld pairs:  {[divmod(int(i), m) for i in hold[:6]]}")
        return

    if args.check:
        if not npz.exists():
            raise SystemExit(f"{npz} does not exist, nothing to check against")
        stored = np.load(npz)
        bad = []
        for m in tr:
            for part, arr in (("train", split[m][0]), ("hold", split[m][1])):
                key = f"{part}_{m}"
                if key not in stored.files or not np.array_equal(stored[key], arr):
                    bad.append(key)
        print(f"  checked against {npz}: "
              + ("identical in every array" if not bad else f"{len(bad)} differ: {bad[:8]}"))
        return

    Path(args.outdir).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz,
                        **{f"train_{m}": split[m][0] for m in tr},
                        **{f"hold_{m}": split[m][1] for m in tr})
    meta.write_text(json.dumps(dict(
        cfg=args.cfg, seed=args.seed, frac=args.frac, split_seed=split_seed,
        held_out=ho, barred=barred, trained=tr, range=[LO, HI],
        total_train=info["total_train"], total_hold=info["total_hold"],
        hold_share=info["hold_share"], per_modulus=info["per_modulus"],
        convention="row-major (a, b); barred operands deleted first; permutation seeded at "
                   "10000 + seed, advanced through the moduli in ascending order; the first "
                   "frac of each permutation is withheld",
    ), indent=2), encoding="utf-8")
    print(f"  wrote {npz.name} and {meta.name} in {args.outdir}")


if __name__ == "__main__":
    main()
