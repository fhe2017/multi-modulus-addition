r"""A pair-level hold-out inside the trained moduli.

Why this exists.  Every run reported in the paper withholds 20% of the pairs inside each
trained modulus, so the model never trains on those pairs.  Accuracy on them measures transfer
within a modulus rather than recall of a stored addition table.  This pair-level hold-out is
part of the training data, not an after-the-fact evaluation.

What is built.  For each modulus m, the m^2 pairs (a, b) are enumerated in row-major order, so
a pair is identified by the single integer a * m + b.  Pairs with a or b in the barred set are
removed first (Cfg2 bars token 50 from the operand slots; Cfg4 bars its modulus-only tokens),
and then a uniformly random fraction
of what remains is withheld.  So for a configuration with no barred token the split is exactly
(1 - fraction) of the grid trained and fraction withheld; with a barred token the withheld
count is the fraction applied after the bar, and the barred pairs appear in neither part.

Determinism.  The permutation comes from numpy's default_rng seeded with `seed`, advanced
across the moduli in ascending order of m.  The same (moduli, fraction, seed, barred) always
gives the same split, so a training run and a later analysis can rebuild it independently
rather than passing a file around.  `make_pair_split.py` writes the arrays out anyway, because
a file that can be diffed is a better check than an argument about determinism.

    import pairsplit
    sp = pairsplit.build([37, 38, 39], fraction=0.2, seed=0)
    pairsplit.describe(sp)
"""
from __future__ import annotations

import numpy as np


def build(moduli, fraction: float = 0.2, seed: int = 0, barred=()) -> dict:
    """Split every modulus's addition table into trainable and withheld pairs.

    Parameters
    ----------
    moduli      the moduli to split; order does not matter, the RNG advances in sorted order
    fraction    the share of the (post-bar) pairs to withhold, in [0, 1)
    seed        seed for the permutation; independent of any training RNG
    barred      tokens that may not appear in either operand slot, removed before the split

    Returns
    -------
    {m: (train, hold)}, each an ascending int64 array of packed pairs a * m + b.
    """
    if not 0.0 <= fraction < 1.0:
        raise ValueError(f"fraction must be in [0, 1), got {fraction}")
    barred = tuple(sorted(int(v) for v in barred))
    g = np.random.default_rng(seed)
    out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for m in sorted(int(v) for v in moduli):
        packed = np.arange(m * m, dtype=np.int64)          # a * m + b, row-major
        if barred:
            a, b = packed // m, packed % m
            keep = np.ones(len(packed), dtype=bool)
            for v in barred:
                keep &= (a != v) & (b != v)
            packed = packed[keep]
        perm = g.permutation(len(packed))
        n_hold = int(round(fraction * len(packed)))
        hold = np.sort(packed[perm[:n_hold]])
        train = np.sort(packed[perm[n_hold:]])
        out[m] = (train, hold)
    return out


def counts(split: dict) -> dict:
    """Totals and per-modulus counts, for printing and for the run's metadata."""
    per = {m: {"n_train": int(len(v[0])), "n_hold": int(len(v[1]))}
           for m, v in split.items()}
    n_tr = sum(v["n_train"] for v in per.values())
    n_ho = sum(v["n_hold"] for v in per.values())
    return {"per_modulus": per, "total_train": n_tr, "total_hold": n_ho,
            "hold_share": n_ho / (n_tr + n_ho) if (n_tr + n_ho) else 0.0}


def verify(split: dict, moduli, fraction: float = 0.2, barred=()) -> list[str]:
    """Check the split.  Returns a list of failure strings; empty means the split is sound."""
    bad: list[str] = []
    barred = tuple(sorted(int(v) for v in barred))
    for m in sorted(int(v) for v in moduli):
        train, hold = split[m]
        if np.intersect1d(train, hold).size:
            bad.append(f"m={m}: train and hold overlap")
        union = np.union1d(train, hold)
        excluded = m * m - union.size
        n_barred = 0
        if barred:
            allp = np.arange(m * m)
            a_all, b_all = allp // m, allp % m
            remove = np.zeros(len(allp), dtype=bool)
            for v in barred:
                remove |= (a_all == v) | (b_all == v)
            n_barred = int(remove.sum())
        if excluded != n_barred:
            bad.append(f"m={m}: {excluded} pairs missing but {n_barred} barred")
        n_avail = m * m - n_barred
        want_hold = int(round(fraction * n_avail))
        if len(hold) != want_hold:
            bad.append(f"m={m}: {len(hold)} withheld, expected {want_hold}")
        if len(train) + len(hold) + n_barred != m * m:
            bad.append(f"m={m}: parts do not tile the {m * m} pairs")
    return bad


def describe(split: dict, moduli=None) -> None:
    """Print the split, so the numbers in a paper can be checked against it."""
    info = counts(split)
    mods = sorted(split) if moduli is None else sorted(int(v) for v in moduli)
    print(f"  {'m':>4}{'pairs':>8}{'trainable':>11}{'withheld':>10}{'share':>8}")
    for m in mods:
        d = info["per_modulus"][m]
        tot = d["n_train"] + d["n_hold"]
        print(f"  {m:>4}{tot:>8}{d['n_train']:>11}{d['n_hold']:>10}"
              f"{100 * d['n_hold'] / tot:>7.1f}%")
    print(f"  {'all':>4}{info['total_train'] + info['total_hold']:>8}"
          f"{info['total_train']:>11}{info['total_hold']:>10}"
          f"{100 * info['hold_share']:>7.1f}%")
