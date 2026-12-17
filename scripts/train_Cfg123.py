r"""Launch the runs of Cfg1, Cfg2 and Cfg3, three seeds each, concurrently, then summarise.

Why a launcher rather than nine commands.  Each run is a 350k-parameter model on a 512x4 batch,
which leaves the GPU idle between kernel launches: one run alone holds it near 50%, three hold
it near 90%, so the wall clock is set by launch latency and the machine is underused by
running one thing at a time.  Nine concurrent runs fit in about 6 GB of the 12 GB available.

Each run writes its own log under logs/ and its own checkpoint, history and
metrics under runs/<Cfg>_s<seed>/.  Nothing is captured through a pipe.

    python scripts/train_Cfg123.py
    python scripts/train_Cfg123.py --lanes 3 --steps 20000     # a short rehearsal
"""
from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent      # scripts
REPO = HERE.parent                          # repository root
# The three configurations this launcher trains.  Cfg4, Cfg5 and CfgM have their own scripts beside this
# one; each is the same launcher with the configuration fixed.
CFGS = ["Cfg1", "Cfg2", "Cfg3"]
SEEDS = [0, 1, 2]


class _MEMSTATUS(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def memory() -> tuple[float, float]:
    """(available physical GB, available commit GB).

    Commit, not physical memory, is what ran out on the first attempt: nine CUDA processes each
    reserve a large virtual address range, and Windows logged Resource-Exhaustion-Detector
    event 2004 three times before the display driver failed.  Physical memory alone would have
    looked healthy -- it did, at 24 GB free.
    """
    m = _MEMSTATUS()
    m.dwLength = ctypes.sizeof(_MEMSTATUS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPhys / 2**30, m.ullAvailPageFile / 2**30


def summarise(outdir: Path, cfgs=CFGS) -> None:
    print()
    print("=" * 118)
    print("  final numbers, per run")
    print("=" * 118)
    hdr = (f"  {'run':<9}{'trained med':>12}{'trained min':>12}{'pairs seen':>12}"
           f"{'pairs held':>12}{'held-out moduli':>18}{'seconds':>9}")
    print(hdr)
    print("  " + "-" * 114)
    rows = []
    for cfg in cfgs:
        for s in SEEDS:
            d = outdir / f"{cfg}_s{s}"
            f = d / "metrics.json"
            if not f.exists():
                print(f"  {cfg}_s{s:<7}{'MISSING':>12}")
                continue
            m = json.loads(f.read_text(encoding="utf-8"))
            tr = [v for v in m["trained"].values()]
            ho = [v for v in m["held_out"].values()]
            row = dict(run=f"{cfg}_s{s}", med=float(sorted(tr)[len(tr) // 2]),
                       mn=min(tr), seen=sum(m["pairs_seen"].values()) / len(m["pairs_seen"]),
                       held=sum(m["pairs_hold"].values()) / len(m["pairs_hold"]),
                       ho=(sum(ho) / len(ho)) if ho else None,
                       secs=m.get("elapsed", float("nan")))
            rows.append(row)
            ho_s = f"{100 * row['ho']:.2f}%" if row["ho"] is not None else "---"
            print(f"  {row['run']:<9}{100 * row['med']:>11.2f}%{100 * row['mn']:>11.2f}%"
                  f"{100 * row['seen']:>11.2f}%{100 * row['held']:>11.2f}%{ho_s:>18}"
                  f"{row['secs']:>9.0f}")
    print()
    for cfg in cfgs:
        sub = [r for r in rows if r["run"].startswith(cfg)]
        if not sub:
            continue
        ho = [r["ho"] for r in sub if r["ho"] is not None]
        print(f"  {cfg}: trained median {100 * sum(r['med'] for r in sub) / len(sub):.2f}%, "
              f"pairs withheld {100 * sum(r['held'] for r in sub) / len(sub):.2f}%"
              + (f", held-out moduli {100 * sum(ho) / len(ho):.2f}%" if ho else ""))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--moment-every", type=int, default=0)
    ap.add_argument("--ckpt-every", type=int, default=0,
                    help="passed to train_pairs.py: snapshot the weights every N steps")
    ap.add_argument("--cfgs", nargs="*", default=CFGS,
                    help="which configurations to run")
    ap.add_argument("--lanes", type=int, default=3, help="how many runs at once")
    ap.add_argument("--steps", type=int, default=300_000)
    ap.add_argument("--min-commit", type=float, default=12.0,
                    help="do not start another run while less than this much commit space "
                         "is available, in GB")
    ap.add_argument("--resume", action="store_true", help="continue each run from its checkpoint")
    ap.add_argument("--force", action="store_true",
                    help="train a run even if its checkpoint already exists, overwriting it")
    ap.add_argument("--outdir", default=str(REPO / "runs"))
    ap.add_argument("--logdir", default=str(REPO / "logs"))
    args = ap.parse_args()

    logdir = Path(args.logdir)
    logdir.mkdir(parents=True, exist_ok=True)
    outdir = Path(args.outdir)
    # A run whose checkpoint is already on disk is skipped, so that launching this does not silently
    # overwrite the runs the paper is computed from.  Pass --resume to continue such a run instead, or
    # --force to start it again from step 0.
    jobs, existing = [], []
    for c in args.cfgs:
        for sd in SEEDS:
            if (outdir / f"{c}_s{sd}" / "ckpt.pt").exists() and not args.force:
                if args.resume:
                    jobs.append((c, sd))
                else:
                    existing.append(f"{c}_s{sd}")
            else:
                jobs.append((c, sd))
    if existing:
        print(f"  skipping {len(existing)} run(s) already in {outdir}: {', '.join(existing)}",
              flush=True)
        print("  pass --resume to continue them, or --force to train them again", flush=True)
    running: dict = {}
    t0 = time.time()
    low_phys, low_commit = 1e9, 1e9
    print(f"  {len(jobs)} runs, {args.lanes} at a time, {args.steps} steps each", flush=True)
    while jobs or running:
        while jobs:
            phys, commit = memory()
            low_phys, low_commit = min(low_phys, phys), min(low_commit, commit)
            if len(running) >= args.lanes:
                break
            if commit < args.min_commit:
                print(f"[{time.time() - t0:6.0f}s] holding: only {commit:.1f} GB of commit "
                      f"space left (floor {args.min_commit:.0f} GB)", flush=True)
                break
            cfg, seed = jobs.pop(0)
            tag = f"{cfg}_s{seed}"
            handle = open(logdir / f"{tag}.log", "w", encoding="utf-8")
            cmd = [sys.executable, str(HERE / "train_pairs.py"), "--cfg", cfg,
                   "--seed", str(seed), "--steps", str(args.steps), "--outdir", str(outdir)]
            if args.ckpt_every:
                cmd += ["--ckpt-every", str(args.ckpt_every)]
            if args.moment_every:
                cmd += ["--moment-every", str(args.moment_every)]
            if args.resume:
                cmd.append("--resume")
            p = subprocess.Popen(cmd, stdout=handle, stderr=subprocess.STDOUT, cwd=str(REPO))
            running[p] = (tag, handle, time.time())
            print(f"[{time.time() - t0:6.0f}s] start {tag}   RAM {phys:.1f} GB free, "
                  f"commit {commit:.1f} GB free", flush=True)
        for p in list(running):
            if p.poll() is not None:
                tag, handle, t = running.pop(p)
                handle.close()
                print(f"[{time.time() - t0:6.0f}s] done  {tag}  rc={p.returncode}  "
                      f"{time.time() - t:.0f}s", flush=True)
        if running:
            phys, commit = memory()
            low_phys, low_commit = min(low_phys, phys), min(low_commit, commit)
        time.sleep(3)
    print(f"\n  all done in {time.time() - t0:.0f}s")
    print(f"  lowest free memory seen: {low_phys:.1f} GB physical, {low_commit:.1f} GB commit")
    summarise(outdir, args.cfgs)


if __name__ == "__main__":
    main()



