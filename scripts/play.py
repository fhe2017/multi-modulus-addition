r"""Interactive single-pair readout for a trained checkpoint.

Examples:
    python scripts/play.py
    python scripts/play.py --run Cfg2_s1
    python scripts/play.py --run Cfg3_s0 "4+5 mod 67"
    python scripts/play.py --run CfgM_s0 "4 5 67"

At the prompt, type an expression such as `4+5 mod 67`; the script returns the
model's answer and its top answer probabilities.  The predicted answer is the
argmax over the 80 answer logits (the EQ token is excluded), matching the
analysis scripts.  The query also reports whether the modulus or pair was
withheld from training when pairs.npz is present.

Interactive commands:
    :r RUN     switch to another run
    :ls        list available runs
    :i         show current run metadata
    :h         show this help
    :q         quit

This script only performs inference; it never trains or writes a checkpoint.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
DRAFT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import model as model_mod  # noqa: E402

NUM, EQ, POS = 80, 80, 3
LO, HI = 37, 79
_MOD_EXPR = re.compile(r"^\s*(\d+)\s*\+\s*(\d+)\s*(?:mod|%)\s*(\d+)\s*$", re.I)


def available_runs() -> list[str]:
    names = set()
    for base in (DRAFT / "runs", DRAFT / "runs_archive"):
        if not base.is_dir():
            continue
        for d in base.iterdir():
            if (d / "ckpt.pt").is_file():
                names.add(d.name)
    return sorted(names)


def find_run(name: str) -> Path:
    for base in (DRAFT / "runs", DRAFT / "runs_archive"):
        d = base / name
        if (d / "ckpt.pt").is_file():
            return d
    raise FileNotFoundError(
        f"no run named {name!r}; available: {', '.join(available_runs()) or '(none)'}")


def parse_query(text: str) -> tuple[int, int, int]:
    """Parse '4+5 mod 67', '4+5 % 67', or '4 5 67'."""
    s = text.strip()
    m = _MOD_EXPR.fullmatch(s)
    if m:
        return tuple(int(x) for x in m.groups())
    parts = [p for p in re.split(r"[\s,]+", s) if p]
    if len(parts) == 3 and all(p.isdigit() for p in parts):
        return tuple(int(p) for p in parts)
    raise ValueError("enter a query like `4+5 mod 67` or `4 5 67`")


def choose_device(pref: str) -> torch.device:
    if pref == "cpu":
        return torch.device("cpu")
    if pref == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("cuda requested, but CUDA is not available")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class RunState:
    def __init__(self, name: str, device: torch.device):
        self.name = name
        self.device = device
        self.path = find_run(name)
        blob = torch.load(self.path / "ckpt.pt", map_location="cpu", weights_only=False)
        self.meta = blob.get("meta", {})
        self.cfg = blob["cfg"]
        self.net = model_mod.Transformer(model_mod.Config(**self.cfg)).to(device)
        self.net.load_state_dict(blob["sd"])
        self.net.eval()
        self.step = blob.get("step", self.meta.get("steps"))
        self.separate = bool(self.meta.get("separate_modulus", False))
        mod0 = self.meta.get("MOD0")
        self.mod0 = int(mod0) if mod0 is not None else 81
        self.trained = {int(m) for m in self.meta.get("trained", [])}
        self.held = {int(m) for m in self.meta.get("held_out", [])}
        self.barred = {int(m) for m in self.meta.get("barred", [])}
        self.split = None
        pairs = self.path / "pairs.npz"
        if pairs.exists():
            self.split = np.load(pairs, allow_pickle=False)

    def modulus_token(self, m: int) -> int:
        return self.mod0 + (m - LO) if self.separate else m

    def split_status(self, a: int, b: int, m: int) -> str:
        if not (LO <= m <= HI):
            return "modulus outside the training range"
        if m not in self.trained:
            return "modulus held out in this run"
        if a in self.barred or b in self.barred:
            return "operand barred from training in this run"
        if self.split is None:
            return ""
        key = f"hold_{m}"
        if key in self.split.files and np.any(self.split[key] == a * m + b):
            return "pair withheld from training"
        return "pair in the training split"

    def info(self) -> None:
        held = ", ".join(str(m) for m in sorted(self.held)) or "none"
        barred = ", ".join(str(t) for t in sorted(self.barred)) or "none"
        modtok = "dedicated (MOD0 + m - 37)" if self.separate else "token m"
        print(f"  run:            {self.name}")
        print(f"  checkpoint:     {self.path / 'ckpt.pt'}")
        print(f"  device:         {self.device}")
        print(f"  step:           {self.step}")
        print(f"  trained moduli: {len(self.trained)} ({min(self.trained)}..{max(self.trained)})"
              if self.trained else "  trained moduli: none")
        print(f"  held out:       {held}")
        print(f"  barred operands: {barred}")
        print(f"  modulus token:  {modtok}")

    @torch.no_grad()
    def answer(self, a: int, b: int, m: int, topk: int):
        mt = self.modulus_token(m)
        seq = torch.tensor([[a, b, mt, EQ]], dtype=torch.long, device=self.device)
        logits = self.net(seq)[0, POS, :NUM].double()
        probs = torch.softmax(logits, dim=0).cpu().numpy()
        order = np.argsort(-probs)[:topk]
        return int(order[0]), probs, order


def validate_query(state: RunState, a: int, b: int, m: int) -> None:
    if m < 1 or m > HI:
        raise ValueError(f"modulus must be between 1 and {HI}")
    if state.separate and not (LO <= m <= HI):
        raise ValueError(f"this run uses dedicated modulus tokens only for m in {LO}..{HI}")
    if not (0 <= a < m) or not (0 <= b < m):
        raise ValueError(f"operands must satisfy 0 <= a,b < {m}")


def show_answer(state: RunState, a: int, b: int, m: int, topk: int) -> None:
    validate_query(state, a, b, m)
    expected = (a + b) % m
    pred, probs, order = state.answer(a, b, m, topk)
    verdict = "correct" if pred == expected else "not the expected answer"
    print(f"\n  {a} + {b} mod {m} = {expected}")
    print(f"  model answer: {pred}   p={probs[pred]:.4f}   ({verdict})")
    print("  top answers:  "
          + ", ".join(f"{int(q)}:{probs[q]:.4f}" for q in order))
    if pred != expected:
        print(f"  P(expected) = {probs[expected]:.4f}")
    status = state.split_status(a, b, m)
    if status:
        print(f"  split: {status}")
    if not (LO <= m <= HI):
        print(f"  warning: modulus {m} is outside the training range {LO}..{HI}; "
              "this is an extrapolation.")


def print_help() -> None:
    print("""
  Enter a query like `4+5 mod 67` or `4 5 67`.
  The model answer is argmax over the 80 answer tokens; probabilities are
  softmax over those 80 tokens.  Commands:
    :r RUN     switch to another run
    :ls        list available runs
    :i         show current run metadata
    :h         show this help
    :q         quit
""".rstrip())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", default="Cfg3_s0", help="checkpoint/run name (default: Cfg3_s0)")
    ap.add_argument("--topk", type=int, default=5, help="number of answers to display")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("queries", nargs="*", help="one or more queries; omit for interactive mode")
    args = ap.parse_args()
    topk = max(1, min(10, args.topk))
    state = RunState(args.run, choose_device(args.device))

    if args.queries:
        ok = True
        for q in args.queries:
            try:
                a, b, m = parse_query(q)
                show_answer(state, a, b, m, topk)
            except ValueError as exc:
                print(f"  {exc}")
                ok = False
        return 0 if ok else 1

    print(f"Loaded {state.name} on {state.device}.")
    if state.held:
        print(f"  held-out moduli: {', '.join(str(m) for m in sorted(state.held))}")
    print("  Type `4+5 mod 67`; :help for commands, :q to quit.")
    while True:
        try:
            line = input("\nplay> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not line:
            continue
        low = line.lower()
        if low in (":q", ":quit", "quit", "exit"):
            return 0
        if low in (":h", ":help", "help", ":?"):
            print_help()
            continue
        if low in (":ls", ":list"):
            print("  " + ", ".join(available_runs()))
            continue
        if low in (":i", ":info"):
            state.info()
            continue
        parts = line.split(maxsplit=1)
        if parts[0].lower() in (":r", ":run", ":load"):
            if len(parts) < 2:
                print("  usage: :r RUN")
                continue
            try:
                state = RunState(parts[1].strip(), choose_device(args.device))
                print(f"Loaded {state.name}.")
                if state.held:
                    print(f"  held-out moduli: "
                          f"{', '.join(str(m) for m in sorted(state.held))}")
            except Exception as exc:  # keep the current run on a failed switch
                print(f"  could not load run: {exc}")
            continue
        if line.startswith(":"):
            print("  unknown command; :help for commands")
            continue
        try:
            a, b, m = parse_query(line)
            show_answer(state, a, b, m, topk)
        except ValueError as exc:
            print(f"  {exc}")


if __name__ == "__main__":
    raise SystemExit(main())
