r"""Top unembedding frequency (the "shared" frequency) across all runs."""

import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import model as model_mod  # noqa: E402

N = 80
RUNS = ["Cfg1_s0", "Cfg1_s1", "Cfg1_s2", "Cfg2_s0", "Cfg2_s1", "Cfg2_s2",
        "Cfg3_s0", "Cfg3_s1", "Cfg3_s2", "Cfg4_s0", "Cfg4_s1", "Cfg4_s2",
        "Cfg5_s0", "Cfg5_s1", "Cfg5_s2", "CfgM_s0", "CfgM_s1", "CfgM_s2"]


def main():
    print("\n  top unembedding frequency (shared freq) per run")
    print("     run        top q   q/N     share     DC share")
    for tag in RUNS:
        blob = torch.load(HERE.parent / "runs" / tag / "ckpt.pt", map_location="cpu", weights_only=False)
        net = model_mod.Transformer(model_mod.Config(**blob["cfg"])).cpu()
        net.load_state_dict(blob["sd"])
        net.eval()
        U = net.value_unembedding(N).double().numpy()           # [80, d]
        A = np.fft.rfft(U - U.mean(0), axis=0)                  # [41, d]
        e = (np.abs(A) ** 2).sum(1)
        e[1:-1] *= 2.0                                          # fold the two-sided energy
        ac = e[1:]
        q = int(np.argmax(ac)) + 1
        share = float(ac[q - 1] / ac.sum())
        dc = float(e[0] / e.sum())
        print("    %-9s     %2d    %.4f    %.3f      %.3f" % (tag, q, q / N, share, dc))


if __name__ == "__main__":
    main()
