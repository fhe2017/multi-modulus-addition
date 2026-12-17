r"""All readout ablations in one place (tab:ablation in app:leakage).

Reports, for Cfg3_s0 (mean over the 43 moduli):
  - full accuracy,
  - deleting unembedding modes q=12, q=1,2, q=11,
  - ablating the DC x_0(m).
It also prints diagnostic coefficient-split ablations (drift / AC / constants only) of
the fixed-grid coefficients C_q(m) = c_q(m) - i s_q(m) for the four top-energy hands of
Cfg3_s0, Q={12,1,11,6}; these coefficient-split rows are not in the paper's tab:ablation.
Merges the former tab_readout_buildup.py (removal part), tab_ablate_x0.py, tab_ablate_coeff.py.
"""
import argparse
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
MODULI = list(range(37, 80))
N = 80
Q = [12, 1, 11, 6]
M = np.array(MODULI, dtype=float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="Cfg3_s0")
    a = ap.parse_args()
    blob = torch.load(HERE.parent / "runs" / a.run / "ckpt.pt", map_location="cpu", weights_only=False)
    net = model_mod.Transformer(model_mod.Config(**blob["cfg"])).to(DEV)
    net.load_state_dict(blob["sd"]); net.eval()
    U = net.value_unembedding(N).double().cpu().numpy()          # [80, d]
    Uhat = np.fft.fft(U, axis=0)                                # [80, d]
    E = np.exp(2j * np.pi * np.outer(np.arange(N), np.arange(N)) / N)  # [80, 80] E[s, q]

    # ---- pass 1: fixed-grid coefficient curves C_q(m) and their const/drift/AC split
    Ccur = {q: [] for q in Q}
    for m in MODULI:
        aa, bb = np.meshgrid(np.arange(m), np.arange(m), indexing="ij")
        A, B = aa.ravel().astype(np.int64), bb.ravel().astype(np.int64)
        seq_tok = torch.stack([torch.tensor(A, device=DEV), torch.tensor(B, device=DEV),
                               torch.full((len(A),), m, device=DEV),
                               torch.full((len(A),), EQU, device=DEV)], 1)
        keep = {}
        with torch.no_grad():
            net(seq_tok, keep)
        X = keep["resid_final"][:, POS, :].double().cpu().numpy().reshape(m, m, -1)
        sgrid = (aa + bb) % m
        means = np.zeros((m, X.shape[-1]), dtype=X.dtype)
        for s in range(m):
            means[s] = X[sgrid == s].mean(0)
        s_arr = np.arange(m)
        for q in Q:
            Ccur[q].append((2.0 / m) * (means * np.exp(-2j * np.pi * q * s_arr / N)[:, None]).sum(0))
    Ccur = {q: np.array(v) for q, v in Ccur.items()}             # [43, d] complex

    mc = M - M.mean()
    const, b, ac = {}, {}, {}
    for q in Q:
        c = Ccur[q]
        const[q] = c.mean(0)
        b[q] = (mc[:, None] * c).sum(0) / (mc ** 2).sum()        # [d] complex slope
        ac[q] = c - const[q] - b[q][None, :] * mc[:, None]
    removed = {
        "drift":    {q: b[q][None, :] * mc[:, None] for q in Q},
        "AC":       {q: ac[q] for q in Q},
        "drift+AC": {q: Ccur[q] - const[q] for q in Q},
    }

    # ---- pass 2: ablations
    acc = {"full": [], "del_low": [], "del_shared": [], "del11": [],
           "DC": [], "drift": [], "AC": [], "drift+AC": [], "del_vr": []}
    for m_idx, m in enumerate(MODULI):
        aa, bb = np.meshgrid(np.arange(m), np.arange(m), indexing="ij")
        A, B = aa.ravel().astype(np.int64), bb.ravel().astype(np.int64)
        s0 = (A + B) % m
        seq_tok = torch.stack([torch.tensor(A, device=DEV), torch.tensor(B, device=DEV),
                               torch.full((len(A),), m, device=DEV),
                               torch.full((len(A),), EQU, device=DEV)], 1)
        keep = {}
        with torch.no_grad():
            logits = net(seq_tok, keep)
        z = logits[:, POS, :N].double().cpu().numpy()            # [m^2, 80]
        x = keep["resid_final"][:, POS, :].double().cpu().numpy()  # [m^2, d]

        acc["full"].append(float((z.argmax(1) == s0).mean()))

        # delete unembedding modes (q and its Hermitian partner N-q)
        zhat = {q: x @ Uhat[q] for q in [12, 68, 1, 79, 2, 78, 11, 69]}
        def contrib(qs):
            zc = np.zeros((len(A), N), dtype=complex)
            for q in qs:
                zc += np.outer(zhat[q], E[:, q])
            return np.real(zc) / N
        acc["del_shared"].append(float(((z - contrib([12, 68])).argmax(1) == s0).mean()))
        acc["del_low"].append(float(((z - contrib([1, 79, 2, 78])).argmax(1) == s0).mean()))
        acc["del11"].append(float(((z - contrib([11, 69])).argmax(1) == s0).mean()))

        # ablate DC x_0(m)
        acc["DC"].append(float(((z - U @ x.mean(0)).argmax(1) == s0).mean()))

        # delete off-diagonal residue vr: project onto the circle (class mean over s)
        means = np.zeros((m, x.shape[-1]), dtype=x.dtype)
        for s in range(m):
            means[s] = x[s0 == s].mean(0)
        acc["del_vr"].append(float(((means[s0] @ U.T).argmax(1) == s0).mean()))

        # ablate coefficient drift / AC / both
        for key in ("drift", "AC", "drift+AC"):
            d = np.zeros((len(A), x.shape[-1]), dtype=np.float64)
            for q in Q:
                r = removed[key][q][m_idx]                       # [d] complex (removed coeff part)
                ph = np.exp(2j * np.pi * q * s0 / N)             # [m^2]
                d += (np.real(r)[None, :] * np.real(ph)[:, None]
                      - np.imag(r)[None, :] * np.imag(ph)[:, None])
            acc[key].append(float((((x - d) @ U.T).argmax(1) == s0).mean()))

    f = float(np.mean(acc["full"]))
    print("\n  tab:ablation  (%s, mean over 43 moduli)" % a.run)
    print("    %-26s  accuracy   drop" % "ablation")
    print("    %-26s  %.4f     ---" % ("none", f))
    for label, key in [("delete q=1,2 (slow hands)", "del_low"),
                       ("delete q=12 (shared hand)", "del_shared"),
                       ("delete q=11", "del11"),
                       ("keep constants only", "drift+AC"),
                       ("ablate coefficient drift", "drift"),
                       ("ablate x_0(m) (DC)", "DC"),
                       ("ablate coefficient AC", "AC"),
                       ("delete vr (circle only)", "del_vr")]:
        v = float(np.mean(acc[key]))
        print("    %-26s  %.4f     %.1f" % (label, v, 100 * (f - v)))
    net.cpu()


if __name__ == "__main__":
    main()
