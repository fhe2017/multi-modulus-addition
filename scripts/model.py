"""A minimal, instrumentable decoder-only transformer for modular addition.

Design choices that matter for interpretability, and why:

* **No LayerNorm inside the blocks by default.** LayerNorm rescales the
  residual stream by a per-token scalar, which muddies the linear structure we
  want to read off. The default is ``layernorm="final"``, i.e. a single
  LayerNorm before the unembedding; it is kept as a config flag because it does
  help optimisation and we want to be able to report whether it changes the
  learned algorithm. The runs reported in the draft use ``layernorm="block"``,
  with one LayerNorm before each sublayer and one at the end.

* **The residual stream is exposed at every point.** The logit lens, the
  Fourier analysis and the frequency ablations all need to read the residual
  stream at a specific point. Passing a dictionary as ``keep`` fills it with
  ``resid_embed``, ``resid_blocks`` (the residual after each block),
  ``resid_final``, and the per-block ``attn_pattern``, ``mlp_pre`` and
  ``mlp_post``. When ``keep`` is None nothing is recorded, so the forward pass
  is unaffected.

* **The output head is separate from the token embedding by default.** Tying
  them forces W_U = W_E^T, which is a strong constraint we have no reason to
  impose on a model whose whole point is that we will read W_U.

Sequence layout is  [a, b, m, '=']  with a, b < m: the first two positions hold
the operands, the third the modulus, and the fourth the equals token. The answer
is read from the position of '=', which is last, and attention is causal, so that
position sees all three preceding tokens. The modulus therefore reaches the
read-out as an ordinary token, through the same attention and MLP as the
operands, rather than as a scalar supplied to the model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------


@dataclass
class Config:
    vocab_size: int = 81   # the N answer tokens plus '='; operator tokens are not used
    n_out: int = 0         # rows of the unembedding; 0 means the same as vocab_size
    n_ctx: int = 4
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 1
    d_mlp: int = 1024
    # "none" | "final" | "block"
    layernorm: str = "final"
    act: str = "gelu"
    tie_embeddings: bool = False
    init_scale: float = 1.0

    @property
    def head_dim(self) -> int:
        assert self.d_model % self.n_heads == 0, "d_model must divide by n_heads"
        return self.d_model // self.n_heads

    def to_dict(self) -> dict:
        return asdict(self)


class Identity(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        return x


def _make_ln(cfg: Config, where: str) -> nn.Module:
    if cfg.layernorm == "block":
        return nn.LayerNorm(cfg.d_model)
    if cfg.layernorm == "final" and where == "final":
        return nn.LayerNorm(cfg.d_model)
    return Identity()


# --------------------------------------------------------------------------
# Components
# --------------------------------------------------------------------------


class Attention(nn.Module):
    """Multi-head causal self-attention with no biases.

    Biases are omitted so that every contribution to the residual stream is a
    product of an activation and a weight, which keeps the direct-logit
    attribution decomposition exact.
    """

    def __init__(self, cfg: Config):
        super().__init__()
        d = cfg.d_model
        g = cfg.init_scale / math.sqrt(d)
        self.W_Q = nn.Parameter(torch.randn(d, d) * g)
        self.W_K = nn.Parameter(torch.randn(d, d) * g)
        self.W_V = nn.Parameter(torch.randn(d, d) * g)
        self.W_O = nn.Parameter(torch.randn(d, d) * g)
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim

    def forward(self, x: torch.Tensor):
        """x: [B, T, d] -> ([B, T, d], attention pattern [B, H, T, T])."""
        B, T, _ = x.shape
        H, hd = self.n_heads, self.head_dim

        def split(t: torch.Tensor) -> torch.Tensor:
            return t.view(B, T, H, hd).transpose(1, 2)  # [B, H, T, hd]

        q = split(x @ self.W_Q)
        k = split(x @ self.W_K)
        v = split(x @ self.W_V)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(hd)  # [B, H, T, T]
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
        pattern = scores.softmax(dim=-1)

        out = pattern @ v  # [B, H, T, hd]
        out = out.transpose(1, 2).reshape(B, T, H * hd)
        return out @ self.W_O, pattern


class MLP(nn.Module):
    """Two-layer feed-forward with a nonlinearity in between.

    The nonlinearity is what makes the model able to compute *products* of
    features, which is exactly what the trig identity behind modular addition
    requires. The hidden units are the "neurons" we will try to interpret.
    """

    def __init__(self, cfg: Config):
        super().__init__()
        d, m = cfg.d_model, cfg.d_mlp
        g = cfg.init_scale / math.sqrt(d)
        self.W_in = nn.Parameter(torch.randn(d, m) * g)
        self.b_in = nn.Parameter(torch.zeros(m))
        self.W_out = nn.Parameter(torch.randn(m, d) * g)
        self.b_out = nn.Parameter(torch.zeros(d))
        self.act = F.gelu if cfg.act == "gelu" else F.relu

    def forward(self, x: torch.Tensor):
        pre = x @ self.W_in + self.b_in
        post = self.act(pre)
        return post @ self.W_out + self.b_out, pre, post


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.ln1 = _make_ln(cfg, "block")
        self.attn = Attention(cfg)
        self.ln2 = _make_ln(cfg, "block")
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor, keep: dict | None = None):
        a, pattern = self.attn(self.ln1(x))
        x = x + a
        m, pre, post = self.mlp(self.ln2(x))
        x = x + m
        if keep is not None:
            keep["attn_pattern"] = pattern
            keep["mlp_pre"] = pre
            keep["mlp_post"] = post
        return x


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------


class Transformer(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        g = cfg.init_scale
        self.tok_emb = nn.Parameter(torch.randn(cfg.vocab_size, cfg.d_model) * g)
        self.pos_emb = nn.Parameter(torch.randn(cfg.n_ctx, cfg.d_model) * g)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.ln_final = _make_ln(cfg, "final")
        self.unembed = nn.Parameter(
            torch.randn(cfg.n_out or cfg.vocab_size, cfg.d_model) / math.sqrt(cfg.d_model)
        )

    def forward(self, tokens: torch.Tensor, keep: dict | None = None):
        """tokens: [B, T] long -> logits [B, T, vocab].

        If `keep` is a dict it is populated with the residual stream at every
        stage, plus per-layer MLP activations and attention patterns.
        """
        B, T = tokens.shape
        assert T <= self.cfg.n_ctx, f"sequence of {T} exceeds n_ctx={self.cfg.n_ctx}"

        x = self.tok_emb[tokens] + self.pos_emb[:T]
        if keep is not None:
            keep["resid_embed"] = x
            keep["resid_blocks"] = []

        for block in self.blocks:
            x = block(x, keep)
            if keep is not None:
                keep["resid_blocks"].append(x)

        resid_final = self.ln_final(x)
        if keep is not None:
            keep["resid_final"] = resid_final

        return resid_final @ self.unembed.T

    # -- convenience accessors for interpretability ------------------------

    @torch.no_grad()
    def value_embedding(self, n_values: int) -> torch.Tensor:
        """W_E restricted to the integer tokens: [N, d_model]."""
        return self.tok_emb[:n_values].detach()

    @torch.no_grad()
    def value_unembedding(self, n_values: int) -> torch.Tensor:
        """W_U restricted to the integer tokens: [N, d_model]."""
        return self.unembed[:n_values].detach()

    @torch.no_grad()
    def logits_only(self, tokens: torch.Tensor, n_values: int) -> torch.Tensor:
        """Logits restricted to the integer tokens: [B, T, n_values].

        The vocabulary also contains the EQ token at index 80; dropping it makes
        accuracy and the logit lens comparable. `n_values` is the modulus N and
        must be passed explicitly.
        """
        return self.forward(tokens)[..., :n_values]


def parameter_groups(model: Transformer, weight_decay: float, no_decay_on: tuple[str, ...] = ()):
    """Split parameters into decay / no-decay groups.

    Weight decay is not a detail here: it is the main force that pushes the
    model off a memorising solution and onto a structured one, so we want to be
    able to control exactly which tensors it applies to.
    """
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(key in name for key in no_decay_on) or p.ndim == 1:
            no_decay.append(p)
        else:
            decay.append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


if __name__ == "__main__":
    cfg = Config()
    model = Transformer(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    toks = torch.randint(0, cfg.vocab_size, (8, 4))
    keep: dict = {}
    logits = model(toks, keep=keep)
    print(f"params            {n_params:,}")
    print(f"logits            {tuple(logits.shape)}")
    print(f"keep keys         {sorted(keep)}")
    print(f"mlp_post          {tuple(keep['mlp_post'].shape)}")
    print(f"attn pattern      {tuple(keep['attn_pattern'].shape)}")
    # Causal mask check: position 0 must attend only to itself.
    pat = keep["attn_pattern"][0]  # [H, T, T]
    assert torch.allclose(pat[:, 0, 1:], torch.zeros_like(pat[:, 0, 1:])), "causality broken"
    print("causality OK")
