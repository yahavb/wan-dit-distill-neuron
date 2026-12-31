# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Wan2.1 text-to-video DiT layers, equal to diffusers 0.40 ``WanTransformer3DModel``.

Shape suffixes: B = batch, L = video tokens, S = text tokens, D = model dim,
H = heads, K = head dim, C = latent channels.

Module and parameter names follow diffusers (``attn1.to_q``, ``ffn.net.0.proj``,
``scale_shift_table``, ...), so a diffusers state dict loads without renaming.
Dtypes follow a diffusers bf16 pipeline: the layer norms, the time embedder, the
modulation tables and the RoPE tables compute in float32; everything else in the
parameter dtype.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn, Tensor

from torchtitan.models.base.module import Module, ModuleList
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.nn_modules import Identity, RMSNorm

__all__ = [
    "WanAttention",
    "WanFeedForward",
    "WanFP32LayerNorm",
    "WanPatchEmbedding",
    "WanRotaryPosEmbed",
    "WanTimeTextEmbedding",
    "WanTransformerBlock",
    "chunked_sdpa",
    "timestep_embedding",
]


def _linear(in_features: int, out_features: int, *, keep_fp32: bool = False) -> Linear:
    return Linear.Config(
        in_features=in_features,
        out_features=out_features,
        bias=True,
        preserve_dtype_params=("weight", "bias") if keep_fp32 else (),
    ).build()


# ---------------------------------------------------------------------------
# Attention kernel
# ---------------------------------------------------------------------------


class _ChunkedSDPA(torch.autograd.Function):
    """Non-causal attention over query chunks, written as matmul + float32 softmax + matmul.

    ``F.scaled_dot_product_attention`` on Neuron is exact for some shapes and not for others: with 512 or 1024
    queries its gradients are off by up to 9% once attention is sharp (logit std 30), which compounds over 30
    blocks (wan/op_check.py). Plain matmuls and a float32 softmax are exact, so both passes use them.

    Forward keeps only ``q``, ``k``, ``v``. Backward recomputes one chunk's probabilities at a time and applies
    the closed-form gradient, so at most one ``[B, H, chunk, Lk]`` score tensor exists at once. The key and value
    gradients are accumulated in float32 over the chunks.
    """

    @staticmethod
    def _probs(q_c: Tensor, k: Tensor) -> Tensor:
        scale = q_c.shape[-1] ** -0.5
        return torch.softmax(torch.matmul(q_c, k.transpose(-1, -2)).float() * scale, dim=-1)

    @staticmethod
    def forward(
        ctx, q: Tensor, k: Tensor, v: Tensor, chunk: int
    ) -> Tensor:  # pyrefly: ignore[bad-override]
        num_queries = q.shape[2]
        outs = [
            torch.matmul(_ChunkedSDPA._probs(q[:, :, s : s + chunk], k).to(v.dtype), v)
            for s in range(0, num_queries, chunk)
        ]
        ctx.save_for_backward(q, k, v)
        ctx.chunk = chunk
        return torch.cat(outs, dim=2)

    @staticmethod
    def backward(ctx, grad_out: Tensor):  # pyrefly: ignore[bad-override]
        q, k, v = ctx.saved_tensors
        chunk = ctx.chunk
        scale = q.shape[-1] ** -0.5
        num_queries = q.shape[2]
        dk = torch.zeros(k.shape, dtype=torch.float32, device=k.device)
        dv = torch.zeros(v.shape, dtype=torch.float32, device=v.device)
        dqs = []
        for s in range(0, num_queries, chunk):
            q_c = q[:, :, s : s + chunk]
            g_c = grad_out[:, :, s : s + chunk]
            p = _ChunkedSDPA._probs(q_c, k)
            dv.add_(torch.matmul(p.to(v.dtype).transpose(-1, -2), g_c).float())
            dp = torch.matmul(g_c, v.transpose(-1, -2)).float()
            ds = (p * (dp - (dp * p).sum(-1, keepdim=True)) * scale).to(q.dtype)
            dqs.append(torch.matmul(ds, k))
            dk.add_(torch.matmul(ds.transpose(-1, -2), q_c).float())
        return torch.cat(dqs, dim=2), dk.to(k.dtype), dv.to(v.dtype), None


def chunked_sdpa(
    q_BLHK: Tensor, k_BSHK: Tensor, v_BSHK: Tensor, *, q_chunk: int
) -> Tensor:
    """Non-causal attention on ``[B, L, H, K]`` inputs, as diffusers' native backend.

    Always ``_ChunkedSDPA``; ``q_chunk <= 0`` or ``>= L`` means one chunk of all queries.
    """
    q, k, v = (t.transpose(1, 2) for t in (q_BLHK, k_BSHK, v_BSHK))
    chunk = q_chunk if 0 < q_chunk < q.shape[2] else q.shape[2]
    return _ChunkedSDPA.apply(q, k, v, chunk).transpose(1, 2)


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------


def timestep_embedding(timesteps: Tensor, dim: int, max_period: int = 10000) -> Tensor:
    """diffusers ``Timesteps(dim, flip_sin_to_cos=True, downscale_freq_shift=0)``."""
    half_dim = dim // 2
    exponent = -math.log(max_period) * torch.arange(
        0, half_dim, dtype=torch.float32, device=timesteps.device
    )
    exponent = exponent / half_dim
    emb = timesteps[:, None].float() * torch.exp(exponent)[None, :]
    return torch.cat([torch.cos(emb), torch.sin(emb)], dim=-1)


class WanRotaryPosEmbed(Module):
    """3D RoPE tables (frame, height, width), diffusers ``WanRotaryPosEmbed``.

    The tables are built on the host in float64, as diffusers does, and kept as
    float32 buffers ``[max_seq_len, K / 2]`` holding one cos/sin per frequency
    (diffusers repeats each one twice and reads every other entry).
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        head_dim: int
        patch_size: tuple[int, int, int] = (1, 2, 2)
        max_seq_len: int = 1024
        theta: float = 10000.0

    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        k = config.head_dim
        self.h_dim = self.w_dim = 2 * (k // 6)
        self.t_dim = k - self.h_dim - self.w_dim
        cos, sin = self._tables()
        self.register_buffer("freqs_cos", cos, persistent=False)
        self.register_buffer("freqs_sin", sin, persistent=False)

    def _tables(self) -> tuple[Tensor, Tensor]:
        cfg = self.config
        pos = torch.arange(cfg.max_seq_len)
        cos, sin = [], []
        for dim in (self.t_dim, self.h_dim, self.w_dim):
            freqs = 1.0 / (
                cfg.theta ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim)
            )
            angles = torch.outer(pos, freqs)
            cos.append(angles.cos().float())
            sin.append(angles.sin().float())
        return torch.cat(cos, dim=1), torch.cat(sin, dim=1)

    def _init_self_buffers(self, *, buffer_device: torch.device | None = None) -> None:
        device = buffer_device or self.freqs_cos.device
        cos, sin = self._tables()
        self.freqs_cos = cos.to(device)
        self.freqs_sin = sin.to(device)

    def forward(self, grid: tuple[int, int, int]) -> tuple[Tensor, Tensor]:
        """Return cos and sin ``[1, L, 1, K / 2]`` for a ``(F, H, W)`` token grid."""
        f, h, w = grid
        splits = [self.t_dim // 2, self.h_dim // 2, self.w_dim // 2]
        out = []
        for table in (self.freqs_cos, self.freqs_sin):
            t_tab, h_tab, w_tab = table.split(splits, dim=1)
            full = torch.cat(
                [
                    t_tab[:f].view(f, 1, 1, -1).expand(f, h, w, -1),
                    h_tab[:h].view(1, h, 1, -1).expand(f, h, w, -1),
                    w_tab[:w].view(1, 1, w, -1).expand(f, h, w, -1),
                ],
                dim=-1,
            )
            out.append(full.reshape(1, f * h * w, 1, -1))
        return out[0], out[1]


def apply_rotary_emb(x_BLHK: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate interleaved pairs ``(x[2i], x[2i+1])``, in float32 as diffusers."""
    x1, x2 = x_BLHK.unflatten(-1, (-1, 2)).unbind(-1)
    out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.flatten(-2).type_as(x_BLHK)


class WanPatchEmbedding(Module):
    """diffusers' ``Conv3d(kernel=stride=patch_size)`` as patchify + matmul.

    The weight keeps the Conv3d layout ``[D, C, pt, ph, pw]``.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        in_channels: int
        dim: int
        patch_size: tuple[int, int, int] = (1, 2, 2)

    def __init__(self, config: Config):
        super().__init__()
        self.patch_size = config.patch_size
        self.weight = nn.Parameter(
            torch.empty(config.dim, config.in_channels, *config.patch_size)
        )
        self.bias = nn.Parameter(torch.empty(config.dim))

    def reset_parameters(self) -> None:
        fan_in = self.weight[0].numel()
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        nn.init.uniform_(self.bias, -1 / math.sqrt(fan_in), 1 / math.sqrt(fan_in))

    def forward(self, x_BCFHW: Tensor) -> Tensor:
        b, c, f, h, w = x_BCFHW.shape
        pt, ph, pw = self.patch_size
        x = x_BCFHW.reshape(b, c, f // pt, pt, h // ph, ph, w // pw, pw)
        # [B, F', H', W', C, pt, ph, pw]: tokens in Conv3d output order.
        x = x.permute(0, 2, 4, 6, 1, 3, 5, 7).flatten(4).flatten(1, 3)
        weight = self.weight
        return F.linear(x.to(weight.dtype), weight.flatten(1), self.bias)


class WanFP32LayerNorm(Module):
    """diffusers ``FP32LayerNorm``: layer norm in float32."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        eps: float = 1e-6
        elementwise_affine: bool = False

    def __init__(self, config: Config):
        super().__init__()
        self.dim = config.dim
        self.eps = config.eps
        if config.elementwise_affine:
            self.weight = nn.Parameter(torch.empty(config.dim))
            self.bias = nn.Parameter(torch.empty(config.dim))
        else:
            self.weight = None
            self.bias = None

    def reset_parameters(self) -> None:
        if self.weight is not None:
            nn.init.ones_(self.weight)
            nn.init.zeros_(self.bias)

    def forward(self, x: Tensor) -> Tensor:
        weight = self.weight.float() if self.weight is not None else None
        bias = self.bias.float() if self.bias is not None else None
        return F.layer_norm(x.float(), (self.dim,), weight, bias, self.eps).to(x.dtype)


class _MLP(Module):
    """``linear_1 -> act -> linear_2`` with diffusers' names (TimestepEmbedding,
    PixArtAlphaTextProjection)."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        in_dim: int
        dim: int
        act: str  # "silu" or "gelu_tanh"
        keep_fp32: bool = False

    def __init__(self, config: Config):
        super().__init__()
        self.linear_1 = _linear(config.in_dim, config.dim, keep_fp32=config.keep_fp32)
        self.linear_2 = _linear(config.dim, config.dim, keep_fp32=config.keep_fp32)
        self.act = config.act

    def forward(self, x: Tensor) -> Tensor:
        x = self.linear_1(x)
        x = F.silu(x) if self.act == "silu" else F.gelu(x, approximate="tanh")
        return self.linear_2(x)


class WanTimeTextEmbedding(Module):
    """diffusers ``WanTimeTextImageEmbedding`` without the image embedder."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        freq_dim: int
        text_dim: int

    def __init__(self, config: Config):
        super().__init__()
        self.freq_dim = config.freq_dim
        self.time_embedder = _MLP.Config(
            in_dim=config.freq_dim, dim=config.dim, act="silu", keep_fp32=True
        ).build()
        self.time_proj = _linear(config.dim, 6 * config.dim)
        self.text_embedder = _MLP.Config(
            in_dim=config.text_dim, dim=config.dim, act="gelu_tanh"
        ).build()

    def forward(
        self, timestep_B: Tensor, text_BSE: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        text_BSE = text_BSE.to(self.text_embedder.linear_1.weight.dtype)
        t = timestep_embedding(timestep_B, self.freq_dim)
        t = t.to(self.time_embedder.linear_1.weight.dtype)
        temb_BD = self.time_embedder(t).type_as(text_BSE)
        timestep_proj_B6D = self.time_proj(F.silu(temb_BD)).unflatten(1, (6, -1))
        return temb_BD, timestep_proj_B6D, self.text_embedder(text_BSE)


# ---------------------------------------------------------------------------
# Transformer block
# ---------------------------------------------------------------------------


class WanAttention(Module):
    """diffusers ``WanAttention`` (``WanAttnProcessor``), text-to-video only."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        num_heads: int
        eps: float = 1e-6
        q_chunk: int = 0
        """Queries per ``chunked_sdpa`` call; 0 attends all queries at once."""

    def __init__(self, config: Config):
        super().__init__()
        dim = config.dim
        self.num_heads = config.num_heads
        self.q_chunk = config.q_chunk
        self.to_q = _linear(dim, dim)
        self.to_k = _linear(dim, dim)
        self.to_v = _linear(dim, dim)
        self.to_out = ModuleList([_linear(dim, dim)])
        self.norm_q = RMSNorm.Config(normalized_shape=dim, eps=config.eps).build()
        self.norm_k = RMSNorm.Config(normalized_shape=dim, eps=config.eps).build()

    def forward(
        self,
        x_BLD: Tensor,
        context_BSD: Tensor | None = None,
        rotary_emb: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        context = x_BLD if context_BSD is None else context_BSD
        q = self.norm_q(self.to_q(x_BLD)).unflatten(2, (self.num_heads, -1))
        k = self.norm_k(self.to_k(context)).unflatten(2, (self.num_heads, -1))
        v = self.to_v(context).unflatten(2, (self.num_heads, -1))
        if rotary_emb is not None:
            q = apply_rotary_emb(q, *rotary_emb)
            k = apply_rotary_emb(k, *rotary_emb)
        out = chunked_sdpa(q, k, v, q_chunk=self.q_chunk).flatten(2, 3).type_as(q)
        return self.to_out[0](out)


class _GELUProj(Module):
    """diffusers ``GELU(approximate="tanh")``: ``proj`` then tanh GELU."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        inner_dim: int

    def __init__(self, config: Config):
        super().__init__()
        self.proj = _linear(config.dim, config.inner_dim)

    def forward(self, x: Tensor) -> Tensor:
        return F.gelu(self.proj(x), approximate="tanh")


class WanFeedForward(Module):
    """diffusers ``FeedForward(activation_fn="gelu-approximate")``: ``net.0.proj``,
    dropout (``net.1``, identity here), ``net.2``."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        inner_dim: int

    def __init__(self, config: Config):
        super().__init__()
        self.net = ModuleList(
            [
                _GELUProj.Config(dim=config.dim, inner_dim=config.inner_dim).build(),
                Identity.Config().build(),
                _linear(config.inner_dim, config.dim),
            ]
        )

    def forward(self, x: Tensor) -> Tensor:
        for layer in self.net:
            x = layer(x)
        return x


class WanTransformerBlock(Module):
    """diffusers ``WanTransformerBlock`` for Wan2.1 (per-sample modulation)."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        ffn_dim: int
        num_heads: int
        eps: float = 1e-6
        cross_attn_norm: bool = True
        q_chunk: int = 0
        preserve_dtype_params: tuple[str, ...] = ("scale_shift_table",)

    def __init__(self, config: Config):
        super().__init__()
        dim = config.dim
        self.dim = dim
        attn = WanAttention.Config(
            dim=dim, num_heads=config.num_heads, eps=config.eps, q_chunk=config.q_chunk
        )
        self.norm1 = WanFP32LayerNorm.Config(dim=dim, eps=config.eps).build()
        self.attn1 = attn.build()
        self.attn2 = attn.build()
        if config.cross_attn_norm:
            norm2 = WanFP32LayerNorm.Config(
                dim=dim,
                eps=config.eps,
                elementwise_affine=True,
                preserve_dtype_params=("weight", "bias"),
            )
            self.norm2 = norm2.build()
        else:
            self.norm2 = Identity.Config().build()
        self.ffn = WanFeedForward.Config(dim=dim, inner_dim=config.ffn_dim).build()
        self.norm3 = WanFP32LayerNorm.Config(dim=dim, eps=config.eps).build()
        self.scale_shift_table = nn.Parameter(torch.empty(1, 6, dim))

    def reset_parameters(self) -> None:
        nn.init.normal_(self.scale_shift_table, std=self.dim**-0.5)

    def forward(
        self,
        x_BLD: Tensor,
        context_BSD: Tensor,
        timestep_proj_B6D: Tensor,
        rotary_emb: tuple[Tensor, Tensor],
    ) -> Tensor:
        (
            shift_msa,
            scale_msa,
            gate_msa,
            c_shift_msa,
            c_scale_msa,
            c_gate_msa,
        ) = (
            self.scale_shift_table + timestep_proj_B6D.float()
        ).chunk(6, dim=1)

        # 1. Self-attention
        h = (self.norm1(x_BLD.float()) * (1 + scale_msa) + shift_msa).type_as(x_BLD)
        attn = self.attn1(h, None, rotary_emb)
        x_BLD = (x_BLD.float() + attn * gate_msa).type_as(x_BLD)

        # 2. Cross-attention
        h = self.norm2(x_BLD.float()).type_as(x_BLD)
        x_BLD = x_BLD + self.attn2(h, context_BSD, None)

        # 3. Feed-forward
        h = (self.norm3(x_BLD.float()) * (1 + c_scale_msa) + c_shift_msa).type_as(x_BLD)
        ff = self.ffn(h)
        return (x_BLD.float() + ff.float() * c_gate_msa).type_as(x_BLD)
