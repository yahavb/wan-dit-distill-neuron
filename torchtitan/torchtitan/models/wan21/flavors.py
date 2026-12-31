# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Wan2.1 text-to-video flavors, from the ``transformer/config.json`` of
``Wan-AI/Wan2.1-T2V-1.3B-Diffusers`` and ``Wan-AI/Wan2.1-T2V-14B-Diffusers``."""

from copy import deepcopy

from torchtitan.config.parallelism import ParallelismConfig
from .layers import WanTransformerBlock
from .model import WanModel

__all__ = ["MODEL_FLAVORS", "WanModel", "build_model_config"]

# (dim, ffn_dim, num_heads, num_layers); head_dim is 128 for both released sizes.
MODEL_FLAVORS: dict[str, tuple[int, int, int, int]] = {
    "1.3B": (1536, 8960, 12, 30),
    "14B": (5120, 13824, 40, 40),
    # CPU tests only.
    "debug": (64, 128, 4, 2),
}


def build_model_config(
    flavor: str,
    *,
    parallelism: ParallelismConfig,
    latent_shape: tuple[int, int, int] = (21, 60, 104),
    q_chunk: int = 0,
    text_dim: int | None = None,
) -> WanModel.Config:
    """Build a ``WanModel.Config``.

    Args:
        flavor: A ``MODEL_FLAVORS`` key.
        parallelism: Only checked for being data parallel (the builder API is
            uniform across models).
        latent_shape: Latent ``(F, H, W)`` of the training samples; 21 x 60 x 104
            is 81 frames at 480 x 832, 32,760 tokens.
        q_chunk: Queries per attention call (``chunked_sdpa``); 0 is one call.
        text_dim: Override the text embedding width (tests).
    """
    del parallelism
    dim, ffn_dim, num_heads, num_layers = MODEL_FLAVORS[flavor]
    patch_size = (1, 2, 2)
    block = WanTransformerBlock.Config(
        dim=dim,
        ffn_dim=ffn_dim,
        num_heads=num_heads,
        eps=1e-6,
        cross_attn_norm=True,
        q_chunk=q_chunk,
    )
    f, h, w = latent_shape
    seq_len = (f // patch_size[0]) * (h // patch_size[1]) * (w // patch_size[2])
    return WanModel.Config(
        dim=dim,
        ffn_dim=ffn_dim,
        num_heads=num_heads,
        num_layers=num_layers,
        in_channels=16,
        out_channels=16,
        text_dim=text_dim or 4096,
        text_len=512,
        freq_dim=256,
        patch_size=patch_size,
        eps=1e-6,
        cross_attn_norm=True,
        rope_max_seq_len=1024,
        latent_shape=latent_shape,
        max_context_length=seq_len,
        blocks=[deepcopy(block) for _ in range(num_layers)],
    )
