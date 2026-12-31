# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Wan2.1 text-to-video DiT (``WanTransformer3DModel`` of diffusers 0.40).

Shape suffixes: B = batch, C = latent channels, F/H/W = latent frames, height and
width, L = video tokens, S = text tokens, D = model dim.
"""

from dataclasses import dataclass
from typing import Any, Self

import torch
import torch_remat as remat
from torch import nn, Tensor

from torchtitan.config import PrecisionConfig, TORCH_DTYPE_MAP
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import ActivationRematConfig
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.distributed.spmd_types import annotate_replicated_parameters
from torchtitan.models.base import BaseModel
from torchtitan.models.base.model import FlopsEstimator
from torchtitan.models.base.module import Module, ModuleList
from torchtitan.models.common.flops import (
    get_parameter_counts,
    quadratic_attention_flops_per_token,
)
from torchtitan.models.common.linear import Linear
from .layers import (
    WanFP32LayerNorm,
    WanPatchEmbedding,
    WanRotaryPosEmbed,
    WanTimeTextEmbedding,
    WanTransformerBlock,
)
from .state_dict_adapter import WanStateDictAdapter

__all__ = ["WanModel", "sample_flow_matching_inputs"]


def sample_flow_matching_inputs(
    latents_BCFHW: Tensor, *, shift: float
) -> tuple[Tensor, Tensor, Tensor]:
    """Wan's flow-matching training sample on device.

    ``u ~ U(0, 1)``, ``sigma = shift * u / (1 + (shift - 1) * u)``,
    ``x_t = (1 - sigma) * x0 + sigma * eps`` and ``target = eps - x0``.

    Returns:
        ``(x_t, timestep = 1000 * sigma, target)``.
    """
    x0 = latents_BCFHW.float()
    noise = torch.randn_like(x0)
    u = torch.rand((x0.shape[0],), device=x0.device)
    sigma = shift * u / (1 + (shift - 1) * u)
    s = sigma.view(-1, 1, 1, 1, 1)
    return (1 - s) * x0 + s * noise, sigma * 1000.0, noise - x0


class WanModel(BaseModel):
    """Wan2.1 T2V transformer: velocity prediction for ``[B, 16, F, H, W]`` latents."""

    state_dict_adapter_cls = WanStateDictAdapter

    @dataclass(kw_only=True, slots=True)
    class Config(BaseModel.Config):
        dim: int
        ffn_dim: int
        num_heads: int
        num_layers: int
        in_channels: int = 16
        out_channels: int = 16
        text_dim: int = 4096
        text_len: int = 512
        freq_dim: int = 256
        patch_size: tuple[int, int, int] = (1, 2, 2)
        eps: float = 1e-6
        cross_attn_norm: bool = True
        rope_max_seq_len: int = 1024
        latent_shape: tuple[int, int, int] = (21, 60, 104)
        """Latent ``(F, H, W)`` of the training videos; sets ``max_context_length``."""
        preserve_dtype_params: tuple[str, ...] = ("scale_shift_table",)
        blocks: list[WanTransformerBlock.Config]

        def get_parameter_counts(self, model: Module) -> tuple[int, int]:
            return get_parameter_counts(model)

        def build_flops_estimator(
            self, model: Module, *, seq_len: int
        ) -> FlopsEstimator:
            d, text_len = self.dim, self.text_len
            # Per video token: every block linear except the cross-attention K/V,
            # which see the text tokens, plus patch embedding and output projection.
            per_block = 4 * d * d + 2 * d * d + 2 * d * self.ffn_dim
            patch = (
                self.in_channels
                * d
                * (self.patch_size[0] * self.patch_size[1] * self.patch_size[2])
            )
            out = (
                d
                * self.out_channels
                * (self.patch_size[0] * self.patch_size[1] * self.patch_size[2])
            )
            nparams_per_token = per_block * self.num_layers + patch + out
            flops_per_token = 6 * nparams_per_token
            head_dim = d // self.num_heads
            flops_per_token += self.num_layers * (
                quadratic_attention_flops_per_token(
                    num_heads=self.num_heads,
                    qk_head_dim=head_dim,
                    v_head_dim=head_dim,
                    seq_len=seq_len,
                )
                + quadratic_attention_flops_per_token(
                    num_heads=self.num_heads,
                    qk_head_dim=head_dim,
                    v_head_dim=head_dim,
                    seq_len=text_len,
                )
            )
            # Per sample: cross-attention K/V over the text tokens.
            flops_per_sample = 6 * 2 * d * d * text_len * self.num_layers
            return lambda input_dict: (
                flops_per_token * seq_len + flops_per_sample
            ) * int(input_dict["labels"].shape[0])

    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        d = config.dim
        head_dim = d // config.num_heads
        self.rope = WanRotaryPosEmbed.Config(
            head_dim=head_dim,
            patch_size=config.patch_size,
            max_seq_len=config.rope_max_seq_len,
        ).build()
        self.patch_embedding = WanPatchEmbedding.Config(
            in_channels=config.in_channels, dim=d, patch_size=config.patch_size
        ).build()
        self.condition_embedder = WanTimeTextEmbedding.Config(
            dim=d, freq_dim=config.freq_dim, text_dim=config.text_dim
        ).build()
        self.blocks = ModuleList([cfg.build() for cfg in config.blocks])
        self.norm_out = WanFP32LayerNorm.Config(dim=d, eps=config.eps).build()
        num_patch = config.patch_size[0] * config.patch_size[1] * config.patch_size[2]
        self.proj_out = Linear.Config(
            in_features=d, out_features=config.out_channels * num_patch, bias=True
        ).build()
        self.scale_shift_table = nn.Parameter(torch.empty(1, 2, d))

    def reset_parameters(self) -> None:
        nn.init.normal_(self.scale_shift_table, std=self.config.dim**-0.5)

    def pipeline(self, **kwargs: Any) -> tuple[Any, list[BaseModel], bool, bool]:
        raise NotImplementedError("WanModel does not support pipeline parallelism.")

    def parallelize(
        self,
        *,
        parallelism_context: ParallelismContext,
        precision: PrecisionConfig,
        parallelism: ParallelismConfig,
        local_compile: LocalCompileConfig,
        activation_remat: ActivationRematConfig | None,
        dump_folder: str,
    ) -> Self:
        """Activation checkpointing per block, then FSDP2 per block.

        Only data parallelism is implemented. Context parallelism hook: shard the
        video tokens (dim 1 after ``patch_embedding`` and the RoPE tables) over
        ``cp`` and all-gather K/V in ``attn1`` before ``chunked_sdpa``, as Flux's
        ``_prepare_flux_attention_inputs`` does; cross-attention K/V (text) and
        the per-sample modulation are already whole on every rank.
        """
        if parallelism_context.cp_enabled or parallelism_context.tp_enabled:
            raise NotImplementedError(
                "WanModel supports data parallelism only (no CP or TP yet)."
            )
        local_compile.apply()
        with parallelism_context.activate_spmd():
            if activation_remat is not None:
                for layer_id, block in self.blocks.named_children():
                    assert isinstance(block, Module)
                    block.configure_remat_regions([])
                    block.forward = remat.checkpoint(
                        region_name=f"blocks.{layer_id}",
                        preserve_rng_state=False,
                    )(block.forward)
            annotate_replicated_parameters(self, parallelism_context)
            self._apply_fsdp(
                parallelism_context=parallelism_context,
                precision=precision,
                parallelism=parallelism,
            )
        return self

    def _apply_fsdp(
        self,
        *,
        parallelism_context: ParallelismContext,
        precision: PrecisionConfig,
        parallelism: ParallelismConfig,
    ) -> None:
        if parallelism.fsdp_enable_cpu_offloading:
            raise ValueError("WanModel does not offload weights to the host.")

        from torch.distributed.fsdp import fully_shard

        from torchtitan.distributed.fsdp import (
            disable_fsdp_gradient_division,
            enable_fsdp_symm_mem,
            mixed_precision_policy,
            resolve_fsdp_mesh,
        )

        dp_mesh, dp_mesh_dims = resolve_fsdp_mesh(parallelism_context)
        fsdp_config: dict[str, Any] = {
            "mesh": dp_mesh,
            # The forward casts its own inputs; FSDP must not lower the float32
            # RoPE tables and timesteps to param_dtype.
        }
        import inspect

        from torch.distributed.fsdp import MixedPrecisionPolicy

        has_override = (
            "param_dtype_override_fn"
            in inspect.signature(MixedPrecisionPolicy).parameters
        )
        if has_override:
            fsdp_config["mp_policy"] = mixed_precision_policy(
                self,
                param_dtype=TORCH_DTYPE_MAP[precision.param_dtype],
                reduce_dtype=TORCH_DTYPE_MAP[precision.reduce_dtype],
                cast_forward_inputs=False,
            )
        if dp_mesh_dims is not None:
            fsdp_config["dp_mesh_dims"] = dp_mesh_dims

        if has_override:
            fully_shard(self.condition_embedder, **fsdp_config)
        else:
            # This torch has no per-parameter dtype override: keep the time
            # embedder in float32 as its own FSDP unit; the modulation tables
            # then compute in param_dtype.
            fsdp_config["mp_policy"] = MixedPrecisionPolicy(
                param_dtype=TORCH_DTYPE_MAP[precision.param_dtype],
                reduce_dtype=TORCH_DTYPE_MAP[precision.reduce_dtype],
                cast_forward_inputs=False,
            )
            fully_shard(
                self.condition_embedder.time_embedder,
                **{
                    **fsdp_config,
                    "mp_policy": MixedPrecisionPolicy(
                        param_dtype=torch.float32,
                        reduce_dtype=TORCH_DTYPE_MAP[precision.reduce_dtype],
                        cast_forward_inputs=False,
                    ),
                },
            )
            fully_shard(self.condition_embedder, **fsdp_config)
        for block in self.blocks:
            fully_shard(block, **fsdp_config)
        fully_shard(self, **fsdp_config)
        enable_fsdp_symm_mem(self, parallelism.fsdp_symm_mem_scope)
        disable_fsdp_gradient_division(self)

    def preprocess_inputs(
        self,
        input_dict: dict[str, Any],
        *,
        parallelism_context: ParallelismContext,
        parallelism: ParallelismConfig,
        max_num_documents: int | None = None,
        **kwargs: Any,
    ) -> tuple[Tensor, Tensor, dict[str, Any], dict[str, Any]]:
        """Noise teacher latents for one flow-matching step.

        ``kwargs["shift"]`` is the timestep shift of Wan's training schedule.
        """
        del parallelism_context, parallelism, max_num_documents
        with torch.no_grad():
            x_t, timestep, target = sample_flow_matching_inputs(
                input_dict["labels"], shift=float(kwargs["shift"])
            )
        return (
            x_t,
            target,
            {
                "timestep": timestep,
                "encoder_hidden_states": input_dict["prompt_embeds"],
            },
            {"prompt_index": input_dict["prompt_index"]},
        )

    def forward(
        self,
        hidden_states: Tensor,
        timestep: Tensor,
        encoder_hidden_states: Tensor,
    ) -> Tensor:
        """Predict the flow velocity ``eps - x0``.

        Args:
            hidden_states: Noisy latents ``[B, C, F, H, W]``.
            timestep: ``[B]`` in ``[0, 1000]``.
            encoder_hidden_states: UMT5 prompt embeddings ``[B, S, text_dim]``.

        Returns:
            ``[B, out_channels, F, H, W]`` in the parameter dtype.
        """
        b, _, f, h, w = hidden_states.shape
        pt, ph, pw = self.config.patch_size
        grid = (f // pt, h // ph, w // pw)

        rotary_emb = self.rope(grid)
        x_BLD = self.patch_embedding(hidden_states)
        temb_BD, timestep_proj_B6D, context_BSD = self.condition_embedder(
            timestep, encoder_hidden_states
        )
        for block in self.blocks:
            x_BLD = block(x_BLD, context_BSD, timestep_proj_B6D, rotary_emb)

        shift, scale = (self.scale_shift_table + temb_BD.unsqueeze(1)).chunk(2, dim=1)
        x_BLD = (self.norm_out(x_BLD.float()) * (1 + scale) + shift).type_as(x_BLD)
        x_BLD = self.proj_out(x_BLD)

        x = x_BLD.reshape(b, *grid, pt, ph, pw, -1)
        x = x.permute(0, 7, 1, 4, 2, 5, 3, 6)
        # A copy, not a view of proj_out's output: FSDP's pre-backward hook on
        # the root output must not be bypassed by a later in-place op.
        return x.flatten(6, 7).flatten(4, 5).flatten(2, 3).clone()
