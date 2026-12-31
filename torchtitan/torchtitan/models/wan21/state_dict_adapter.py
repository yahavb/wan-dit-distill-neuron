# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Diffusers <-> TorchTitan state dicts for Wan2.1, and the Diffusers export.

``WanModel`` uses diffusers' module names, so the key mapping is the identity.
The adapter still owns the Diffusers file layout: it reads the transformer's
``diffusion_pytorch_model.safetensors.index.json`` (Flux's adapter does the same)
so an HF export is sharded like the base checkpoint, and
``export_diffusers_transformer`` turns that export into a folder that diffusers
and SGLang Diffusion load as ``transformer/``.
"""

from __future__ import annotations

import glob
import json
import logging
import os
import re
from typing import Any, TYPE_CHECKING

from torchtitan.models.base.state_dict_adapter import StateDictAdapter

if TYPE_CHECKING:
    from .model import WanModel

logger = logging.getLogger(__name__)

__all__ = [
    "DIFFUSERS_CONFIG_NAME",
    "DIFFUSERS_INDEX_NAME",
    "WanStateDictAdapter",
    "diffusers_config",
    "export_diffusers_transformer",
    "resolve_transformer_dir",
]

DIFFUSERS_WEIGHTS_NAME = "diffusion_pytorch_model.safetensors"
DIFFUSERS_INDEX_NAME = "diffusion_pytorch_model.safetensors.index.json"
DIFFUSERS_CONFIG_NAME = "config.json"
_DIFFUSERS_VERSION = "0.40.0"


def resolve_transformer_dir(path: str) -> str:
    """A Diffusers pipeline root (with ``model_index.json``) -> its ``transformer/``."""
    if path and os.path.exists(os.path.join(path, "model_index.json")):
        return os.path.join(path, "transformer")
    return path


class WanStateDictAdapter(StateDictAdapter):
    """Identity key mapping between diffusers ``WanTransformer3DModel`` and ``WanModel``."""

    def __init__(self, model_config: WanModel.Config, hf_assets_path: str | None):
        hf_assets_path = resolve_transformer_dir(hf_assets_path or "") or None
        # The base class looks for model.safetensors.index.json; Diffusers names
        # it differently.
        StateDictAdapter.__init__(self, model_config, None)
        self.model_config = model_config
        self.hf_assets_path = hf_assets_path
        self.fqn_to_index_mapping = None
        if hf_assets_path:
            index_path = os.path.join(hf_assets_path, DIFFUSERS_INDEX_NAME)
            if os.path.exists(index_path):
                with open(index_path) as f:
                    weight_map = json.load(f)["weight_map"]
                self.fqn_to_index_mapping = {
                    key: int(
                        re.search(r"(\d+)-of-", name).group(1)
                    )  # pyrefly: ignore [missing-attribute]
                    for key, name in weight_map.items()
                }
            else:
                logger.info(
                    f"No {DIFFUSERS_INDEX_NAME} in {hf_assets_path}; an HF export "
                    "is one safetensors file."
                )

    def to_hf(
        self, state_dict: dict[str, Any], *, to_quantized_layout: bool = False
    ) -> dict[str, Any]:
        del to_quantized_layout
        return dict(state_dict)

    def from_hf(
        self, hf_state_dict: dict[str, Any], *, is_quantized_layout: bool = False
    ) -> dict[str, Any]:
        del is_quantized_layout
        # Diffusers ignores this I2V key on load; T2V checkpoints do not have it.
        return {k: v for k, v in hf_state_dict.items() if "norm_added_q" not in k}


def diffusers_config(model_config: WanModel.Config) -> dict[str, Any]:
    """The ``config.json`` of the equivalent diffusers ``WanTransformer3DModel``."""
    return {
        "_class_name": "WanTransformer3DModel",
        "_diffusers_version": _DIFFUSERS_VERSION,
        "added_kv_proj_dim": None,
        "attention_head_dim": model_config.dim // model_config.num_heads,
        "cross_attn_norm": model_config.cross_attn_norm,
        "eps": model_config.eps,
        "ffn_dim": model_config.ffn_dim,
        "freq_dim": model_config.freq_dim,
        "image_dim": None,
        "in_channels": model_config.in_channels,
        "num_attention_heads": model_config.num_heads,
        "num_layers": len(model_config.blocks),
        "out_channels": model_config.out_channels,
        "patch_size": list(model_config.patch_size),
        "pos_embed_seq_len": None,
        "qk_norm": "rms_norm_across_heads",
        "rope_max_seq_len": model_config.rope_max_seq_len,
        "text_dim": model_config.text_dim,
    }


def export_diffusers_transformer(
    src_dir: str,
    dst_dir: str,
    model_config: WanModel.Config,
    *,
    base_config_path: str | None = None,
    max_shard_bytes: int = 5 * 1024**3,
) -> list[str]:
    """Write a Diffusers ``transformer/`` folder from an HF safetensors export.

    Reads every ``*.safetensors`` file directly in ``src_dir`` (the
    ``last_save_in_hf`` export of the checkpointer), and writes
    ``diffusion_pytorch_model-0000i-of-0000N.safetensors`` shards of at most
    ``max_shard_bytes``, ``diffusion_pytorch_model.safetensors.index.json`` and
    ``config.json``. The config is copied from ``base_config_path`` when given
    (the base checkpoint's), else built by ``diffusers_config``; the two must
    describe the same architecture.

    Returns:
        The written file names.
    """
    from safetensors import safe_open
    from safetensors.torch import save_file

    files = sorted(glob.glob(os.path.join(src_dir, "*.safetensors")))
    if not files:
        raise FileNotFoundError(f"No safetensors files in {src_dir}")
    tensors: dict[str, Any] = {}
    for path in files:
        with safe_open(path, framework="pt") as f:
            for key in f.keys():
                tensors[key] = f.get_tensor(key)

    expected = diffusers_config(model_config)
    if base_config_path and os.path.exists(base_config_path):
        with open(base_config_path) as f:
            config = json.load(f)
        for key in (
            "num_layers",
            "num_attention_heads",
            "attention_head_dim",
            "ffn_dim",
        ):
            if config.get(key) != expected[key]:
                raise ValueError(
                    f"{base_config_path} has {key}={config.get(key)}, the model has "
                    f"{expected[key]}"
                )
    else:
        config = expected

    shards: list[dict[str, Any]] = [{}]
    size = 0
    for key in sorted(tensors):
        nbytes = tensors[key].numel() * tensors[key].element_size()
        if shards[-1] and size + nbytes > max_shard_bytes:
            shards.append({})
            size = 0
        shards[-1][key] = tensors[key].contiguous()
        size += nbytes

    os.makedirs(dst_dir, exist_ok=True)
    for stale in glob.glob(os.path.join(dst_dir, "diffusion_pytorch_model*")):
        os.remove(stale)
    names = []
    weight_map = {}
    for i, shard in enumerate(shards):
        name = f"diffusion_pytorch_model-{i + 1:05d}-of-{len(shards):05d}.safetensors"
        save_file(shard, os.path.join(dst_dir, name), metadata={"format": "pt"})
        names.append(name)
        weight_map.update({key: name for key in shard})
    total_size = sum(t.numel() * t.element_size() for t in tensors.values())
    with open(os.path.join(dst_dir, DIFFUSERS_INDEX_NAME), "w") as f:
        json.dump(
            {"metadata": {"total_size": total_size}, "weight_map": weight_map},
            f,
            indent=2,
            sort_keys=True,
        )
    with open(os.path.join(dst_dir, DIFFUSERS_CONFIG_NAME), "w") as f:
        json.dump(config, f, indent=2, sort_keys=True)
    names += [DIFFUSERS_INDEX_NAME, DIFFUSERS_CONFIG_NAME]
    logger.info(
        f"Wrote the Diffusers transformer ({len(tensors)} tensors) to {dst_dir}"
    )
    return names
