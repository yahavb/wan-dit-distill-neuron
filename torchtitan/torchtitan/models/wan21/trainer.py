# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Flow-matching fine-tuning of Wan2.1 T2V on precomputed teacher samples.

The student DiT is trained with Wan's flow-matching objective on latents the
teacher generated (``WanLatentDataLoader``): ``x_t = (1 - sigma) x0 + sigma eps``,
``timestep = 1000 sigma``, loss ``MSE(v(x_t), eps - x0)``, with ``sigma`` from
Wan's shifted uniform schedule (``WanModel.preprocess_inputs``). No text encoder
or VAE is built.

Besides the standard metrics, each log step reports the learning rate, the step
time and the loss per prompt (``prompt_loss/p<i>``; ``prompt_loss/uncond`` for
dropped prompts). After the last step, with ``diffusers_export_dir`` set and the
checkpointer's ``last_save_in_hf`` export, rank 0 writes a Diffusers
``transformer/`` folder there.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any

import torch

from torchtitan.components.loss import MSELoss
from torchtitan.distributed import utils as dist_utils
from torchtitan.trainer import Trainer
from .data import WanLatentDataLoader, WanNoTokenizer
from .model import WanModel
from .state_dict_adapter import (
    DIFFUSERS_CONFIG_NAME,
    export_diffusers_transformer,
    resolve_transformer_dir,
)
from .validator import WanValidator

logger = logging.getLogger(__name__)

__all__ = ["WanFlowMatchConfig", "WanFlowMatchLoss", "WanFlowMatchTrainer"]

_PROMPT_LOSS = "prompt_loss/"


def _prompt_name(prompt_index: int) -> str:
    return "uncond" if prompt_index < 0 else f"p{prompt_index}"


class WanFlowMatchLoss(MSELoss):
    """Sum-reduced MSE over the global element count, plus the loss per prompt.

    The per-prompt metrics are a sum of per-sample mean losses and a sample
    count per prompt (``_mean`` keys are summed over microbatches and ranks); the
    trainer divides them for logging. ``prompt_indices`` must be the same on
    every rank, since the metric collectives run per key.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(MSELoss.Config):
        pass

    def __init__(self, config: Config):
        super().__init__(config)
        self.prompt_indices: list[int] = []

    def __call__(  # pyrefly: ignore [bad-override]
        self,
        pred: torch.Tensor,
        labels: torch.Tensor,
        global_loss_token_counts: torch.Tensor | None = None,
        prompt_index: torch.Tensor | None = None,
        **kwargs: Any,
    ):
        loss, metrics = MSELoss.__call__(
            self, pred, labels, global_loss_token_counts, **kwargs
        )
        if prompt_index is not None and self.prompt_indices:
            with torch.no_grad():
                per_sample = (
                    (pred.float() - labels.float()).square().flatten(1).mean(dim=1)
                )
                for index in [*self.prompt_indices, -1]:
                    mask = (prompt_index == index).float()
                    name = _prompt_name(index)
                    metrics[f"{_PROMPT_LOSS}{name}_sum_mean"] = (
                        per_sample * mask
                    ).sum()
                    metrics[f"{_PROMPT_LOSS}{name}_count_mean"] = mask.sum()
        return loss, metrics


@dataclass(kw_only=True, slots=True)
class WanFlowMatchConfig:
    """Wan's flow-matching training schedule."""

    shift: float = 5.0
    """Timestep shift: ``sigma = shift * u / (1 + (shift - 1) * u)``, ``u ~ U(0, 1)``."""


class WanFlowMatchTrainer(Trainer):
    @dataclass(kw_only=True, slots=True)
    class Config(Trainer.Config):
        tokenizer: WanNoTokenizer.Config = field(  # pyrefly: ignore [bad-override]
            default_factory=WanNoTokenizer.Config
        )
        dataloader: WanLatentDataLoader.Config = (
            field(  # pyrefly: ignore [bad-override]
                default_factory=WanLatentDataLoader.Config
            )
        )
        validator: WanValidator.Config | None = None  # pyrefly: ignore [bad-override]
        loss: WanFlowMatchLoss.Config = field(  # pyrefly: ignore [bad-override]
            default_factory=WanFlowMatchLoss.Config
        )
        flow: WanFlowMatchConfig = field(default_factory=WanFlowMatchConfig)
        diffusers_export_dir: str = ""
        """Where to write the Diffusers transformer folder after the last step;
        empty skips it."""

        def __post_init__(self) -> None:
            Trainer.Config.__post_init__(self)
            if not isinstance(self.model, WanModel.Config):
                raise ValueError("WanFlowMatchTrainer trains a WanModel.")
            if self.parallelism.pipeline_parallel_degree > 1:
                raise ValueError("WanModel does not support pipeline parallelism.")

    def __init__(self, config: Config):
        super().__init__(config)
        # Noise and sigmas are drawn per step on each rank, so data-parallel
        # ranks need distinct model RNG streams (as in FluxTrainer).
        dist_utils.set_determinism(
            self.engine.parallelism_context,
            self.engine.device,
            config.debug,
            distinct_seed_mesh_axes=["cp", "dp_shard", "dp_replicate"],
        )
        self.engine.preprocess_inputs_kwargs = {"shift": config.flow.shift}
        loss_fn = self.engine.loss_fn
        assert isinstance(loss_fn, WanFlowMatchLoss)
        assert isinstance(self.dataloader, WanLatentDataLoader)
        loss_fn.prompt_indices = list(self.dataloader.prompt_indices)
        self._log_step_metrics = self.metrics_processor.log
        self.metrics_processor.log = self._log  # pyrefly: ignore [bad-assignment]

    def _log(
        self,
        step: int,
        global_avg_loss: float,
        global_max_loss: float,
        grad_norm: float,
        extra_metrics: dict[str, Any] | None = None,
        *,
        num_flops: float,
    ) -> None:
        processor = self.metrics_processor
        assert processor.step_last_log is not None
        step_time = (time.perf_counter() - processor.time_last_log) / max(
            step - processor.step_last_log, 1
        )
        extra = dict(extra_metrics or {})
        prompt_losses = {}
        for key in [
            k for k in extra if k.startswith(_PROMPT_LOSS) and k.endswith("_sum_mean")
        ]:
            name = key[len(_PROMPT_LOSS) : -len("_sum_mean")]
            total = extra.pop(key)
            count = extra.pop(f"{_PROMPT_LOSS}{name}_count_mean")
            if count > 0:
                prompt_losses[name] = total / count
                extra[f"{_PROMPT_LOSS}{name}"] = prompt_losses[name]
        self._log_step_metrics(
            step,
            global_avg_loss,
            global_max_loss,
            grad_norm,
            extra_metrics=extra,
            num_flops=num_flops,
        )
        lrs = "  ".join(f"{k}: {v:.3e}" for k, v in extra.items() if k.startswith("lr"))
        prompts = "  ".join(f"{k}: {v:.5f}" for k, v in sorted(prompt_losses.items()))
        logger.info(f"step: {step:2}  {lrs}  step_time: {step_time:.2f}s  {prompts}")

    def train(self) -> None:
        super().train()
        self._export_diffusers()

    def _export_diffusers(self) -> None:
        config = self.config
        if not config.diffusers_export_dir:
            return
        checkpointer = config.checkpointer
        if checkpointer is None or not checkpointer.last_save_in_hf:
            logger.warning(
                "diffusers_export_dir needs a checkpointer with last_save_in_hf; "
                "skipping the Diffusers export."
            )
            return
        if torch.distributed.get_rank() != 0:
            return
        src = self.engine.checkpointer._create_last_step_id(
            self.engine.num_completed_steps
        )
        assert isinstance(config.model, WanModel.Config)
        base_dir = resolve_transformer_dir(config.hf_assets_path)
        export_diffusers_transformer(
            src,
            config.diffusers_export_dir,
            config.model,
            base_config_path=os.path.join(base_dir, DIFFUSERS_CONFIG_NAME),
        )
