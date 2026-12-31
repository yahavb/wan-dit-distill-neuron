# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Fixed-sigma validation loss for Wan2.1 flow matching.

Each held-out sample (the teacher samples whose seed is in ``seeds``) is noised at
every sigma in ``sigmas`` with noise drawn from a fixed generator seed, so the loss
of one validation is comparable with every other one of the run. The samples are
split round-robin over the data-parallel ranks; every rank runs the same number of
forwards (ranks short of a sample repeat one with weight 0), as FSDP requires.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.distributed as dist

from torchtitan.components.validator import BaseValidator
from torchtitan.models.base.model import BaseModel
from .data import find_samples, load_sample

logger = logging.getLogger(__name__)

__all__ = ["WanValidator"]


class WanValidator(BaseValidator):
    @dataclass(kw_only=True, slots=True)
    class Config(BaseValidator.Config):
        data_root: str = ""
        seeds: list[int] = field(default_factory=list)
        """Teacher seeds held out of training (``WanLatentDataLoader.exclude_seeds``)."""
        train_seeds: list[int] = field(default_factory=list)
        """Training seeds also scored with the same fixed noise: a deterministic curve
        of how well the model fits its own training videos."""
        prompts: list[int] = field(default_factory=list)
        """If set, score only these prompt indices."""
        sigmas: list[float] = field(default_factory=lambda: [0.1, 0.3, 0.5, 0.7, 0.9])
        noise_seed: int = 1234

        def __post_init__(self) -> None:
            BaseValidator.Config.__post_init__(self)
            if not self.seeds and not self.train_seeds:
                raise ValueError("WanValidator needs held-out or training seeds.")

    def __init__(self, config: Config, **kwargs: Any) -> None:
        super().__init__(config)
        self.parallelism_context = kwargs["parallelism_context"]
        self.metrics_processor = kwargs["metrics_processor"]
        self.dp_world_size = kwargs.get("dp_world_size", 1)
        self.dp_rank = kwargs.get("dp_rank", 0)
        all_samples = [
            s
            for s in find_samples(config.data_root)
            if not config.prompts or s.prompt_index in config.prompts
        ]
        # name -> samples; "held-out" keeps the original metric names.
        self.sets = {}
        for name, seeds in (("held-out", config.seeds), ("train", config.train_seeds)):
            if not seeds:
                continue
            chosen = [s for s in all_samples if s.seed in set(seeds)]
            if not chosen:
                raise ValueError(
                    f"No samples with seeds {sorted(seeds)} under {config.data_root!r}"
                )
            self.sets[name] = chosen
        logger.info(
            "WanValidator: "
            + ", ".join(f"{len(v)} {k} samples" for k, v in self.sets.items())
            + f" x {len(config.sigmas)} sigmas"
        )

    def _noise(
        self, sample_idx: int, sigma_idx: int, shape: torch.Size
    ) -> torch.Tensor:
        generator = torch.Generator().manual_seed(
            self.config.noise_seed + 1000 * sample_idx + sigma_idx
        )
        return torch.randn(shape, generator=generator)

    @torch.no_grad()
    def validate(self, model_parts: list[BaseModel], step: int) -> None:
        sigmas = self.config.sigmas
        self.metrics_processor.reset()
        results = {
            name: self._score(model_parts[0], samples)
            for name, samples in self.sets.items()
        }
        extra = {}
        for name, per_sigma in results.items():
            prefix = "validation_metrics/" if name == "held-out" else "validation_metrics/train_"
            extra.update(
                {f"{prefix}loss_sigma_{sigma:g}": value for sigma, value in zip(sigmas, per_sigma, strict=True)}
            )
            extra[f"{prefix}mean_loss"] = sum(per_sigma) / len(per_sigma)
            logger.info(
                "validation step %d  %s  mean %.5f  "
                + "  ".join(
                    f"sigma {s:g}: {v:.5f}" for s, v in zip(sigmas, per_sigma, strict=True)
                ),
                step,
                name,
                sum(per_sigma) / len(per_sigma),
            )
        main = results.get("held-out", next(iter(results.values())))
        self.metrics_processor.log_validation(
            loss=sum(main) / len(main), step=step, extra_metrics=extra
        )

    def _score(self, model: BaseModel, samples: list) -> list[float]:
        """Mean fixed-noise loss per sigma over ``samples``, reduced over the dp ranks."""
        device = next(model.parameters()).device
        sigmas = self.config.sigmas
        sums = [0.0] * len(sigmas)
        counts = [0.0] * len(sigmas)
        num_rounds = math.ceil(len(samples) / self.dp_world_size)
        for round_idx in range(num_rounds):
            sample_idx = round_idx * self.dp_world_size + self.dp_rank
            weight = 1.0 if sample_idx < len(samples) else 0.0
            sample_idx = min(sample_idx, len(samples) - 1)
            x0, prompt_embeds, _ = load_sample(samples[sample_idx])
            x0 = x0[None].float()
            x0_dev = x0.to(device)
            embeds = prompt_embeds[None].to(device)
            for j, sigma in enumerate(sigmas):
                noise = self._noise(sample_idx, j, x0.shape).to(device)
                x_t = (1 - sigma) * x0_dev + sigma * noise
                timestep = torch.full((1,), sigma * 1000.0, device=device)
                with self.parallelism_context.activate_spmd():
                    pred = model(x_t, timestep=timestep, encoder_hidden_states=embeds)
                loss = torch.mean((pred.float() - (noise - x0_dev)) ** 2)
                sums[j] += weight * float(loss.item())
                counts[j] += weight
        # float32: Neuron has no float64.
        totals = torch.tensor(sums + counts, dtype=torch.float32, device=device)
        if self.parallelism_context.dp_enabled:
            dist.all_reduce(
                totals, group=self.parallelism_context.get_mesh("dp").get_group()
            )
        totals = totals.cpu()
        return (totals[: len(sigmas)] / totals[len(sigmas) :]).tolist()
