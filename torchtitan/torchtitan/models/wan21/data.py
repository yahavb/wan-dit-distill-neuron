# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Precomputed teacher samples for Wan2.1 flow-matching distillation.

The data root holds one folder per teacher sample, ``<run>/p<prompt>_s<seed>/``,
with

* ``latents.pt``: ``{"latents": [1, 16, F, H, W]}``, the teacher's denoised
  latents in the DiT's (normalized) latent space, before the pipeline
  un-normalizes them for the VAE;
* ``embeds.pt``: ``{"prompt_embeds": [1, 512, 4096], "negative_prompt_embeds":
  [1, 512, 4096] or None}``, the UMT5 embeddings the teacher was conditioned on.

No text encoder or VAE runs during training. Each rank reads its own share of a
seeded per-epoch permutation; every rank yields the same number of microbatches
per epoch (the remainder is dropped) so FSDP collectives stay aligned.
"""

from __future__ import annotations

import glob
import json
import logging
import os
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from torchtitan.components.data.loader import BaseDataLoader
from torchtitan.components.data.types import TrainingMicrobatch
from torchtitan.components.tokenizer import BaseTokenizer

logger = logging.getLogger(__name__)

__all__ = [
    "WanLatentDataLoader",
    "WanNoTokenizer",
    "WanSample",
    "WanTrainingMicrobatch",
    "find_samples",
    "load_sample",
]

_SAMPLE_DIR = re.compile(r"^p(\d+)_s(\d+)$")
_STATE_VERSION = 1


@dataclass(frozen=True, slots=True)
class WanSample:
    path: str
    prompt_index: int
    seed: int


def find_samples(data_root: str) -> list[WanSample]:
    """All ``p<prompt>_s<seed>`` folders with ``latents.pt`` under ``data_root``,
    sorted by path."""
    samples = []
    for latents_path in glob.glob(
        os.path.join(data_root, "**", "latents.pt"), recursive=True
    ):
        folder = os.path.dirname(latents_path)
        match = _SAMPLE_DIR.match(os.path.basename(folder))
        if match is None or not os.path.exists(os.path.join(folder, "embeds.pt")):
            continue
        samples.append(
            WanSample(
                folder, prompt_index=int(match.group(1)), seed=int(match.group(2))
            )
        )
    return sorted(samples, key=lambda s: s.path)


def load_sample(
    sample: WanSample,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """``(latents [16, F, H, W], prompt_embeds [S, E], negative_prompt_embeds or None)``."""
    latents = torch.load(
        os.path.join(sample.path, "latents.pt"), map_location="cpu", weights_only=True
    )["latents"]
    embeds = torch.load(
        os.path.join(sample.path, "embeds.pt"), map_location="cpu", weights_only=True
    )
    negative = embeds.get("negative_prompt_embeds")
    return (
        latents[0],
        embeds["prompt_embeds"][0],
        negative[0] if negative is not None else None,
    )


class WanNoTokenizer(BaseTokenizer):
    """The trainer always builds a tokenizer; Wan reads precomputed embeddings."""

    @dataclass(kw_only=True, slots=True)
    class Config(BaseTokenizer.Config):
        pass

    def __init__(self, config: Config | None = None, **kwargs: Any) -> None:
        del config, kwargs
        super().__init__()

    def encode(self, *args, **kwargs) -> list[int]:
        raise NotImplementedError("Wan trains on precomputed text embeddings.")

    def decode(self, *args, **kwargs) -> str:
        raise NotImplementedError("Wan trains on precomputed text embeddings.")

    def get_vocab_size(self) -> int:
        return 0


@dataclass(kw_only=True, slots=True)
class WanTrainingMicrobatch(TrainingMicrobatch):
    """One DP-local batch of teacher samples."""

    labels: torch.Tensor
    """Teacher latents ``x0`` ``[B, 16, F, H, W]``."""
    prompt_embeds: torch.Tensor
    """``[B, 512, 4096]``; the negative prompt's for dropped prompts."""
    prompt_index: torch.Tensor
    """``[B]`` prompt index from the folder name; -1 for a dropped prompt."""
    loss_token_counts: torch.Tensor
    routing_token_counts: torch.Tensor

    def as_input_dict(self) -> dict[str, Any]:
        return {
            "labels": self.labels,
            "prompt_embeds": self.prompt_embeds,
            "prompt_index": self.prompt_index,
        }


class WanLatentDataLoader(BaseDataLoader):
    """Microbatches of teacher samples with classifier-free prompt dropout."""

    @dataclass(kw_only=True, slots=True)
    class Config(BaseDataLoader.Config):
        data_root: str = ""
        prompt_dropout_prob: float = 0.1
        """Probability of replacing the prompt embeddings with the negative
        prompt's, which keeps the unconditional branch of classifier-free
        guidance trained."""
        exclude_seeds: list[int] = field(default_factory=list)
        """Seeds held out for validation."""
        include_seeds: list[int] = field(default_factory=list)
        """If set, train only on these seeds."""
        prompts: list[int] = field(default_factory=list)
        """If set, train only on these prompt indices."""
        repeat: int = 1
        """Each sample appears this many times per epoch (fresh noise each time), so a
        few samples can fill every data-parallel rank."""
        seed: int = 42

        def __post_init__(self) -> None:
            BaseDataLoader.Config.__post_init__(self)
            if not 0.0 <= self.prompt_dropout_prob <= 1.0:
                raise ValueError(
                    f"prompt_dropout_prob must be in [0, 1], got {self.prompt_dropout_prob}"
                )

    def __init__(
        self,
        config: Config,
        *,
        dp_world_size: int,
        dp_rank: int,
        max_context_length: int,
        num_tokens_per_microbatch: int,
        **kwargs: Any,
    ) -> None:
        del kwargs
        if num_tokens_per_microbatch % max_context_length:
            raise ValueError(
                f"num_tokens_per_microbatch ({num_tokens_per_microbatch}) must be a "
                f"multiple of the tokens per sample ({max_context_length})."
            )
        self._config = config
        self._dp_world_size = dp_world_size
        self._dp_rank = dp_rank
        self._rank_id = f"dp_rank_{dp_rank}"
        self._batch_size = num_tokens_per_microbatch // max_context_length
        excluded = set(config.exclude_seeds)
        self.samples = [
            s
            for s in find_samples(config.data_root)
            if s.seed not in excluded
            and (not config.include_seeds or s.seed in config.include_seeds)
            and (not config.prompts or s.prompt_index in config.prompts)
        ] * max(1, config.repeat)
        self.prompt_indices = sorted({s.prompt_index for s in self.samples})
        per_epoch = len(self.samples) // dp_world_size // self._batch_size
        if per_epoch == 0:
            raise ValueError(
                f"{len(self.samples)} training samples under {config.data_root!r} "
                f"cannot fill one microbatch of {self._batch_size} on each of "
                f"{dp_world_size} data-parallel ranks."
            )
        self._microbatches_per_epoch = per_epoch
        self._shared_negative: torch.Tensor | None = None
        self._epoch = 0
        self._microbatch_idx = 0
        logger.info(
            f"WanLatentDataLoader: {len(self.samples)} samples, prompts "
            f"{self.prompt_indices}, {per_epoch} microbatches of {self._batch_size} "
            f"per rank per epoch"
        )

    def _rank_order(self, epoch: int) -> list[int]:
        order = np.random.default_rng([self._config.seed, epoch]).permutation(
            len(self.samples)
        )
        usable = self._microbatches_per_epoch * self._batch_size * self._dp_world_size
        return order[:usable][self._dp_rank :: self._dp_world_size].tolist()

    def _negative_fallback(self) -> torch.Tensor | None:
        """A negative prompt embedding from any sample, for samples saved without one."""
        if self._shared_negative is None:
            for sample in self.samples:
                _, _, negative = load_sample(sample)
                if negative is not None:
                    self._shared_negative = negative
                    break
        return self._shared_negative

    def __iter__(self) -> Iterator[WanTrainingMicrobatch]:
        while True:
            order = self._rank_order(self._epoch)
            while self._microbatch_idx < self._microbatches_per_epoch:
                start = self._microbatch_idx * self._batch_size
                rows = order[start : start + self._batch_size]
                rng = np.random.default_rng(
                    [
                        self._config.seed,
                        self._epoch,
                        self._dp_rank,
                        self._microbatch_idx,
                    ]
                )
                latents, embeds, prompts = [], [], []
                for row in rows:
                    sample = self.samples[row]
                    x0, positive, negative = load_sample(sample)
                    prompt_index = sample.prompt_index
                    if rng.random() < self._config.prompt_dropout_prob:
                        negative = (
                            negative
                            if negative is not None
                            else self._negative_fallback()
                        )
                        if negative is not None:
                            positive, prompt_index = negative, -1
                    latents.append(x0)
                    embeds.append(positive)
                    prompts.append(prompt_index)
                self._microbatch_idx += 1
                labels = torch.stack(latents)
                num_elements = torch.tensor(labels.numel())
                yield WanTrainingMicrobatch(
                    labels=labels,
                    prompt_embeds=torch.stack(embeds),
                    prompt_index=torch.tensor(prompts, dtype=torch.int64),
                    loss_token_counts=num_elements,
                    routing_token_counts=num_elements.reshape(1),
                )
            self._epoch += 1
            self._microbatch_idx = 0

    def state_dict(self) -> dict[str, Any]:
        return {
            "version": _STATE_VERSION,
            "dp_world_size": self._dp_world_size,
            self._rank_id: json.dumps(
                {"epoch": self._epoch, "microbatch_idx": self._microbatch_idx}
            ),
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if not state_dict:
            return
        if state_dict.get("version") != _STATE_VERSION:
            raise ValueError(
                f"Unsupported WanLatentDataLoader state version {state_dict.get('version')}"
            )
        if state_dict.get("dp_world_size") != self._dp_world_size:
            raise ValueError(
                "Cannot resume WanLatentDataLoader after changing the data-parallel "
                f"degree ({state_dict.get('dp_world_size')} -> {self._dp_world_size})."
            )
        rank_state = json.loads(state_dict[self._rank_id])
        self._epoch = rank_state["epoch"]
        self._microbatch_idx = rank_state["microbatch_idx"]
