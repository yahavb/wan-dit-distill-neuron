# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

"""Wan2.1-T2V-1.3B fine-tuned with flow matching on Wan2.1-T2V-14B teacher samples, on Trainium.

Distillation by training the student on the teacher's outputs: the data root holds
the 14B teacher's denoised latents and prompt embeddings
(``<run>/p<prompt>_s<seed>/{latents,embeds}.pt``, see
``torchtitan.models.wan21.data``), and the 1.3B student learns Wan's flow-matching
velocity on them (``WanFlowMatchTrainer``). No text encoder or VAE runs. The student
starts from the Diffusers checkpoint and the last step is exported as a Diffusers
``transformer/`` folder that SGLang Diffusion loads in place of the original.

Parallelism: FSDP2 over every rank (one block per FSDP unit), bf16 parameters,
float32 gradient reduction, full activation checkpointing per block. One sample is
21 x 30 x 52 = 32,760 tokens; attention runs ``WAN_ATTN_Q_CHUNK`` queries at a time
and keeps no ``[H, 32760, 32760]`` scores.

Every knob is an environment variable:
    WAN_DATA_ROOT           teacher samples (required)
    WAN_FLAVOR              student flavor, 1.3B or 14B (default 1.3B)
    WAN_BASE_CKPT           Diffusers pipeline root or its transformer/ folder
                            (default ./assets/hf/Wan2.1-T2V-1.3B-Diffusers)
    WAN_STEPS               optimizer steps (default 1000)
    WAN_LR                  AdamW learning rate (default 1e-5)
    WAN_WARMUP_STEPS        linear warmup, then constant (default 10)
    WAN_BATCH_PER_RANK      samples per rank per microbatch (default 1)
    WAN_GRAD_ACCUM          microbatches per step (default 1)
    WAN_SHIFT               timestep shift of the sigma schedule (default 5.0)
    WAN_PROMPT_DROPOUT      probability of the negative prompt (default 0.1)
    WAN_LATENT_SHAPE        latent F,H,W of the samples (default 21,60,104)
    WAN_ATTN_Q_CHUNK        queries per attention call, 0 for one call (default 1024)
    WAN_AC                  1: activation checkpointing per block (default 1)
    WAN_CHECKPOINT_INTERVAL steps between resumable checkpoints (default 100)
    WAN_EXPORT_DIR          Diffusers transformer folder written after the last
                            step (default <dump folder>/diffusers_transformer; empty skips)
    WAN_DUMP_FOLDER         run outputs (default outputs/wan21_flowmatch)
    WAN_VAL_SEEDS           comma-separated teacher seeds held out for the
                            fixed-sigma validation loss (default none: no validation)
    WAN_VAL_TRAIN_SEEDS     comma-separated training seeds also scored with fixed noise
    WAN_TRAIN_SEEDS         train only on these seeds (default all but the held-out ones)
    WAN_PROMPTS             train and score only these prompt indices (default all)
    WAN_REPEAT              times each sample appears per epoch (default 1)
    WAN_VAL_SIGMAS          validation sigmas (default 0.1,0.3,0.5,0.7,0.9)
    WAN_VAL_FREQ            steps between validations (default 50)
    WAN_LOG_FREQ            steps between metric logs (default 1)
    WAN_SEED                data order and dropout seed (default 42)

Run on one trn2 node (64 ranks at LNC 2) with::

    WAN_DATA_ROOT=/data/wan14b_teacher NGPU=64 \\
    MODULE=torchtitan_neuron.recipes.wan21 CONFIG=wan21_t2v_flowmatch ./run_train.sh

and on several nodes with ``NNODES`` and ``RDZV_ENDPOINT`` as well.
"""

import os

from torchtitan.components.optim import (
    AdamW,
    LRSchedulersContainer,
    Optim,
    OptimizersContainer,
)
from torchtitan.config import PrecisionConfig, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import FullActivationRematConfig
from torchtitan.models.wan21 import build_model_config
from torchtitan.models.wan21.data import WanLatentDataLoader
from torchtitan.models.wan21.trainer import WanFlowMatchConfig, WanFlowMatchTrainer
from torchtitan.models.wan21.validator import WanValidator
from torchtitan.observability.metrics import MetricsProcessor

from torchtitan_neuron.checkpoint import NeuronCheckpointManager

__all__ = ["wan21_t2v_flowmatch"]


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def _env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def _env_list(name: str, default: str, cast=int) -> list:
    value = os.environ.get(name, default)
    return [cast(v) for v in value.split(",") if v.strip()]


def wan21_t2v_flowmatch() -> WanFlowMatchTrainer.Config:
    """See the module docstring."""
    data_root = os.environ.get("WAN_DATA_ROOT", "")
    dump_folder = os.environ.get("WAN_DUMP_FOLDER", "outputs/wan21_flowmatch")
    batch_per_rank = _env_int("WAN_BATCH_PER_RANK", 1)
    grad_accum = _env_int("WAN_GRAD_ACCUM", 1)
    val_seeds = _env_list("WAN_VAL_SEEDS", "")
    val_train_seeds = _env_list("WAN_VAL_TRAIN_SEEDS", "")
    prompts = _env_list("WAN_PROMPTS", "")
    latent_shape = tuple(_env_list("WAN_LATENT_SHAPE", "21,60,104"))
    assert len(latent_shape) == 3, "WAN_LATENT_SHAPE is F,H,W"

    parallelism = ParallelismConfig(data_parallel_shard_degree=-1)
    model = build_model_config(
        os.environ.get("WAN_FLAVOR", "1.3B"),
        parallelism=parallelism,
        latent_shape=latent_shape,  # pyrefly: ignore [bad-argument-type]
        q_chunk=_env_int("WAN_ATTN_Q_CHUNK", 1024),
    )
    tokens_per_microbatch = batch_per_rank * model.max_context_length
    # FSDP spans every rank, so the data-parallel degree is the world size.
    dp_degree = _env_int("WORLD_SIZE", 1)
    steps = _env_int("WAN_STEPS", 1000)

    return WanFlowMatchTrainer.Config(
        hf_assets_path=os.environ.get(
            "WAN_BASE_CKPT", "./assets/hf/Wan2.1-T2V-1.3B-Diffusers"
        ),
        dump_folder=dump_folder,
        model=model,
        parallelism=parallelism,
        precision=PrecisionConfig(
            dtype="float32", param_dtype="bfloat16", reduce_dtype="float32"
        ),
        flow=WanFlowMatchConfig(shift=_env_float("WAN_SHIFT", 5.0)),
        dataloader=WanLatentDataLoader.Config(
            data_root=data_root,
            prompt_dropout_prob=_env_float("WAN_PROMPT_DROPOUT", 0.1),
            exclude_seeds=val_seeds,
            include_seeds=_env_list("WAN_TRAIN_SEEDS", ""),
            prompts=prompts,
            repeat=_env_int("WAN_REPEAT", 1),
            seed=_env_int("WAN_SEED", 42),
        ),
        validator=(
            WanValidator.Config(
                data_root=data_root,
                seeds=val_seeds,
                train_seeds=val_train_seeds,
                prompts=prompts,
                sigmas=_env_list("WAN_VAL_SIGMAS", "0.1,0.3,0.5,0.7,0.9", float),
                freq=_env_int("WAN_VAL_FREQ", 50),
            )
            if val_seeds or val_train_seeds
            else None
        ),
        optim=Optim.Config(
            optimizer=OptimizersContainer.Config(
                optimizers=[
                    AdamW.Config(
                        pattern=r".*",
                        lr=_env_float("WAN_LR", 1e-5),
                        betas=(0.9, 0.999),
                        weight_decay=0.0,
                    )
                ]
            ),
            # Linear warmup, then constant: min_lr_factor 1 keeps the decay flat.
            lr_scheduler=LRSchedulersContainer.Config(
                warmup_steps=_env_int("WAN_WARMUP_STEPS", 10), min_lr_factor=1.0
            ),
            max_norm=1.0,
        ),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=tokens_per_microbatch,
            num_tokens_per_train_step=tokens_per_microbatch * dp_degree * grad_accum,
            steps=steps,
            disable_accelerator_graphs=True,
        ),
        activation_remat=(
            FullActivationRematConfig()
            if os.environ.get("WAN_AC", "1") == "1"
            else None
        ),
        checkpointer=NeuronCheckpointManager.Config(
            initial_load_in_hf=True,
            interval=_env_int("WAN_CHECKPOINT_INTERVAL", 100),
            last_save_model_only=True,
            last_save_in_hf=True,
            export_dtype="bfloat16",
            keep_latest_k=2,
        ),
        diffusers_export_dir=os.environ.get(
            "WAN_EXPORT_DIR", os.path.join(dump_folder, "diffusers_transformer")
        ),
        metrics=MetricsProcessor.Config(log_freq=_env_int("WAN_LOG_FREQ", 1)),
    )
