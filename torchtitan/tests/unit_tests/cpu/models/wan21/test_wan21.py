# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU tests for the Wan2.1 T2V DiT, its Diffusers adapter and the flow-matching step.

The forward parity tests compare with diffusers' ``WanTransformer3DModel`` on a
tiny random configuration, in float32 and in bfloat16 (diffusers loaded with
``torch_dtype=torch.bfloat16``, so its float32-kept modules stay float32), and print
the max abs errors. Run with ``pytest -s`` to see them.
"""

import itertools
import json
import math
import os

import pytest
import torch

diffusers = pytest.importorskip("diffusers")
from diffusers import WanTransformer3DModel  # noqa: E402
from torchtitan.components.loss import combine_loss_metrics  # noqa: E402
from torchtitan.config.parallelism import ParallelismConfig  # noqa: E402
from torchtitan.models.wan21 import build_model_config, WanModel  # noqa: E402
from torchtitan.models.wan21.data import WanLatentDataLoader  # noqa: E402
from torchtitan.models.wan21.layers import chunked_sdpa  # noqa: E402
from torchtitan.models.wan21.state_dict_adapter import (  # noqa: E402
    diffusers_config,
    export_diffusers_transformer,
    WanStateDictAdapter,
)
from torchtitan.models.wan21.trainer import WanFlowMatchLoss  # noqa: E402

_TEXT_DIM = 32
_TEXT_LEN = 512
_LATENT = (3, 8, 12)  # F, H, W -> 3 * 4 * 6 = 72 tokens


def _titan_config(q_chunk: int = 0) -> WanModel.Config:
    return build_model_config(
        "debug",
        parallelism=ParallelismConfig(),
        latent_shape=_LATENT,
        q_chunk=q_chunk,
        text_dim=_TEXT_DIM,
    )


def _diffusers_model(config: WanModel.Config) -> WanTransformer3DModel:
    torch.manual_seed(0)
    kwargs = {
        k: v for k, v in diffusers_config(config).items() if not k.startswith("_")
    }
    kwargs["patch_size"] = tuple(kwargs["patch_size"])
    model = WanTransformer3DModel(**kwargs).eval()
    # Perturb every parameter, so zero-initialized ones are exercised too.
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    return model


def _titan_from(diffusers_model, config: WanModel.Config) -> WanModel:
    model = config.build()
    adapter = WanStateDictAdapter(config, None)
    model.load_state_dict(adapter.from_hf(diffusers_model.state_dict()), strict=True)
    return model.eval()


def _inputs(dtype=torch.float32):
    g = torch.Generator().manual_seed(1)
    x = torch.randn(2, 16, *_LATENT, generator=g).to(dtype)
    t = torch.tensor([937.5, 12.25])
    e = torch.randn(2, _TEXT_LEN, _TEXT_DIM, generator=g).to(dtype)
    return x, t, e


def test_forward_parity_fp32():
    config = _titan_config()
    ref = _diffusers_model(config)
    model = _titan_from(ref, config)
    x, t, e = _inputs()
    with torch.no_grad():
        expected = ref(x, t, e, return_dict=False)[0]
        actual = model(x, t, e)
    err = (actual - expected).abs().max().item()
    print(
        f"\nfp32 forward max abs error vs diffusers: {err:.3e} "
        f"(output max abs {expected.abs().max().item():.3f})"
    )
    assert actual.shape == expected.shape == x.shape
    assert err < 1e-4


def test_forward_parity_bf16(tmp_path):
    config = _titan_config()
    ref32 = _diffusers_model(config)
    ref32.save_pretrained(tmp_path / "ref")
    ref16 = WanTransformer3DModel.from_pretrained(
        tmp_path / "ref", torch_dtype=torch.bfloat16
    ).eval()
    model = _titan_from(ref32, config)
    preserved = {name for name, _ in model.named_preserve_dtype_params()}
    assert "scale_shift_table" in preserved
    assert "condition_embedder.time_embedder.linear_1.weight" in preserved
    assert "blocks.0.norm2.weight" in preserved
    # What FSDP's mixed precision computes in: bf16 except the preserved params.
    for name, p in model.named_parameters():
        if name not in preserved:
            p.data = p.data.to(torch.bfloat16)
    x, t, e = _inputs(torch.bfloat16)
    with torch.no_grad():
        exact = ref32(x.float(), t, e.float(), return_dict=False)[0]
        expected = ref16(x, t, e, return_dict=False)[0].float()
        actual = model(x, t, e).float()
    err = (actual - expected).abs().max().item()
    err_titan = (actual - exact).abs().max().item()
    err_diffusers = (expected - exact).abs().max().item()
    print(
        f"\nbf16 forward max abs error vs diffusers bf16: {err:.3e}; vs fp32 "
        f"reference: titan {err_titan:.3e}, diffusers {err_diffusers:.3e}"
    )
    assert actual.dtype == expected.dtype
    assert err_titan < 2 * err_diffusers + 1e-2


def test_chunked_attention_matches_full():
    torch.manual_seed(0)
    q = torch.randn(2, 50, 3, 16, requires_grad=True)
    k = torch.randn(2, 50, 3, 16, requires_grad=True)
    v = torch.randn(2, 50, 3, 16, requires_grad=True)
    grad = torch.randn(2, 50, 3, 16)
    full = chunked_sdpa(q, k, v, q_chunk=0)
    full_grads = torch.autograd.grad(full, (q, k, v), grad)
    chunked = chunked_sdpa(q, k, v, q_chunk=16)
    chunked_grads = torch.autograd.grad(chunked, (q, k, v), grad)
    errs = [(full - chunked).abs().max().item()] + [
        (a - b).abs().max().item()
        for a, b in zip(full_grads, chunked_grads, strict=True)
    ]
    print(f"\nchunked vs full attention max abs error (out, dq, dk, dv): {errs}")
    assert max(errs) < 1e-5


def test_chunked_model_matches_unchunked():
    ref = _diffusers_model(_titan_config())
    full = _titan_from(ref, _titan_config(q_chunk=0))
    chunked = _titan_from(ref, _titan_config(q_chunk=10))
    x, t, e = _inputs()
    with torch.no_grad():
        err = (full(x, t, e) - chunked(x, t, e)).abs().max().item()
    assert err < 1e-5


def test_adapter_round_trip():
    config = _titan_config()
    ref = _diffusers_model(config)
    adapter = WanStateDictAdapter(config, None)
    hf_sd = ref.state_dict()
    model = config.build()
    model.load_state_dict(adapter.from_hf(hf_sd), strict=True)
    back = adapter.to_hf(model.state_dict())
    assert set(back) == set(hf_sd)
    for key, value in hf_sd.items():
        assert torch.equal(back[key], value), key


def test_export_loads_in_diffusers(tmp_path):
    from safetensors.torch import save_file

    config = _titan_config()
    ref = _diffusers_model(config)
    model = _titan_from(ref, config)
    # A stand-in for the checkpointer's last_save_in_hf export, in bf16.
    hf_export = tmp_path / "exports" / "step-10"
    hf_export.mkdir(parents=True)
    sd = WanStateDictAdapter(config, None).to_hf(model.state_dict())
    save_file(
        {k: v.to(torch.bfloat16).contiguous() for k, v in sd.items()},
        str(hf_export / "model-00001-of-00001.safetensors"),
    )
    out = tmp_path / "transformer"
    names = export_diffusers_transformer(
        str(hf_export), str(out), config, max_shard_bytes=20_000
    )
    assert len([n for n in names if n.endswith(".safetensors")]) > 1
    with open(out / "diffusion_pytorch_model.safetensors.index.json") as f:
        assert set(json.load(f)["weight_map"]) == set(sd)
    loaded = WanTransformer3DModel.from_pretrained(
        out, torch_dtype=torch.bfloat16
    ).eval()
    for key, value in loaded.state_dict().items():
        assert torch.equal(value.to(torch.bfloat16), sd[key].to(torch.bfloat16)), key
    # The export reloads into the trainer through the same adapter.
    adapter = WanStateDictAdapter(config, str(out))
    assert adapter.fqn_to_index_mapping is not None
    assert set(adapter.fqn_to_index_mapping) == set(sd)


def _write_fake_dataset(root, *, prompts=(0, 1, 2), seeds=(0, 1, 2, 3)):
    g = torch.Generator().manual_seed(3)
    negative = torch.randn(1, _TEXT_LEN, _TEXT_DIM, generator=g)
    for p in prompts:
        positive = torch.randn(1, _TEXT_LEN, _TEXT_DIM, generator=g)
        for s in seeds:
            folder = os.path.join(root, "run0", f"p{p}_s{s}")
            os.makedirs(folder)
            torch.save(
                {"latents": torch.randn(1, 16, *_LATENT, generator=g)},
                os.path.join(folder, "latents.pt"),
            )
            torch.save(
                {
                    "prompt_embeds": positive,
                    # Some samples were saved without a negative prompt.
                    "negative_prompt_embeds": negative if s % 2 == 0 else None,
                },
                os.path.join(folder, "embeds.pt"),
            )


def test_dataloader_shards_holds_out_and_resumes(tmp_path):
    _write_fake_dataset(str(tmp_path))
    seq = _titan_config().max_context_length
    kwargs = dict(
        dp_world_size=2, max_context_length=seq, num_tokens_per_microbatch=2 * seq
    )
    config = WanLatentDataLoader.Config(
        data_root=str(tmp_path), exclude_seeds=[3], prompt_dropout_prob=0.5
    )
    loaders = [WanLatentDataLoader(config, dp_rank=r, **kwargs) for r in range(2)]
    assert len(loaders[0].samples) == 9 and loaders[0].prompt_indices == [0, 1, 2]
    batches = [next(iter(loader)) for loader in loaders]
    assert batches[0].labels.shape == (2, 16, *_LATENT)
    assert batches[0].prompt_embeds.shape == (2, _TEXT_LEN, _TEXT_DIM)
    assert not torch.equal(batches[0].labels, batches[1].labels)

    # Resume: a fresh loader with the saved state continues where the first stopped.
    it = iter(loaders[0])
    next(it)
    state = loaders[0].state_dict()
    expected = next(it)
    resumed = WanLatentDataLoader(config, dp_rank=0, **kwargs)
    resumed.load_state_dict(state)
    actual = next(iter(resumed))
    assert torch.equal(actual.labels, expected.labels)
    assert torch.equal(actual.prompt_index, expected.prompt_index)

    # Dropout: about half the rows get the negative prompt and prompt index -1.
    rows = [
        mb.prompt_index
        for mb in itertools.islice(WanLatentDataLoader(config, dp_rank=0, **kwargs), 20)
    ]
    dropped = torch.cat(rows).eq(-1).float().mean().item()
    assert 0.2 < dropped < 0.8


def test_training_steps_finite(tmp_path):
    _write_fake_dataset(str(tmp_path))
    torch.manual_seed(0)
    config = _titan_config(q_chunk=16)
    model = config.build()
    with torch.no_grad():
        model.init_weights()
    seq = config.max_context_length
    loader = WanLatentDataLoader(
        WanLatentDataLoader.Config(data_root=str(tmp_path)),
        dp_world_size=1,
        dp_rank=0,
        max_context_length=seq,
        num_tokens_per_microbatch=2 * seq,
    )
    loss_fn = WanFlowMatchLoss.Config().build()
    loss_fn.prompt_indices = loader.prompt_indices
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=1e-3, betas=(0.9, 0.999), weight_decay=0.0
    )
    losses = []
    for microbatch in itertools.islice(loader, 3):
        inputs, labels, model_kwargs, loss_kwargs = model.preprocess_inputs(
            microbatch.to_input_dict("cpu"),
            parallelism_context=None,  # pyrefly: ignore [bad-argument-type]
            parallelism=ParallelismConfig(),
            shift=5.0,
        )
        assert 0.0 <= float(model_kwargs["timestep"].min()) <= 1000.0
        pred = model(inputs, **model_kwargs)
        loss, metrics = loss_fn(
            pred,
            labels,
            global_loss_token_counts=microbatch.loss_token_counts,
            **loss_kwargs,
        )
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad()
        combined = combine_loss_metrics([metrics])
        counts = sum(float(v) for k, v in combined.items() if k.endswith("_count_mean"))
        assert counts == 2
        assert math.isfinite(loss.item()) and math.isfinite(grad_norm.item())
        losses.append(loss.item())
    print(f"\nflow-matching losses over 3 steps: {losses}")
