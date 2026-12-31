"""Is the training gradient right on Neuron? A first-order descent check on the real 1.3B.

One teacher sample, fixed noise and fixed noise levels, the same flow-matching loss as training. Compute the loss L0
and the gradient g on a Neuron core, step the weights to w - eta * g, and recompute the loss L1 on the same input.
For a correct gradient and a small eta, the drop L0 - L1 matches eta * |g|^2 (ratio near 1). A wrong gradient gives
a ratio far from 1, or a loss that rises. Run for a few eta, in float32 and in bfloat16, with the attention in
1024-query pieces as in training (the latent is cropped to a few frames so one core holds it).

python descent_check.py --data /data/teacher --base <diffusers dir> [--frames 3]
"""
import argparse
import glob
import os

import torch
from safetensors.torch import load_file

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.wan21 import build_model_config
from torchtitan.models.wan21.data import find_samples, load_sample
from torchtitan.models.wan21.state_dict_adapter import WanStateDictAdapter, resolve_transformer_dir

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--base", required=True)
p.add_argument("--frames", type=int, default=1)
p.add_argument("--seed", type=int, default=23)
p.add_argument("--q-chunk", type=int, default=512)
p.add_argument("--etas", default="1e-1,3e-2,1e-2,3e-3")
p.add_argument("--step-frac", type=float, default=0.01, help="loss change per step for --per-tensor, as a fraction of the loss")
p.add_argument("--bf16-cosine", action="store_true", help="compare the training-precision (bfloat16) gradient with the float32 one")
p.add_argument("--remat-cosine", action="store_true", help="compare the gradient with per-block activation recompute (as training) to the plain one")
p.add_argument("--only", default="", help="regex of tensor names for --per-tensor")
p.add_argument("--per-tensor", action="store_true", help="central difference per weight tensor, step sized to 1%% of the loss")
a = p.parse_args()

dev = torch.device("neuron")
sample = next(s for s in find_samples(a.data) if s.prompt_index == 0 and s.seed == a.seed)
x0, embeds, _ = load_sample(sample)
x0 = x0[:, : a.frames][None].float()
_, _, F, H, W = x0.shape
print(f"sample {sample.path}, latent {tuple(x0.shape)}, {F * H * W // 4} tokens", flush=True)

config = build_model_config("1.3B", parallelism=ParallelismConfig(), latent_shape=(F, H, W), q_chunk=a.q_chunk)
tdir = resolve_transformer_dir(a.base)
hf = {}
for f in sorted(glob.glob(os.path.join(tdir, "*.safetensors"))):
    hf.update(load_file(f))
sd = WanStateDictAdapter(config, None).from_hf(hf)

g = torch.Generator().manual_seed(1234)
cases = []
for sigma in (0.5,):
    noise = torch.randn(x0.shape, generator=g)
    cases.append(((1 - sigma) * x0 + sigma * noise, torch.tensor([sigma * 1000.0]), noise - x0))

def group_of(name: str) -> str:
    for key in ("attn1.to_q", "attn1.to_k", "attn1.to_v", "attn1.to_out", "attn2", "ffn", "norm", "scale_shift_table",
                "condition_embedder", "patch_embedding", "proj_out"):
        if key in name:
            return key
    return "other"


if a.remat_cosine:
    # float32 both; the second model wraps each block as WanModel.parallelize does when activation remat is on.
    import torch_remat as remat
    grads = {}
    for use_remat in (False, True):
        cfg = build_model_config("1.3B", parallelism=ParallelismConfig(), latent_shape=(F, H, W), q_chunk=a.q_chunk)
        m = cfg.build()
        m.load_state_dict(sd, strict=True)
        m = m.to(device=dev, dtype=torch.float32)
        if use_remat:
            for layer_id, block in m.blocks.named_children():
                block.configure_remat_regions([])
                block.forward = remat.checkpoint(region_name=f"blocks.{layer_id}", preserve_rng_state=False)(block.forward)
        e = embeds[None].to(device=dev, dtype=torch.float32)
        total = 0.0
        for x, t, y in cases:
            pred = m(x.to(dev), timestep=t.to(dev), encoder_hidden_states=e)
            total = total + torch.mean((pred.float() - y.to(dev).float()) ** 2)
        total.backward()
        print(f"remat {use_remat} loss {float(total):.6f}", flush=True)
        grads[use_remat] = {n: p_.grad.detach() for n, p_ in m.named_parameters()}  # stays on the Neuron core
        del m
    ga, gb = grads[False], grads[True]
    groups = {"all": list(ga)}
    for n in ga:
        groups.setdefault(group_of(n), []).append(n)
        if n.startswith("blocks."):
            groups.setdefault("block " + n.split(".")[1], []).append(n)
    for gname, names in groups.items():
        dot = sum(float((ga[n] * gb[n]).sum()) for n in names)
        na = sum(float(ga[n].pow(2).sum()) for n in names) ** 0.5
        nb = sum(float(gb[n].pow(2).sum()) for n in names) ** 0.5
        print(f"remat vs plain {gname:20s} cosine {dot / (na * nb + 1e-30):.4f}  norm ratio {nb / (na + 1e-30):.3f}", flush=True)
    raise SystemExit(0)

if a.bf16_cosine:
    # Same input and weights; float32 model vs bfloat16 model (as FSDP's bf16 param policy computes). Per group:
    # cosine of the two gradients and the norm ratio. Training is only as good as this agreement.
    grads = {}
    for dt in (torch.float32, torch.bfloat16):
        cfg = build_model_config("1.3B", parallelism=ParallelismConfig(), latent_shape=(F, H, W), q_chunk=a.q_chunk)
        m = cfg.build()
        m.load_state_dict(sd, strict=True)
        m = m.to(device=dev)
        # Parameters only (buffers such as the rotary tables keep float32); the time embedder stays float32 in training.
        for n_, p_ in m.named_parameters():
            if "time_embedder" not in n_:
                p_.data = p_.data.to(dt)
        e = embeds[None].to(device=dev, dtype=dt)
        m.zero_grad(set_to_none=True)
        total = 0.0
        for x, t, y in cases:
            pred = m(x.to(dev, dt), timestep=t.to(dev), encoder_hidden_states=e)
            total = total + torch.mean((pred.float() - y.to(dev).float()) ** 2)
        total.backward()
        print(f"{dt} loss {float(total):.6f}", flush=True)
        grads[dt] = {n: p_.grad.detach().float() for n, p_ in m.named_parameters()}  # stays on the Neuron core
        del m
    g32, g16 = grads[torch.float32], grads[torch.bfloat16]
    groups = {"all": list(g32)}
    for n in g32:
        groups.setdefault(group_of(n), []).append(n)
        if n.startswith("blocks."):
            groups.setdefault("block " + n.split(".")[1], []).append(n)
    for gname, names in groups.items():
        dot = sum(float((g32[n] * g16[n]).sum()) for n in names)
        n32 = sum(float(g32[n].pow(2).sum()) for n in names) ** 0.5
        n16 = sum(float(g16[n].pow(2).sum()) for n in names) ** 0.5
        print(f"bf16 vs fp32 {gname:20s} cosine {dot / (n32 * n16 + 1e-30):.4f}  norm ratio {n16 / (n32 + 1e-30):.3f}", flush=True)
    raise SystemExit(0)

for q_chunk in (a.q_chunk,):
    cfg = build_model_config("1.3B", parallelism=ParallelismConfig(), latent_shape=(F, H, W), q_chunk=q_chunk)
    model = cfg.build()
    model.load_state_dict(sd, strict=True)
    model = model.to(device=dev, dtype=torch.float32)
    e = embeds[None].to(device=dev, dtype=torch.float32)
    inputs = [(x.to(dev), t.to(dev), y.to(dev)) for x, t, y in cases]

    def loss_fn():
        total = 0.0
        for x, t, y in inputs:
            pred = model(x, timestep=t, encoder_hidden_states=e)
            total = total + torch.mean((pred.float() - y.float()) ** 2)
        return total / len(inputs)

    model.zero_grad(set_to_none=True)
    l0 = loss_fn()
    l0.backward()
    l0 = float(l0)
    params = dict(model.named_parameters())
    groups = {"all": list(params)}
    for n in params:
        groups.setdefault(group_of(n), []).append(n)
    if a.per_tensor:
        with torch.no_grad():
            print(f"loss with grad {l0:.6f}, again without grad {float(loss_fn()):.6f}, again {float(loss_fn()):.6f}", flush=True)
            import re
            for n, prm in params.items():
                if a.only and not re.search(a.only, n):
                    continue
                gsq = float(prm.grad.pow(2).sum())
                if gsq == 0:
                    print(f"tensor {n:55s} zero gradient", flush=True)
                    continue
                eta = a.step_frac * l0 / (2 * gsq)
                prm.sub_(prm.grad, alpha=eta)
                lm = float(loss_fn())
                prm.add_(prm.grad, alpha=2 * eta)
                lp = float(loss_fn())
                prm.sub_(prm.grad, alpha=eta)
                print(f"tensor {n:55s} |g|^2 {gsq:.3e}  ratio {(lm - lp) / (2 * eta * gsq):.3f}", flush=True)
        raise SystemExit(0)
    with torch.no_grad():
        # Central difference along the gradient: (L(w - eta g) - L(w + eta g)) / (2 eta |g|^2) -> 1, error O(eta^2).
        for gname, names in groups.items():
            gsq = sum(float(params[n].grad.pow(2).sum()) for n in names)
            out = []
            for eta in (1.0, 0.3, 0.1):
                for n in names:
                    params[n].sub_(params[n].grad, alpha=eta)
                lm = float(loss_fn())
                for n in names:
                    params[n].add_(params[n].grad, alpha=2 * eta)
                lp = float(loss_fn())
                for n in names:
                    params[n].sub_(params[n].grad, alpha=eta)
                out.append(f"eta {eta:g}: {(lm - lp) / (2 * eta * gsq):.3f}")
            print(f"central q_chunk {q_chunk} {gname:20s} |g|^2 {gsq:.3e}  " + "  ".join(out), flush=True)
    del model
