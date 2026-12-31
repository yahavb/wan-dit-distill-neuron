"""F.scaled_dot_product_attention on Neuron vs the exact attention math, float32 inputs, one core.

Run twice: as is, and with TORCH_NEURONX_ENABLE_NKI_SDPA=0. Prints the relative error of the output and the
q/k/v gradients for query lengths that divide by 128 (512, 1024) and one that does not (1560), at soft and
sharp attention (logit standard deviation 1, 10, 30).
"""
# Repro for https://github.com/aws-neuron/torch-neuronx/issues/1088
import os

import torch
import torch.nn.functional as F

dev = torch.device("neuron")
torch.manual_seed(0)
B, H, D, LK = 1, 12, 128, 1560
print("TORCH_NEURONX_ENABLE_NKI_SDPA =", os.environ.get("TORCH_NEURONX_ENABLE_NKI_SDPA", "unset (default on)"), flush=True)


def rel(a, b):
    return float((a - b).norm() / b.norm())


for sharp in (1.0, 10.0, 30.0):
    for lq in (512, 1024, 1560):
        with torch.no_grad():
            q = torch.randn(B, H, lq, D, device=dev) * sharp ** 0.5
            k = torch.randn(B, H, LK, D, device=dev) * sharp ** 0.5
        q.requires_grad_(True)
        k.requires_grad_(True)
        v = torch.randn(B, H, LK, D, device=dev, requires_grad=True)
        go = torch.randn(B, H, lq, D, device=dev)
        o = F.scaled_dot_product_attention(q, k, v)
        gq, gk, gv = torch.autograd.grad(o, (q, k, v), go)
        with torch.no_grad():
            s = D ** -0.5
            p = torch.softmax((q @ k.transpose(-1, -2)) * s, -1)
            dp = go @ v.transpose(-1, -2)
            ds = p * (dp - (dp * p).sum(-1, keepdim=True))
            ref = (p @ v, (ds @ k) * s, (ds.transpose(-1, -2) @ q) * s, p.transpose(-1, -2) @ go)
        errs = [rel(x, r) for x, r in zip((o.detach(), gq, gk, gv), ref)]
        print(f"logit std {sharp:4g}  queries {lq:5d}  keys {LK}  rel error: out {errs[0]:.1e}  dq {errs[1]:.1e}  "
              f"dk {errs[2]:.1e}  dv {errs[3]:.1e}", flush=True)
