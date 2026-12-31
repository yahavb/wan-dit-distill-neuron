"""Exact attention for training on Neuron: matmul + float32 softmax + matmul, with a closed-form chunked backward.

Use instead of ``F.scaled_dot_product_attention`` when training on torch-neuronx: for query lengths that divide by
128 that op runs an NKI flash kernel in reduced precision, even for float32 inputs, and its gradients drift by up to
9% once attention is sharp (https://github.com/aws-neuron/torch-neuronx/issues/1088, repro in checks/sdpa_precision.py). This module is exact and holds at most one
``[B, H, chunk, Lk]`` score tensor at a time, in forward and in backward.

    out = chunked_attention(q, k, v, q_chunk=1024)   # q, k, v: [B, H, L, D]
"""
import torch
from torch import Tensor

class ChunkedAttention(torch.autograd.Function):
    """Non-causal attention over query chunks, written as matmul + float32 softmax + matmul.

    ``F.scaled_dot_product_attention`` on Neuron is exact for some shapes and not for others: with 512 or 1024
    queries its gradients are off by up to 9% once attention is sharp (logit std 30), which compounds over 30
    blocks (checks/sdpa_precision.py). Plain matmuls and a float32 softmax are exact, so both passes use them.

    Forward keeps only ``q``, ``k``, ``v``. Backward recomputes one chunk's probabilities at a time and applies
    the closed-form gradient, so at most one ``[B, H, chunk, Lk]`` score tensor exists at once. The key and value
    gradients are accumulated in float32 over the chunks.
    """

    @staticmethod
    def _probs(q_c: Tensor, k: Tensor) -> Tensor:
        scale = q_c.shape[-1] ** -0.5
        return torch.softmax(torch.matmul(q_c, k.transpose(-1, -2)).float() * scale, dim=-1)

    @staticmethod
    def forward(
        ctx, q: Tensor, k: Tensor, v: Tensor, chunk: int
    ) -> Tensor:  # pyrefly: ignore[bad-override]
        num_queries = q.shape[2]
        outs = [
            torch.matmul(ChunkedAttention._probs(q[:, :, s : s + chunk], k).to(v.dtype), v)
            for s in range(0, num_queries, chunk)
        ]
        ctx.save_for_backward(q, k, v)
        ctx.chunk = chunk
        return torch.cat(outs, dim=2)

    @staticmethod
    def backward(ctx, grad_out: Tensor):  # pyrefly: ignore[bad-override]
        q, k, v = ctx.saved_tensors
        chunk = ctx.chunk
        scale = q.shape[-1] ** -0.5
        num_queries = q.shape[2]
        dk = torch.zeros(k.shape, dtype=torch.float32, device=k.device)
        dv = torch.zeros(v.shape, dtype=torch.float32, device=v.device)
        dqs = []
        for s in range(0, num_queries, chunk):
            q_c = q[:, :, s : s + chunk]
            g_c = grad_out[:, :, s : s + chunk]
            p = ChunkedAttention._probs(q_c, k)
            dv.add_(torch.matmul(p.to(v.dtype).transpose(-1, -2), g_c).float())
            dp = torch.matmul(g_c, v.transpose(-1, -2)).float()
            ds = (p * (dp - (dp * p).sum(-1, keepdim=True)) * scale).to(q.dtype)
            dqs.append(torch.matmul(ds, k))
            dk.add_(torch.matmul(ds.transpose(-1, -2), q_c).float())
        return torch.cat(dqs, dim=2), dk.to(k.dtype), dv.to(v.dtype), None


def chunked_attention(q: Tensor, k: Tensor, v: Tensor, *, q_chunk: int = 1024) -> Tensor:
    """Non-causal attention on ``[B, H, L, D]`` inputs; ``q_chunk <= 0`` means all queries in one chunk."""
    chunk = q_chunk if 0 < q_chunk < q.shape[2] else q.shape[2]
    return ChunkedAttention.apply(q, k, v, chunk)
