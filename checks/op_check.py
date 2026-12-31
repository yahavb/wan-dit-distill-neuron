"""Check the backward of each op in Wan's output head on Neuron against its closed-form gradient, at the real sizes.

The output head is: shift, scale = (table + temb).chunk(2); y = layer_norm(x) * (1 + scale) + shift; out = proj(y).
The descent check found proj_out's gradient exact and everything before it wrong, so each op here is tested alone.
All on a Neuron core; the closed form uses only elementwise ops and sums.

python op_check.py
"""
import torch
import torch.nn.functional as F

dev = torch.device("neuron")
torch.manual_seed(0)
B, L, D, eps = 1, 1560, 1536, 1e-6


def rel(a, b):
    a, b = a.float().cpu(), b.float().cpu()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def report(name, auto, manual):
    print(f"{name:45s} relative error {rel(auto, manual):.3e}  |auto|/|manual| {float(auto.norm() / manual.norm()):.4f}",
          flush=True)


x = torch.randn(B, L, D, device=dev, requires_grad=True)
gy = torch.randn(B, L, D, device=dev)

# 1. layer_norm without affine, as WanFP32LayerNorm with elementwise_affine=False.
y = F.layer_norm(x, (D,), None, None, eps)
(gx,) = torch.autograd.grad(y, x, gy)
with torch.no_grad():
    mu = x.mean(-1, keepdim=True)
    var = ((x - mu) ** 2).mean(-1, keepdim=True)
    rstd = 1 / torch.sqrt(var + eps)
    xhat = (x - mu) * rstd
    manual = rstd * (gy - gy.mean(-1, keepdim=True) - xhat * (gy * xhat).mean(-1, keepdim=True))
report("layer_norm d/dx", gx, manual)
report("layer_norm forward", y.detach(), xhat)

# 2. broadcast multiply over L: y = a * (1 + s), s [B, 1, D].
a = torch.randn(B, L, D, device=dev, requires_grad=True)
s = (0.1 * torch.randn(B, 1, D, device=dev)).requires_grad_(True)
y = a * (1 + s)
ga, gs = torch.autograd.grad(y, (a, s), gy)
report("broadcast mul d/da", ga, (gy * (1 + s)).detach())
report("broadcast mul d/ds (sum over L)", gs, (gy * a).sum(1, keepdim=True).detach())

# 3. broadcast add: y = a + t, t [B, 1, D].
t = torch.randn(B, 1, D, device=dev, requires_grad=True)
y = a + t
(gt,) = torch.autograd.grad(y, t, gy)
report("broadcast add d/dt (sum over L)", gt, gy.sum(1, keepdim=True))

# 4. chunk of (table [1, 2, D] + temb [B, 1, D]) into shift and scale.
table = torch.randn(1, 2, D, device=dev, requires_grad=True)
temb = torch.randn(B, D, device=dev, requires_grad=True)
shift, scale = (table + temb.unsqueeze(1)).chunk(2, dim=1)
g_shift, g_scale = torch.randn(B, 1, D, device=dev), torch.randn(B, 1, D, device=dev)
gtab, gtemb = torch.autograd.grad((shift, scale), (table, temb), (g_shift, g_scale))
report("chunk d/dtable", gtab, torch.cat([g_shift, g_scale], 1).sum(0, keepdim=True))
report("chunk d/dtemb", gtemb, (g_shift + g_scale)[:, 0])

# 5. the whole head, as in the model (float32 norm output, then the modulation).
x2 = torch.randn(B, L, D, device=dev, requires_grad=True)
table2 = (0.02 * torch.randn(1, 2, D, device=dev)).requires_grad_(True)
temb2 = torch.randn(B, D, device=dev)
shift, scale = (table2 + temb2.unsqueeze(1)).chunk(2, dim=1)
y = F.layer_norm(x2.float(), (D,), None, None, eps) * (1 + scale) + shift
gx2, gtab2 = torch.autograd.grad(y, (x2, table2), gy)
with torch.no_grad():
    mu = x2.mean(-1, keepdim=True)
    rstd = 1 / torch.sqrt(((x2 - mu) ** 2).mean(-1, keepdim=True) + eps)
    xhat = (x2 - mu) * rstd
    gn = gy * (1 + scale)
    manual_x = rstd * (gn - gn.mean(-1, keepdim=True) - xhat * (gn * xhat).mean(-1, keepdim=True))
    manual_tab = torch.cat([gy.sum(1, keepdim=True), (gy * xhat).sum(1, keepdim=True)], 1)
report("head d/dx", gx2, manual_x)
report("head d/dtable", gtab2, manual_tab)

# 6. linear backward to its input and weight, at the model's sizes (proj_out 1536->64, attention 1536->1536, ffn).
for din, dout in ((1536, 64), (1536, 1536), (1536, 8960), (8960, 1536)):
    xi = torch.randn(B, L, din, device=dev, requires_grad=True)
    w = (torch.randn(dout, din, device=dev) / din ** 0.5).requires_grad_(True)
    bb = torch.randn(dout, device=dev, requires_grad=True)
    go = torch.randn(B, L, dout, device=dev)
    yo = F.linear(xi, w, bb)
    gxi, gw, gb = torch.autograd.grad(yo, (xi, w, bb), go)
    with torch.no_grad():
        # Closed forms via forward-pass matmuls, plus an elementwise-sum check of one input row that uses no matmul.
        mx = go @ w
        mw = go.reshape(-1, dout).t() @ xi.reshape(-1, din)
        row = (go[0, 7][:, None] * w).sum(0)
    report(f"linear {din}->{dout} d/dx", gxi, mx)
    report(f"linear {din}->{dout} d/dx row 7, no matmul", gxi[0, 7], row)
    report(f"linear {din}->{dout} d/dw", gw, mw)
    report(f"linear {din}->{dout} d/db", gb, go.sum((0, 1)))

# 7. the model's unpatchify permute after proj_out.
Fp, Hp, Wp = 1, 30, 52
xi = torch.randn(B, Fp * Hp * Wp, 64, device=dev, requires_grad=True)
yo = xi.reshape(B, Fp, Hp, Wp, 1, 2, 2, 16).permute(0, 7, 1, 4, 2, 5, 3, 6).reshape(B, 16, Fp, Hp * 2, Wp * 2)
go = torch.randn_like(yo)
(gxi,) = torch.autograd.grad(yo, xi, go)
manual = go.reshape(B, 16, Fp, 1, Hp, 2, Wp, 2).permute(0, 2, 4, 6, 3, 5, 7, 1).reshape(B, Fp * Hp * Wp, 64)
report("unpatchify permute d/dx", gxi, manual)

# 8. attention backward (F.scaled_dot_product_attention on Neuron) against the closed form, self- and cross-attention.
Hh, Kd = 12, 128
for lq, lk in ((512, 1560), (1560, 1560), (512, 512)):
    q = torch.randn(B, Hh, lq, Kd, device=dev, requires_grad=True)
    k = torch.randn(B, Hh, lk, Kd, device=dev, requires_grad=True)
    v = torch.randn(B, Hh, lk, Kd, device=dev, requires_grad=True)
    go = torch.randn(B, Hh, lq, Kd, device=dev)
    o = F.scaled_dot_product_attention(q, k, v)
    gq, gk, gv = torch.autograd.grad(o, (q, k, v), go)
    with torch.no_grad():
        sc = Kd ** -0.5
        P = torch.softmax((q @ k.transpose(-1, -2)) * sc, -1)
        mo = P @ v
        dP = go @ v.transpose(-1, -2)
        dS = P * (dP - (dP * P).sum(-1, keepdim=True))
        mq, mk, mv = (dS @ k) * sc, (dS.transpose(-1, -2) @ q) * sc, P.transpose(-1, -2) @ go
    report(f"sdpa {lq}x{lk} forward", o.detach(), mo)
    report(f"sdpa {lq}x{lk} d/dq", gq, mq)
    report(f"sdpa {lq}x{lk} d/dk", gk, mk)
    report(f"sdpa {lq}x{lk} d/dv", gv, mv)

# 9. layer_norm backward on inputs shaped like a DiT residual stream: a few channels far larger than the rest.
for name, make in (("mean offset 100", lambda z: z + 100.0),
                   ("3 channels at 3000", lambda z: z.index_fill(-1, torch.tensor([5, 77, 901], device=dev), 3000.0)),
                   ("3 channels at 3000 plus noise", lambda z: z + torch.zeros_like(z).index_fill(-1, torch.tensor([5, 77, 901], device=dev), 3000.0))):
    with torch.no_grad():
        xs = make(torch.randn(B, L, D, device=dev))
    xs.requires_grad_(True)
    ys = F.layer_norm(xs, (D,), None, None, eps)
    (gxs,) = torch.autograd.grad(ys, xs, gy)
    with torch.no_grad():
        mu = xs.mean(-1, keepdim=True)
        rstd = 1 / torch.sqrt(((xs - mu) ** 2).mean(-1, keepdim=True) + eps)
        xhat = (xs - mu) * rstd
        manual = rstd * (gy - gy.mean(-1, keepdim=True) - xhat * (gy * xhat).mean(-1, keepdim=True))
    report(f"layer_norm d/dx, {name}", gxs, manual)
    report(f"layer_norm forward, {name}", ys.detach(), xhat)

# 10. attention backward with sharp attention (logits with std 10 and 30, as trained q/k norms give), chunked as in training.
for sharp in (10.0, 30.0):
    for lq, lk in ((512, 1560), (1560, 1560)):
        with torch.no_grad():
            q = torch.randn(B, Hh, lq, Kd, device=dev) * sharp ** 0.5
            k = torch.randn(B, Hh, lk, Kd, device=dev) * sharp ** 0.5
        q.requires_grad_(True); k.requires_grad_(True)
        v = torch.randn(B, Hh, lk, Kd, device=dev, requires_grad=True)
        go = torch.randn(B, Hh, lq, Kd, device=dev)
        o = F.scaled_dot_product_attention(q, k, v)
        gq, gk, gv = torch.autograd.grad(o, (q, k, v), go)
        with torch.no_grad():
            sc = Kd ** -0.5
            P = torch.softmax((q @ k.transpose(-1, -2)) * sc, -1)
            mo = P @ v
            dP = go @ v.transpose(-1, -2)
            dS = P * (dP - (dP * P).sum(-1, keepdim=True))
            mq, mk, mv = (dS @ k) * sc, (dS.transpose(-1, -2) @ q) * sc, P.transpose(-1, -2) @ go
        report(f"sharp {sharp:g} sdpa {lq}x{lk} forward", o.detach(), mo)
        report(f"sharp {sharp:g} sdpa {lq}x{lk} d/dq", gq, mq)
        report(f"sharp {sharp:g} sdpa {lq}x{lk} d/dk", gk, mk)
        report(f"sharp {sharp:g} sdpa {lq}x{lk} d/dv", gv, mv)
