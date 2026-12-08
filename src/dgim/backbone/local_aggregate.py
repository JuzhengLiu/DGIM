"""Fused 3×3 LSNet spatial aggregation; each channel uses kernel c % groups.

The kernels process an NCHW spatial tile directly. The largest saved tensors
are the input feature map and its grouped kernels, with no unfold workspace.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _apply_kernel(X, WEIGHT, OUT, N: tl.constexpr, C: tl.constexpr, G: tl.constexpr,
                  H: tl.constexpr, W: tl.constexpr, TRANSPOSE: tl.constexpr, TILE: tl.constexpr):
    p = tl.program_id(0) * TILE + tl.arange(0, TILE)
    valid = p < N * C * H * W
    xy = p % (H * W)
    y, x = xy // W, xy % W
    plane = p // (H * W)
    n, c = plane // C, plane % C
    wg = n * G + c % G
    result = tl.full((TILE,), 0, tl.float32)
    for k in tl.static_range(9):
        if TRANSPOSE:
            yy, xx = y + 1 - k // 3, x + 1 - k % 3
        else:
            yy, xx = y - 1 + k // 3, x - 1 + k % 3
        inside = valid & (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
        neighbor = yy * W + xx
        sample = tl.load(X + plane * H * W + neighbor, mask=inside, other=0).to(tl.float32)
        if TRANSPOSE:
            weight = tl.load(WEIGHT + (wg * 9 + k) * H * W + neighbor, mask=inside, other=0)
        else:
            weight = tl.load(WEIGHT + (wg * 9 + k) * H * W + xy, mask=valid, other=0)
        result += sample * weight.to(tl.float32)
    tl.store(OUT+p, result, mask=valid)


@triton.jit
def _kernel_gradient(X, DY, DW, N: tl.constexpr, C: tl.constexpr, G: tl.constexpr,
                     H: tl.constexpr, W: tl.constexpr, TILE: tl.constexpr):
    p = tl.program_id(0) * TILE + tl.arange(0, TILE)
    valid = p < N * G * 9 * H * W
    xy = p % (H * W)
    plane = p // (H * W)
    k, g, n = plane % 9, (plane // 9) % G, plane // (9 * G)
    yy, xx = xy // W + k // 3 - 1, xy % W + k % 3 - 1
    inside = valid & (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
    result = tl.full((TILE,), 0, tl.float32)
    # Each gradient element is written once by reducing its eight shared channels.
    for s in tl.static_range(C // G):
        base = (n * C + s * G + g) * H * W
        v = tl.load(X+base+yy*W+xx, mask=inside, other=0).to(tl.float32)
        dy = tl.load(DY+base+xy, mask=valid, other=0).to(tl.float32)
        result += v * dy
    tl.store(DW+p, result, mask=valid)


class _LocalAggregate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        x, weight = x.contiguous(), weight.contiguous()
        n, c, h, w = x.shape
        out = torch.empty_like(x)
        with torch.cuda.device(x.device):
            _apply_kernel[(triton.cdiv(x.numel(), 256),)](
                x, weight, out, n, c, weight.shape[1], h, w, False, 256)
        ctx.save_for_backward(x, weight)
        return out

    @staticmethod
    def backward(ctx, dy):
        x, weight = ctx.saved_tensors
        n, c, h, w = x.shape
        g = weight.shape[1]
        dy = dy.contiguous()
        dx = dw = None
        with torch.cuda.device(x.device):
            if ctx.needs_input_grad[0]:
                dx = torch.empty_like(x)
                _apply_kernel[(triton.cdiv(dx.numel(), 256),)](dy, weight, dx, n, c, g, h, w, True, 256)
            if ctx.needs_input_grad[1]:
                dw = torch.empty_like(weight)
                _kernel_gradient[(triton.cdiv(dw.numel(), 256),)](x, dy, dw, n, c, g, h, w, 256)
        return dx, dw


local_aggregate = _LocalAggregate.apply
