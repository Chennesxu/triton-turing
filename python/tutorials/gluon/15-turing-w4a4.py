"""
Packed INT4 Matrix Multiplication on Turing
===========================================

This tutorial uses Gluon and NVIDIA Turing (SM75) Tensor Cores to multiply two
signed INT4 matrices and convert the INT32 accumulation to FP16 in the same
kernel. Run it with ``python python/tutorials/gluon/15-turing-w4a4.py``.
"""

import pytest
import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.turing import mma_v2_packed_int4


def is_turing():
    return torch.version.cuda is not None and torch.cuda.is_available() and torch.cuda.get_device_capability() == (7, 5)


# %%
# Quantizing and packing the inputs
# ---------------------------------
# A uses one scale per row and B uses one scale per column. Both pack along K.
# Each int32 word contains eight signed values, least significant nibble first.
# Zero-padding the final word leaves the dot product unchanged.


def quantize_int4(values, axis):
    values = values.float()
    scale = values.abs().amax(dim=axis, keepdim=True).clamp_min(1e-8) / 7.0
    codes = (values / scale).round().clamp(-7, 7).to(torch.int8)
    return codes, scale.squeeze(axis)


def pack_int4(codes, axis):
    codes = codes.movedim(axis, -1)
    codes = torch.nn.functional.pad(codes, (0, -codes.shape[-1] % 8))
    nibbles = (codes.to(torch.int64) & 0xF).unflatten(-1, (-1, 8))
    shifts = 4 * torch.arange(8, dtype=torch.int64, device=codes.device)
    words = (nibbles << shifts).sum(dim=-1).to(torch.int32)
    return words.movedim(-1, axis).contiguous()


# %%
# Packed MMA and the fused epilogue
# ---------------------------------
# The K tile is 64 logical values, stored as 8 words. The layout conversion
# operates on those int32 words. The MMA builtin reinterprets them as int4
# in registers and adds each dot product to the int32 accumulator.


@gluon.jit
def _w4a4_kernel(a, b, a_scale, b_scale, out, m, n, packed_k, BLOCK_M: gl.constexpr, BLOCK_N: gl.constexpr):
    BLOCK_WORDS: gl.constexpr = 8
    blocked: gl.constexpr = gl.BlockedLayout([1, 2], [4, 8], [2, 2], [1, 0])
    mma: gl.constexpr = gl.NVMMADistributedLayout([2, 1], [2, 2], [16, 8])
    lhs: gl.constexpr = gl.DotOperandLayout(0, mma, k_width=1)
    rhs: gl.constexpr = gl.DotOperandLayout(1, mma, k_width=1)

    rows = gl.program_id(0) * BLOCK_M + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, blocked))
    cols = gl.program_id(1) * BLOCK_N + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, blocked))
    lhs_words = gl.arange(0, BLOCK_WORDS, layout=gl.SliceLayout(0, blocked))
    rhs_words = gl.arange(0, BLOCK_WORDS, layout=gl.SliceLayout(1, blocked))
    acc = gl.full((BLOCK_M, BLOCK_N), 0, gl.int32, layout=mma)

    for tile in range(gl.cdiv(packed_k, BLOCK_WORDS)):
        ak = tile * BLOCK_WORDS + lhs_words
        bk = tile * BLOCK_WORDS + rhs_words
        a_words = gl.load(a + rows[:, None] * packed_k + ak[None, :],
                          mask=(rows[:, None] < m) & (ak[None, :] < packed_k), other=0)
        b_words = gl.load(b + bk[:, None] * n + cols[None, :], mask=(bk[:, None] < packed_k) & (cols[None, :] < n),
                          other=0)
        acc = mma_v2_packed_int4(gl.convert_layout(a_words, lhs), gl.convert_layout(b_words, rhs), acc)

    # Scale in FP32 and write only the final FP16 output to global memory.
    sa = gl.load(a_scale + rows, mask=rows < m, other=0.0)
    sb = gl.load(b_scale + cols, mask=cols < n, other=0.0)
    value = gl.convert_layout(acc, blocked).to(gl.float32) * sa[:, None] * sb[None, :]
    gl.store(out + rows[:, None] * n + cols[None, :], value.to(gl.float16),
             mask=(rows[:, None] < m) & (cols[None, :] < n))


def w4a4_matmul(a_packed, b_packed, a_scale, b_scale):
    """Multiply packed CUDA tensors and apply one scale per output row and column."""
    m, packed_k = a_packed.shape
    b_packed_k, n = b_packed.shape
    if packed_k != b_packed_k or a_scale.shape != (m, ) or b_scale.shape != (n, ):
        raise ValueError("Packed K dimensions and per-row/per-column scale shapes must match")
    out = torch.empty((m, n), device=a_packed.device, dtype=torch.float16)
    block_m, block_n = 64, 32
    grid = (triton.cdiv(m, block_m), triton.cdiv(n, block_n))
    _w4a4_kernel[grid](a_packed.contiguous(), b_packed.contiguous(), a_scale.contiguous(), b_scale.contiguous(), out, m,
                       n, packed_k, block_m, block_n, num_warps=4)
    return out


# %%
# Checking the result
# -------------------
# The first reference uses the same quantized inputs and scales to check the
# kernel. Comparing with the original floating-point inputs shows the error
# introduced by symmetric INT4 quantization and the final FP16 rounding.


def check_w4a4(m, n, k):
    generator = torch.Generator().manual_seed(42)
    a = torch.randn((m, k), generator=generator, dtype=torch.float16)
    b = torch.randn((k, n), generator=generator, dtype=torch.float16)
    a[0, :] = 0
    b[:, 0] = 0
    a_codes, a_scale = quantize_int4(a, axis=1)
    b_codes, b_scale = quantize_int4(b, axis=0)
    a_words = pack_int4(a_codes, axis=1).cuda()
    b_words = pack_int4(b_codes, axis=0).cuda()

    out = w4a4_matmul(a_words, b_words, a_scale.cuda(), b_scale.cuda()).cpu()
    acc = a_codes.to(torch.int64) @ b_codes.to(torch.int64)
    expected = (acc.float() * a_scale[:, None] * b_scale[None, :]).half()
    torch.testing.assert_close(out, expected, rtol=0, atol=0)

    original = a.float() @ b.float()
    return ((out.float() - original).norm() / original.norm()).item()


SHAPES = ((64, 32, 64), (129, 65, 71))


@pytest.mark.parametrize("m,n,k", SHAPES)
def test_w4a4(m, n, k):
    if not is_turing():
        pytest.skip("requires a CUDA SM75 GPU")
    check_w4a4(m, n, k)


if __name__ == "__main__":
    if not is_turing():
        raise SystemExit("This tutorial requires a CUDA SM75 GPU.")
    for m, n, k in SHAPES:
        error = check_w4a4(m, n, k)
        print(f"{m} x {n} x {k} matches the quantized reference. Relative error vs floating-point GEMM {error:.4f}")
