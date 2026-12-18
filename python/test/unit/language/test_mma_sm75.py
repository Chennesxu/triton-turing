# Correctness guards for the sm75 Tensor Core path.
#
# Both cases below were live defects until 2026-08-04, and neither announced
# itself: one produced wrong numbers with no diagnostic, the other reached
# codegen as an illegal op instead of falling back. They exist because
# upstream deprecated sm75 MMA, so the shared constraint checks
# (supportMMA(), the MMAv2 lowering) only encode what Ampere and later can do
# -- anything Turing lacks has to be re-stated here.
#
# Comparisons are exact where the arithmetic allows it: inputs are small
# integers, fp16 dots accumulate in fp32 against an fp64 reference, int8 dots
# accumulate in int32 against an int64 reference. A clobbered accumulator then
# shows up as an exact mismatch rather than a tolerance blip -- which matters,
# because the batched defect was hidden for a while behind "one element out of
# 8192 is slightly over atol".

import re
import warnings

import pytest
import torch

import triton
import triton.language as tl


def is_cuda():
    return triton.runtime.driver.active.get_current_target().backend == "cuda"


@triton.jit
def batched_dot_kernel(a_ptr, b_ptr, c_ptr,  #
                       stride_ab, stride_am, stride_ak,  #
                       stride_bb, stride_bk, stride_bn,  #
                       stride_cb, stride_cm, stride_cn,  #
                       IS_INT8: tl.constexpr,  #
                       BLOCK_B: tl.constexpr, BLOCK_M: tl.constexpr,
                       BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    offs_b = tl.arange(0, BLOCK_B)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + (offs_b[:, None, None] * stride_ab +
                      offs_m[None, :, None] * stride_am +
                      offs_k[None, None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_b[:, None, None] * stride_bb +
                      offs_k[None, :, None] * stride_bk +
                      offs_n[None, None, :] * stride_bn)
    a = tl.load(a_ptrs)
    b = tl.load(b_ptrs)
    acc = tl.dot(a, b, out_dtype=tl.int32 if IS_INT8 else tl.float32)
    c_ptrs = c_ptr + (offs_b[:, None, None] * stride_cb +
                      offs_m[None, :, None] * stride_cm +
                      offs_n[None, None, :] * stride_cn)
    tl.store(c_ptrs, acc)


@pytest.mark.parametrize("B", [2, 4, 8])
@pytest.mark.parametrize("num_warps", [1, 2, 4, 8])
@pytest.mark.parametrize("dtype", ["float16", "int8"])
def test_batched_dot_more_batches_than_warps(B, num_warps, dtype, device):
    """Every batch element must land in its own accumulator registers.

    A warp covers more than one batch element when B > num_warps. Surplus
    warps can instead split the M/N tile when B < num_warps. The
    Turing MMA helpers used to drop the batch stride when indexing the
    accumulator, sending every element into batch 0's registers; the only
    guard was an assert() that release builds compile away. With num_warps >= B
    the bug is invisible, which is why this parametrization crosses the
    boundary in both directions.
    """
    if not is_cuda():
        pytest.skip("sm75 Tensor Core path is CUDA-only")

    M = N = K = 32
    torch.manual_seed(0)
    if dtype == "int8":
        a = torch.randint(-4, 5, (B, M, K), dtype=torch.int8, device=device)
        b = torch.randint(-4, 5, (B, K, N), dtype=torch.int8, device=device)
        c = torch.empty((B, M, N), dtype=torch.int32, device=device)
        # bmm has no int64 CUDA kernel; the reference is exact either way.
        ref = torch.bmm(a.cpu().to(torch.int64), b.cpu().to(torch.int64)).to(device)
    else:
        a = torch.randint(-4, 5, (B, M, K), device=device).to(torch.float16)
        b = torch.randint(-4, 5, (B, K, N), device=device).to(torch.float16)
        c = torch.empty((B, M, N), dtype=torch.float32, device=device)
        ref = torch.bmm(a.to(torch.float64), b.to(torch.float64))

    batched_dot_kernel[(1, )](
        a, b, c,
        a.stride(0), a.stride(1), a.stride(2),
        b.stride(0), b.stride(1), b.stride(2),
        c.stride(0), c.stride(1), c.stride(2),
        IS_INT8=(dtype == "int8"),
        BLOCK_B=B, BLOCK_M=M, BLOCK_N=N, BLOCK_K=K,
        num_warps=num_warps,
    )
    torch.testing.assert_close(c.to(ref.dtype), ref, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.int8])
def test_batched_dot_split_warps_in_loop(dtype, device):
    """Surplus warps must accumulate the right M/N slice across K tiles."""
    if not is_cuda() or torch.cuda.get_device_capability() != (7, 5):
        pytest.skip("requires SM75")

    @triton.jit
    def kernel(A, B, C, K, IS_INT8: tl.constexpr):
        batch = tl.arange(0, 2)[:, None, None]
        m = tl.arange(0, 32)[None, :, None]
        n = tl.arange(0, 32)[None, None, :]
        acc_dtype = tl.int32 if IS_INT8 else tl.float32
        acc = tl.zeros((2, 32, 32), dtype=acc_dtype)
        for start in range(0, K, 64):
            k = start + tl.arange(0, 64)
            a = tl.load(A + (batch * 32 + m) * K + k[None, None, :])
            b = tl.load(B + (batch * K + k[None, :, None]) * 32 + n)
            acc = tl.dot(a, b, acc, out_dtype=acc_dtype)
        tl.store(C + (batch * 32 + m) * 32 + n, acc)

    torch.manual_seed(0)
    k = 5 * 64
    a = torch.randint(-4, 5, (2, 32, k), device=device).to(dtype)
    b = torch.randint(-4, 5, (2, k, 32), device=device).to(dtype)
    c = torch.empty((2, 32, 32), device=device, dtype=torch.int32 if dtype == torch.int8 else torch.float32)
    compiled = kernel[(1,)](a, b, c, k, dtype == torch.int8, num_warps=8, num_stages=3)
    torch.testing.assert_close(c.float(), torch.bmm(a.float(), b.float()), atol=0, rtol=0)
    assert any("nvidia_mma" in line and "warpsPerCTA = [2, 2, 2]" in line
               for line in compiled.asm["ttgir"].splitlines())


@pytest.mark.parametrize("num_stages", [1, 3])
@pytest.mark.parametrize("dtype", [torch.float16, torch.int8])
def test_batched_dot_swizzle_order(dtype, num_stages, device):
    """Operands whose batch is contiguous in memory still need the batch slowest in shared memory."""
    if not is_cuda() or torch.cuda.get_device_capability() != (7, 5):
        pytest.skip("requires SM75")

    @triton.jit
    def kernel(A, B, C, K, IS_INT8: tl.constexpr):
        batch = tl.arange(0, 2)[:, None, None]
        m = tl.arange(0, 64)[None, :, None]
        n = tl.arange(0, 32)[None, None, :]
        acc_dtype = tl.int32 if IS_INT8 else tl.float32
        acc = tl.zeros((2, 64, 32), dtype=acc_dtype)
        for start in range(0, K, 32):
            k = start + tl.arange(0, 32)
            a = tl.load(A + (m * K + k[None, None, :]) * 2 + batch)
            b = tl.load(B + (k[None, :, None] * 32 + n) * 2 + batch)
            acc = tl.dot(a, b, acc, out_dtype=acc_dtype)
        tl.store(C + (batch * 64 + m) * 32 + n, acc)

    torch.manual_seed(0)
    k = 5 * 32
    a = torch.randint(-4, 5, (2, 64, k), device=device).to(dtype)
    b = torch.randint(-4, 5, (2, k, 32), device=device).to(dtype)
    c = torch.empty((2, 64, 32), device=device, dtype=torch.int32 if dtype == torch.int8 else torch.float32)
    compiled = kernel[(1,)](a.permute(1, 2, 0).contiguous(), b.permute(1, 2, 0).contiguous(), c, k,
                            dtype == torch.int8, num_warps=8, num_stages=num_stages)
    torch.testing.assert_close(c.float(), torch.bmm(a.float(), b.float()), atol=0, rtol=0)
    orders = re.findall(r"#ttg\.swizzled_shared<.*?order = \[(\d), (\d), (\d)\]", compiled.asm["ttgir"])
    assert orders and all(order[2] == "0" for order in orders)


@triton.jit
def square_dot_kernel(a_ptr, b_ptr, c_ptr, BLOCK: tl.constexpr):
    offs_m = tl.arange(0, BLOCK)
    offs_n = tl.arange(0, BLOCK)
    a = tl.load(a_ptr + offs_m[:, None] * BLOCK + offs_n[None, :])
    b = tl.load(b_ptr + offs_m[:, None] * BLOCK + offs_n[None, :])
    tl.store(c_ptr + offs_m[:, None] * BLOCK + offs_n[None, :], tl.dot(a, b))


def test_f32_dot_does_not_use_mma(device):
    """f32 dots must fall back to FMA on Turing.

    supportMMA() only rejects f32 operands when the dot asks for something
    other than TF32 -- and tf32 is tl.dot's default -- so on Ampere these
    become TF32 MMA. Turing has no TF32 tensor core, and its instruction table
    has no FP32_TF32_TF32_FP32 entry, so admitting the layout here produced an
    illegal tt.dot at codegen rather than an FMA fallback.
    """
    if not is_cuda():
        pytest.skip("sm75 Tensor Core path is CUDA-only")
    if torch.cuda.get_device_capability() != (7, 5):
        pytest.skip("Ampere and later legitimately use TF32 MMA here")

    BLOCK = 32
    torch.manual_seed(0)
    a = torch.randint(-4, 5, (BLOCK, BLOCK), device=device).to(torch.float32)
    b = torch.randint(-4, 5, (BLOCK, BLOCK), device=device).to(torch.float32)
    c = torch.empty((BLOCK, BLOCK), dtype=torch.float32, device=device)

    k = square_dot_kernel[(1, )](a, b, c, BLOCK=BLOCK)
    torch.testing.assert_close(c.to(torch.float64),
                               torch.mm(a.to(torch.float64), b.to(torch.float64)),
                               atol=0, rtol=0)
    assert "mma.sync" not in k.asm["ptx"], \
        "Turing has no TF32 tensor core; an f32 dot must lower to FMA"


@pytest.mark.parametrize("dtype, as_f16, expect_warning", [
    ("bfloat16", False, True),
    ("bfloat16", True, False),
    ("float16", False, False),
])
def test_bf16_fma_fallback_warns(dtype, as_f16, expect_warning, device, fresh_triton_cache):
    """A bf16 dot that falls back to FMA must say so.

    Turing has no bf16 MMA, so the dot silently lands on FMA: an order of
    magnitude slower, and ptxas can take minutes on a large tile. MLIR
    diagnostics are off by default, so the backend raises a Python warning
    pointing at sm75_bf16_dot_as_f16. The fresh cache matters: a cache hit
    skips make_ttgir, and with it the warning.
    """
    if not is_cuda():
        pytest.skip("sm75 Tensor Core path is CUDA-only")
    if torch.cuda.get_device_capability() != (7, 5):
        pytest.skip("Ampere and later have bf16 MMA")

    BLOCK = 32
    torch.manual_seed(0)
    a = torch.randint(-4, 5, (BLOCK, BLOCK), device=device).to(getattr(torch, dtype))
    b = torch.randint(-4, 5, (BLOCK, BLOCK), device=device).to(getattr(torch, dtype))
    c = torch.empty((BLOCK, BLOCK), dtype=torch.float32, device=device)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        k = square_dot_kernel[(1, )](a, b, c, BLOCK=BLOCK, sm75_bf16_dot_as_f16=as_f16)
    hits = [w for w in caught if "sm75_bf16_dot_as_f16" in str(w.message)]
    assert bool(hits) == expect_warning, [str(w.message) for w in caught]
    assert ("mma.sync" in k.asm["ptx"]) != expect_warning
    torch.testing.assert_close(c.to(torch.float64),
                               torch.mm(a.to(torch.float64), b.to(torch.float64)),
                               atol=0, rtol=0)
