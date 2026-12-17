"""
Batched Matrix Multiplication on Turing
======================================

Compute a batch of independent matrix products with a three-dimensional
``tl.dot``. Run ``python python/tutorials/13-turing-batched-matmul.py`` on an SM75
GPU to check the results, inspect the compiler's warp grids and time the kernel.

For A of shape (batch, M, K) and B of shape (batch, K, N), the result has
shape (batch, M, N). Each output matrix uses the matching pair of inputs.
FP16 inputs accumulate in FP32 and round to FP16 on store. Signed INT8 inputs
accumulate in INT32 with saturation at each hardware K=16 step.
"""

import re

import pytest
import torch
import triton
import triton.language as tl


# %%
# Mapping programs to matrices
# ----------------------------
#
# Each program computes the same M/N tile in BLOCK_B consecutive matrices.
# The grid covers the entire batch. The compiler distributes work *inside*
# each program across its warps. We express both input tiles with three
# indices so the batch axis survives even when BLOCK_B is one.


@triton.jit
def _bmm_kernel(A, B, C, batch, M, N, K,
                stride_ab, stride_am, stride_ak, stride_bb, stride_bk, stride_bn,
                BLOCK_B: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    tiles_m = tl.cdiv(M, BLOCK_M)
    tiles_n = tl.cdiv(N, BLOCK_N)
    pid_b = pid // (tiles_m * tiles_n)
    pid_m = (pid // tiles_n) % tiles_m
    pid_n = pid % tiles_n

    b = (pid_b * BLOCK_B + tl.arange(0, BLOCK_B)).to(tl.int64)[:, None, None]
    m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M))[None, :, None]
    n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N))[None, None, :]
    acc_dtype = tl.int32 if A.dtype.element_ty == tl.int8 else tl.float32
    acc = tl.zeros((BLOCK_B, BLOCK_M, BLOCK_N), dtype=acc_dtype)

    for start in range(0, K, BLOCK_K):
        k = start + tl.arange(0, BLOCK_K)
        ak = k[None, None, :]
        bk = k[None, :, None]
        a_ptrs = A + b * stride_ab + m * stride_am + ak * stride_ak
        b_ptrs = B + b * stride_bb + bk * stride_bk + n * stride_bn
        # Zero-fill the last partial K tile on both sides of the dot.
        x = tl.load(a_ptrs, (b < batch) & (m < M) & (ak < K), other=0)
        y = tl.load(b_ptrs, (b < batch) & (bk < K) & (n < N), other=0)
        acc = tl.dot(x, y, acc, out_dtype=acc_dtype)

    tl.store(C + (b * M + m) * N + n, acc, (b < batch) & (m < M) & (n < N))


# %%
# Tuning the program size
# -----------------------
#
# Choose the batch tile, warp count and pipeline depth by timing a small
# set of candidates. Weight strides are part of the key because a transposed
# view of B changes which dimension is contiguous. Triton also keys on dtype.


_tuned_bmm = triton.autotune(
    configs=[
        triton.Config({"BLOCK_B": batches}, num_warps=warps, num_stages=stages)
        for batches, warps, stages in [(1, 4, 1), (1, 4, 3), (1, 8, 3), (2, 8, 1), (2, 8, 3)]
    ],
    key=["batch", "M", "N", "K", "stride_ab", "stride_am", "stride_ak", "stride_bb", "stride_bk", "stride_bn"],
)(_bmm_kernel)


def batched_matmul(a, b):
    """Multiply 3D FP16 or signed INT8 tensors with matching batch sizes."""
    if a.ndim != 3 or b.ndim != 3 or a.shape[0] != b.shape[0] or a.shape[2] != b.shape[1]:
        raise ValueError("expected (batch, M, K) and (batch, K, N)")
    if a.dtype != b.dtype or a.dtype not in (torch.float16, torch.int8):
        raise TypeError("both inputs must be FP16 or both must be INT8")
    if not a.is_cuda or a.device != b.device:
        raise ValueError("both inputs must be on the same CUDA device")

    batch, m, k = a.shape
    n = b.shape[2]
    out_dtype = torch.int32 if a.dtype == torch.int8 else torch.float16
    if not (batch and m and n and k):
        return torch.zeros((batch, m, n), dtype=out_dtype, device=a.device)
    c = torch.empty((batch, m, n), dtype=out_dtype, device=a.device)
    block_m = 32 if m <= 32 else 64
    block_n = min(128, max(32, triton.next_power_of_2(n)))
    block_k = 64 if a.dtype == torch.int8 else 32
    tiles = triton.cdiv(m, block_m) * triton.cdiv(n, block_n)
    grid = lambda meta: (triton.cdiv(batch, meta["BLOCK_B"]) * tiles,)
    with torch.cuda.device(a.device):
        _tuned_bmm[grid](a, b, c, batch, m, n, k, *a.stride(), *b.stride(),
                         BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k)
    return c


# %%
# Reading the warp grid
# ---------------------
#
# With eight warps and two matrices per program, [2, 2, 2] assigns four
# warps to each matrix. They split its rows and columns in half. With eight
# matrices, [8, 1, 1] gives each warp a whole matrix. The compiler estimates
# operand traffic and guards against splitting some smaller workgroups.
# We keep eight warps and vary BLOCK_B. Seven input matrices leave one
# invalid batch index in the final program for both BLOCK_B=2 and BLOCK_B=8.


def show_warp_grids():
    batch = 7
    a = torch.randn((batch, 32, 32), device="cuda", dtype=torch.float16)
    b = torch.randn_like(a)
    expected = torch.bmm(a, b)
    for block_b in (1, 2, 8):
        c = torch.full_like(a, float("nan"))
        compiled = _bmm_kernel[(triton.cdiv(batch, block_b),)](
            a, b, c, batch, 32, 32, 32, *a.stride(), *b.stride(),
            BLOCK_B=block_b, BLOCK_M=32, BLOCK_N=32, BLOCK_K=32, num_warps=8, num_stages=1,
        )
        torch.testing.assert_close(c, expected, atol=0.01, rtol=0.001)
        mma = re.search(r"#ttg\.nvidia_mma<.*?warpsPerCTA = (\[.*?\])", compiled.asm["ttgir"])
        print(f"BLOCK_B={block_b}  warpsPerCTA={mma.group(1) if mma else 'no MMA layout found'}")


# %%
# Checking tails and transposed weights
# -------------------------------------
#
# The batch size and all three matrix dimensions have tails. Small integer
# inputs give an exact reference in FP32 for both paths, including INT8:
# the largest possible absolute sum is 513 * 4 * 4, well below saturation.


def is_turing():
    return torch.version.cuda is not None and torch.cuda.is_available() and torch.cuda.get_device_capability() == (7, 5)


@pytest.mark.skipif(not is_turing(), reason="requires an SM75 GPU")
@pytest.mark.parametrize("dtype", [torch.float16, torch.int8])
@pytest.mark.parametrize("transpose_b", [False, True])
def test_batched_matmul(dtype, transpose_b):
    batch, m, n, k = 5, 65, 129, 513
    a = torch.randint(-4, 5, (batch, m, k), device="cuda", dtype=dtype)
    b = torch.randint(-4, 5, (batch, k, n), device="cuda", dtype=dtype)
    if transpose_b:
        b = b.transpose(1, 2).contiguous().transpose(1, 2)
    result = batched_matmul(a, b)
    expected = torch.bmm(a.float(), b.float()).to(torch.int32 if dtype == torch.int8 else torch.float16)
    torch.testing.assert_close(result, expected, atol=0, rtol=0)


# %%
# Timing the tuned kernel
# -----------------------
#
# Warm up each shape before timing to exclude compilation and autotuning.
# Compare FP16 inputs and outputs with torch.bmm. We report INT8 throughput
# separately since PyTorch's CUDA bmm support for INT8 varies by version.


def benchmark():
    print("dtype     batch    M    N    K    Triton (us)    torch.bmm (us)    TFLOP/s or TOPS")
    for dtype in (torch.float16, torch.int8):
        for batch, m, n, k in [(1024, 32, 32, 512), (1024, 64, 64, 512), (1024, 64, 128, 512),
                               (1024, 128, 64, 512), (127, 65, 129, 513)]:
            a = torch.randint(-4, 5, (batch, m, k), device="cuda", dtype=dtype)
            b = torch.randint(-4, 5, (batch, k, n), device="cuda", dtype=dtype)
            result = batched_matmul(a, b)
            expected = torch.bmm(a.float(), b.float()).to(result.dtype)
            torch.testing.assert_close(result, expected, atol=0, rtol=0)
            ms = triton.testing.do_bench(lambda: batched_matmul(a, b), return_mode="median")
            ref = "-"
            if dtype == torch.float16:
                torch_ms = triton.testing.do_bench(lambda: torch.bmm(a, b), return_mode="median")
                ref = f"{torch_ms * 1000:.1f}"
            rate = 2 * batch * m * n * k / ms * 1e-9
            name = "FP16" if dtype == torch.float16 else "INT8"
            print(f"{name:<8} {batch:6} {m:4} {n:4} {k:4} {ms * 1000:14.1f} {ref:>17} {rate:16.2f}")


if __name__ == "__main__":
    if not is_turing():
        raise SystemExit("Run this tutorial on an NVIDIA Turing GPU (SM75).")
    torch.manual_seed(0)
    for dtype in (torch.float16, torch.int8):
        for transpose_b in (False, True):
            test_batched_matmul(dtype, transpose_b)
    print("FP16 and INT8 checks passed, including tails and transposed weights.")
    show_warp_grids()
    benchmark()
