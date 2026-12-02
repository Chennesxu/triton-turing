import pytest
import torch

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler.errors import CompilationError
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon._runtime import GluonASTSource
from triton.experimental.gluon.language import nvidia


@gluon.jit
def _turing_matmul(a_ptr, b_ptr, c_ptr, out_ptr, M: gl.constexpr, N: gl.constexpr, K: gl.constexpr,
                   WARPS_M: gl.constexpr, WARPS_N: gl.constexpr, K_WIDTH: gl.constexpr,
                   USE_SHARED: gl.constexpr = False, PACKED_INT4: gl.constexpr = False):
    blocked: gl.constexpr = gl.BlockedLayout([1, 2], [4, 8], [WARPS_M, WARPS_N], [1, 0])
    mma: gl.constexpr = gl.NVMMADistributedLayout([2, 1], [WARPS_M, WARPS_N], [16, 8])
    lhs: gl.constexpr = gl.DotOperandLayout(0, mma, K_WIDTH)
    rhs: gl.constexpr = gl.DotOperandLayout(1, mma, K_WIDTH)

    rows = gl.arange(0, M, layout=gl.SliceLayout(1, blocked))
    cols = gl.arange(0, N, layout=gl.SliceLayout(0, blocked))
    lhs_k = gl.arange(0, K, layout=gl.SliceLayout(0, blocked))
    rhs_k = gl.arange(0, K, layout=gl.SliceLayout(1, blocked))
    out_offsets = rows[:, None] * N + cols[None, :]
    a_block = gl.load(a_ptr + rows[:, None] * K + lhs_k[None, :])
    b_block = gl.load(b_ptr + rhs_k[:, None] * N + cols[None, :])
    if USE_SHARED:
        shared_a: gl.constexpr = gl.SwizzledSharedLayout(8, 1, 1, [1, 0])
        shared_b: gl.constexpr = gl.SwizzledSharedLayout(8, 1, 1, [0, 1])
        a = gl.allocate_shared_memory(a_block.dtype, [M, K], shared_a, a_block).load(lhs)
        b = gl.allocate_shared_memory(b_block.dtype, [K, N], shared_b, b_block).load(rhs)
    else:
        a = gl.convert_layout(a_block, lhs)
        b = gl.convert_layout(b_block, rhs)
    c = gl.convert_layout(gl.load(c_ptr + out_offsets), mma)
    if PACKED_INT4:
        result = nvidia.turing.mma_v2_packed_int4(a, b, c)
    else:
        result = nvidia.turing.mma_v2(a, b, c)
    gl.store(out_ptr + out_offsets, gl.convert_layout(result, blocked))


def _compile_turing_matmul(arch=75, input_type="*fp16", accumulator_type="*fp32", k_width=2, k=16, rhs_type=None,
                           use_shared=False, packed_int4=False):
    signature = {
        "a_ptr": input_type,
        "b_ptr": rhs_type or input_type,
        "c_ptr": accumulator_type,
        "out_ptr": accumulator_type,
    }
    constants = {
        "M": 16,
        "N": 8,
        "K": k,
        "WARPS_M": 1,
        "WARPS_N": 1,
        "K_WIDTH": k_width,
        "USE_SHARED": use_shared,
        "PACKED_INT4": packed_int4,
    }
    source = GluonASTSource(_turing_matmul, signature, constants)
    return triton.compile(source, target=GPUTarget("cuda", arch, 32), options={"num_warps": 1})


def test_turing_mma_emits_sm75_tensor_core_instructions():
    ptx = _compile_turing_matmul().asm["ptx"]
    assert ".target sm_75" in ptx
    assert ptx.count("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32") == 2


@pytest.mark.parametrize("k, instruction_count", [(32, 4), (64, 8)])
def test_turing_mma_emits_signed_int8_tensor_core_instructions(k, instruction_count):
    ptx = _compile_turing_matmul(input_type="*i8", accumulator_type="*i32", k_width=4, k=k).asm["ptx"]
    assert ".target sm_75" in ptx
    assert ptx.count("mma.sync.aligned.m8n8k16.row.col.satfinite.s32.s8.s8.s32") == instruction_count


@pytest.mark.parametrize("use_shared", [False, True])
def test_turing_mma_emits_signed_int4_tensor_core_instructions(use_shared):
    kernel = _compile_turing_matmul(input_type="*i32", accumulator_type="*i32", k_width=1, k=8, use_shared=use_shared,
                                    packed_int4=True)
    ptx = kernel.asm["ptx"]
    ttgir = kernel.asm["ttgir"]
    assert ".target sm_75" in ptx
    assert ptx.count("mma.sync.aligned.m8n8k32.row.col.satfinite.s32.s4.s4.s32") == 4
    assert ttgir.count("tt.reinterpret_as_int4") == 2
    assert all("xi4," not in line for line in ttgir.splitlines() if "!ttg.memdesc<" in line)
    if use_shared:
        assert "ttg.local_alloc" in ttgir
        assert "ttg.local_load" in ttgir


@pytest.mark.parametrize(
    "overrides,diagnostic",
    [
        ({"arch": 80}, "requires the CUDA SM75 target"),
        ({"input_type": "*i8"}, "requires packed INT32 inputs"),
        ({"accumulator_type": "*fp32"}, "requires an INT32 accumulator"),
        ({"k_width": 2}, "requires k_width=1"),
        ({"k": 4}, "K >= 64"),
    ],
)
def test_turing_mma_rejects_invalid_packed_int4_operands(overrides, diagnostic):
    options = dict(input_type="*i32", accumulator_type="*i32", k_width=1, k=8, packed_int4=True)
    options.update(overrides)
    with pytest.raises(CompilationError, match=diagnostic):
        _compile_turing_matmul(**options)


@pytest.mark.parametrize(
    "options,diagnostic",
    [
        ({"arch": 80}, "requires the CUDA SM75 target"),
        ({"input_type": "*bf16"}, "requires FP16 or signed INT8 inputs"),
        pytest.param(
            {"input_type": "*u8", "accumulator_type": "*i32", "k_width": 4, "k": 32},
            "requires FP16 or signed INT8 inputs",
            id="uint8",
        ),
        pytest.param(
            {"input_type": "*i8", "rhs_type": "*u8", "accumulator_type": "*i32", "k_width": 4, "k": 32},
            "requires matching input dtypes",
            id="mixed-signedness",
        ),
        ({"accumulator_type": "*fp16"}, "requires an FP32 accumulator"),
        ({"k_width": 4}, "requires k_width=2"),
        ({"input_type": "*i8", "k_width": 4, "k": 32}, "requires an INT32 accumulator"),
        ({"input_type": "*i8", "accumulator_type": "*i32", "k": 32}, "requires k_width=4"),
        ({"input_type": "*i8", "accumulator_type": "*i32", "k_width": 4}, "K >= 32"),
    ],
)
def test_turing_mma_rejects_unsupported_operands_or_target(options, diagnostic):
    with pytest.raises(CompilationError, match=diagnostic):
        _compile_turing_matmul(**options)


def test_turing_mma_rejects_scalars():

    @gluon.jit
    def kernel(value):
        nvidia.turing.mma_v2(value, value, value)

    source = GluonASTSource(kernel, {"value": "fp16"})
    with pytest.raises(CompilationError, match="expects distributed tensors"):
        triton.compile(source, target=GPUTarget("cuda", 75, 32))


@pytest.fixture
def sm75_device(device):
    if torch.device(device).type != "cuda" or not torch.cuda.is_available():
        pytest.skip("requires a CUDA device")
    if torch.cuda.get_device_capability(device) != (7, 5):
        pytest.skip("requires SM75")
    return device


@pytest.mark.parametrize("m,n,k,warps_m,warps_n", [(16, 8, 16, 1, 1), (64, 32, 32, 2, 2)])
def test_turing_mma_preserves_fp32_accumulator(m, n, k, warps_m, warps_n, sm75_device):
    device = sm75_device
    generator = torch.Generator(device=device).manual_seed(42)
    a = torch.randint(-4, 5, (m, k), generator=generator, device=device).to(torch.float16)
    b = torch.randint(-4, 5, (k, n), generator=generator, device=device).to(torch.float16)
    c = torch.arange(1, m * n + 1, dtype=torch.float32, device=device).reshape(m, n)
    out = torch.empty_like(c)

    _turing_matmul[(1, )](a, b, c, out, m, n, k, warps_m, warps_n, 2, num_warps=warps_m * warps_n)

    expected = (a.double() @ b.double() + c.double()).float()
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.parametrize("m,n,k,warps_m,warps_n,use_shared", [(16, 8, 32, 1, 1, False), (64, 32, 64, 2, 2, True)])
def test_turing_mma_preserves_int32_accumulator(m, n, k, warps_m, warps_n, use_shared, sm75_device):
    generator = torch.Generator().manual_seed(42)
    a = torch.randint(-128, 128, (m, k), dtype=torch.int8, generator=generator)
    b = torch.randint(-128, 128, (k, n), dtype=torch.int8, generator=generator)
    c = torch.randint(-5000, 5001, (m, n), dtype=torch.int32, generator=generator)
    expected = (a.to(torch.int64) @ b.to(torch.int64) + c).to(torch.int32)
    out = torch.empty_like(c, device=sm75_device)

    _turing_matmul[(1, )](a.to(sm75_device), b.to(sm75_device), c.to(sm75_device), out, m, n, k, warps_m, warps_n, 4,
                          USE_SHARED=use_shared, num_warps=warps_m * warps_n)

    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


def test_turing_mma_saturates_each_int8_instruction(sm75_device):
    m, n, k = 16, 8, 32
    limits = torch.iinfo(torch.int32)
    a = torch.ones((m, k), dtype=torch.int8, device=sm75_device)
    a[m // 2:] = -1
    b = torch.full((k, n), 127, dtype=torch.int8, device=sm75_device)
    b[k // 2:] = -127
    c = torch.full((m, n), limits.max - 1, dtype=torch.int32, device=sm75_device)
    c[m // 2:] = limits.min + 1
    out = torch.empty_like(c)

    _turing_matmul[(1, )](a, b, c, out, m, n, k, 1, 1, 4, num_warps=1)

    # The first K16 instruction saturates and the second moves back into range.
    expected = torch.full_like(c, limits.max - 16 * 127)
    expected[m // 2:] = limits.min + 16 * 127
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


def _pack_int4(values, axis):
    nibbles = (values.movedim(axis, -1).to(torch.int64) & 0xF).unflatten(-1, (-1, 8))
    shifts = 4 * torch.arange(8, device=values.device, dtype=torch.int64)
    words = (nibbles << shifts).sum(dim=-1).to(torch.int32)
    return words.movedim(-1, axis).contiguous()


@pytest.mark.parametrize("m,n,k,warps_m,warps_n,use_shared", [(16, 8, 64, 1, 1, False), (64, 32, 128, 2, 2, True)])
def test_turing_mma_packed_int4_preserves_int32_accumulator(m, n, k, warps_m, warps_n, use_shared, sm75_device):
    generator = torch.Generator().manual_seed(42)
    a = torch.randint(-8, 8, (m, k), dtype=torch.int8, generator=generator)
    b = torch.randint(-8, 8, (k, n), dtype=torch.int8, generator=generator)
    c = torch.randint(-5000, 5001, (m, n), dtype=torch.int32, generator=generator)
    expected = (a.to(torch.int64) @ b.to(torch.int64) + c).to(torch.int32)
    a_packed = _pack_int4(a, axis=1).to(sm75_device)
    b_packed = _pack_int4(b, axis=0).to(sm75_device)
    out = torch.empty_like(c, device=sm75_device)

    _turing_matmul[(1, )](a_packed, b_packed, c.to(sm75_device), out, m, n, k // 8, warps_m, warps_n, 1,
                          USE_SHARED=use_shared, PACKED_INT4=True, num_warps=warps_m * warps_n)

    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


def test_turing_mma_saturates_each_int4_instruction(sm75_device):
    m, n, k = 16, 8, 64
    limits = torch.iinfo(torch.int32)
    a = torch.full((m, k), 7, dtype=torch.int8)
    a[m // 2:] = -8
    b = torch.full((k, n), 7, dtype=torch.int8)
    b[k // 2:] = -7
    c = torch.full((m, n), limits.max - 1, dtype=torch.int32, device=sm75_device)
    c[m // 2:] = limits.min + 1
    a_packed = _pack_int4(a, axis=1).to(sm75_device)
    b_packed = _pack_int4(b, axis=0).to(sm75_device)
    out = torch.empty_like(c)

    _turing_matmul[(1, )](a_packed, b_packed, c, out, m, n, k // 8, 1, 1, 1, PACKED_INT4=True, num_warps=1)

    # The first K32 MMA saturates, then the second adds the opposite products.
    expected = torch.full_like(c, limits.max - 32 * 7 * 7)
    expected[m // 2:] = limits.min + 32 * 8 * 7
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
