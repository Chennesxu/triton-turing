from triton.experimental.gluon.language import _core as ttgl
from triton.experimental.gluon.language._layouts import DotOperandLayout, NVMMADistributedLayout
from triton.language import int4

from ..._core import builtin

__all__ = ["mma_v2", "mma_v2_packed_int4"]


def _relabel_packed_int4(operand, axis, builder):
    packed_layout = operand.type.layout
    layout = DotOperandLayout(packed_layout.operand_index, packed_layout.parent, k_width=8)
    shape = list(operand.type.shape)
    shape[axis] *= 8
    result_type = ttgl.distributed_type(int4, shape, layout)
    handle = builder.create_reinterpret_as_int4(operand.handle, result_type.to_ir(builder), axis)
    return ttgl.tensor(handle, result_type)


def _mma_v2(a, b, acc, semantic, *, packed_int4):
    options = semantic.builder.options
    assert options.backend_name == "cuda" and int(options.arch[2:]) == 75, "Turing MMA requires the CUDA SM75 target"
    assert all(isinstance(x, ttgl.tensor) and isinstance(x.type, ttgl.distributed_type)
               for x in (a, b, acc)), "Turing MMA expects distributed tensors"
    assert a.dtype == b.dtype, "Turing MMA requires matching input dtypes"
    if packed_int4:
        assert a.dtype == ttgl.int32, "Turing INT4 MMA requires packed INT32 inputs"
        k_width = 1
    else:
        assert a.dtype in (ttgl.float16, ttgl.int8), "Turing MMA requires FP16 or signed INT8 inputs"
        k_width = 2 if a.dtype == ttgl.float16 else 4
    if a.dtype == ttgl.float16:
        assert acc.dtype == ttgl.float32, "Turing MMA requires an FP32 accumulator for FP16 inputs"
    else:
        assert acc.dtype == ttgl.int32, "Turing integer MMA requires an INT32 accumulator"

    mma_layout = acc.type.layout
    assert isinstance(mma_layout, NVMMADistributedLayout), "Turing MMA requires an NVMMADistributedLayout"
    assert tuple(mma_layout.version) == (2, 1), "Turing MMA requires MMA layout version 2.1"
    assert mma_layout.rank == 2, "Turing MMA requires a two-dimensional accumulator layout"
    assert tuple(mma_layout.instr_shape) == (16, 8), "Turing MMA requires instruction shape [16, 8]"

    for index, operand in enumerate((a, b)):
        layout = operand.type.layout
        assert isinstance(layout, DotOperandLayout), "Turing MMA inputs require a DotOperandLayout"
        assert layout.parent == mma_layout, "Turing MMA input layouts must share the accumulator's parent layout"
        assert layout.operand_index == index, "Turing MMA requires operand indices 0 (A) and 1 (B)"
        assert layout.k_width == k_width, f"Turing MMA requires k_width={k_width}"

    if packed_int4:
        a = _relabel_packed_int4(a, axis=1, builder=semantic.builder)
        b = _relabel_packed_int4(b, axis=0, builder=semantic.builder)

    handle = semantic.dot(a, b, acc, input_precision="ieee", max_num_imprecise_acc=None, out_dtype=acc.dtype).handle
    return ttgl.tensor(handle, acc.type)


@builtin
def mma_v2(a, b, acc, _semantic=None):
    """Compute a two-dimensional matrix multiply with accumulation on CUDA SM75.

    The accumulator uses an NVMMADistributedLayout with version [2, 1] and
    instruction shape [16, 8]. Both input DotOperandLayouts use that parent.
    FP16 inputs require an FP32 accumulator, k_width=2, and logical K >= 16.
    Signed INT8 inputs require an INT32 accumulator, k_width=4, and logical
    K >= 32. Each native INT8 MMA instruction saturates to the INT32 range.
    """
    return _mma_v2(a, b, acc, _semantic, packed_int4=False)


@builtin
def mma_v2_packed_int4(a, b, acc, _semantic=None):
    """Multiply two packed signed INT4 matrices with INT32 accumulation on CUDA SM75.

    Each INT32 word holds eight signed nibbles, least significant first.
    The packed input shapes are [M, K // 8] for A and [K // 8, N] for B, with
    logical K >= 64. Their DotOperandLayouts use k_width=1 and share the
    accumulator's NVMMADistributedLayout with version [2, 1] and instruction
    shape [16, 8]. The operands are reinterpreted in registers immediately
    before the dot. Each native INT4 MMA saturates to the INT32 range.
    """
    return _mma_v2(a, b, acc, _semantic, packed_int4=True)
