from triton.experimental.gluon.language import _core as ttgl
from triton.experimental.gluon.language._layouts import DotOperandLayout, NVMMADistributedLayout

from ..._core import builtin

__all__ = ["mma_v2"]


@builtin
def mma_v2(a, b, acc, _semantic=None):
    """Compute a two-dimensional matrix multiply with accumulation on CUDA SM75.

    The accumulator uses an NVMMADistributedLayout with version [2, 1] and
    instruction shape [16, 8]. Both input DotOperandLayouts use that parent.
    FP16 inputs require an FP32 accumulator, k_width=2, and logical K >= 16.
    Signed INT8 inputs require an INT32 accumulator, k_width=4, and logical
    K >= 32. Each native INT8 MMA instruction saturates to the INT32 range.
    """
    options = _semantic.builder.options
    assert options.backend_name == "cuda" and int(options.arch[2:]) == 75, "Turing MMA requires the CUDA SM75 target"
    assert all(isinstance(x, ttgl.tensor) and isinstance(x.type, ttgl.distributed_type)
               for x in (a, b, acc)), "Turing MMA expects distributed tensors"
    assert a.dtype == b.dtype, "Turing MMA requires matching input dtypes"
    assert a.dtype in (ttgl.float16, ttgl.int8), "Turing MMA requires FP16 or signed INT8 inputs"
    if a.dtype == ttgl.int8:
        assert acc.dtype == ttgl.int32, "Turing MMA requires an INT32 accumulator for signed INT8 inputs"
        k_width = 4
    else:
        assert acc.dtype == ttgl.float32, "Turing MMA requires an FP32 accumulator for FP16 inputs"
        k_width = 2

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

    handle = _semantic.dot(a, b, acc, input_precision="ieee", max_num_imprecise_acc=None, out_dtype=acc.dtype).handle
    return ttgl.tensor(handle, acc.type)
