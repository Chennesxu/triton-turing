// RUN: triton-opt %s -split-input-file --tritongpu-accelerate-matmul | FileCheck %s

// The old layout requires 256 FP32 accumulator values per lane.
// CHECK: #ttg.nvidia_mma<{{.*}}warpsPerCTA = [1, 2, 4], instrShape = [1, 16, 8]
// CHECK-LABEL: @wide(
#blocked = #ttg.blocked<{sizePerThread = [1, 1, 1], threadsPerWarp = [1, 2, 16], warpsPerCTA = [1, 8, 1], order = [2, 1, 0]}>
module attributes {"ttg.target" = "cuda:75", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func @wide(
      %a: tensor<1x64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>,
      %b: tensor<1x32x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>,
      %c: tensor<1x64x128xf32, #blocked>) -> tensor<1x64x128xf32, #blocked> {
    %d = tt.dot %a, %b, %c :
        tensor<1x64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> *
        tensor<1x32x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<1x64x128xf32, #blocked>
    tt.return %d : tensor<1x64x128xf32, #blocked>
  }
}

// -----

// Two matrices, four warps per matrix.
// CHECK: #ttg.nvidia_mma<{{.*}}warpsPerCTA = [2, 2, 2], instrShape = [1, 16, 8]
// CHECK-LABEL: @split_batch(
#blocked = #ttg.blocked<{sizePerThread = [1, 1, 1], threadsPerWarp = [1, 2, 16], warpsPerCTA = [1, 8, 1], order = [2, 1, 0]}>
module attributes {"ttg.target" = "cuda:75", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func @split_batch(
      %a: tensor<2x32x64xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>,
      %b: tensor<2x64x32xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>,
      %c: tensor<2x32x32xf32, #blocked>) -> tensor<2x32x32xf32, #blocked> {
    %d = tt.dot %a, %b, %c :
        tensor<2x32x64xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> *
        tensor<2x64x32xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<2x32x32xf32, #blocked>
    tt.return %d : tensor<2x32x32xf32, #blocked>
  }
}

// -----

// One 16-row MMA tile forces all surplus warps along N.
// CHECK: #ttg.nvidia_mma<{{.*}}warpsPerCTA = [2, 1, 4], instrShape = [1, 16, 8]
// CHECK-LABEL: @one_m_tile(
#blocked = #ttg.blocked<{sizePerThread = [1, 1, 1], threadsPerWarp = [1, 2, 16], warpsPerCTA = [1, 8, 1], order = [2, 1, 0]}>
module attributes {"ttg.target" = "cuda:75", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func @one_m_tile(
      %a: tensor<2x16x32xi8, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>,
      %b: tensor<2x32x128xi8, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>,
      %c: tensor<2x16x128xi32, #blocked>) -> tensor<2x16x128xi32, #blocked> {
    %d = tt.dot %a, %b, %c :
        tensor<2x16x32xi8, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> *
        tensor<2x32x128xi8, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<2x16x128xi32, #blocked>
    tt.return %d : tensor<2x16x128xi32, #blocked>
  }
}

// -----

// The four-warp guard keeps the faster batch-only grid for FP16 64x64x32.
// CHECK: #ttg.nvidia_mma<{{.*}}warpsPerCTA = [4, 1, 1], instrShape = [1, 16, 8]
// CHECK-LABEL: @low_pressure(
#blocked = #ttg.blocked<{sizePerThread = [1, 1, 1], threadsPerWarp = [1, 2, 16], warpsPerCTA = [1, 4, 1], order = [2, 1, 0]}>
module attributes {"ttg.target" = "cuda:75", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func @low_pressure(
      %a: tensor<1x64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>,
      %b: tensor<1x32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>,
      %c: tensor<1x64x64xf32, #blocked>) -> tensor<1x64x64xf32, #blocked> {
    %d = tt.dot %a, %b, %c :
        tensor<1x64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> *
        tensor<1x32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<1x64x64xf32, #blocked>
    tt.return %d : tensor<1x64x64xf32, #blocked>
  }
}

// -----

// At four warps the full accumulator still exceeds the register limit.
// CHECK: #ttg.nvidia_mma<{{.*}}warpsPerCTA = [1, 2, 2], instrShape = [1, 16, 8]
// CHECK-LABEL: @high_pressure(
#blocked = #ttg.blocked<{sizePerThread = [1, 1, 1], threadsPerWarp = [1, 2, 16], warpsPerCTA = [1, 4, 1], order = [2, 1, 0]}>
module attributes {"ttg.target" = "cuda:75", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func @high_pressure(
      %a: tensor<1x64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>,
      %b: tensor<1x32x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>,
      %c: tensor<1x64x128xf32, #blocked>) -> tensor<1x64x128xf32, #blocked> {
    %d = tt.dot %a, %b, %c :
        tensor<1x64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> *
        tensor<1x32x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<1x64x128xf32, #blocked>
    tt.return %d : tensor<1x64x128xf32, #blocked>
  }
}

// -----

// Each warp already has its own matrix.
// CHECK: #ttg.nvidia_mma<{{.*}}warpsPerCTA = [8, 1, 1], instrShape = [1, 16, 8]
// CHECK-LABEL: @full_batch(
#blocked = #ttg.blocked<{sizePerThread = [1, 1, 1], threadsPerWarp = [1, 2, 16], warpsPerCTA = [1, 8, 1], order = [2, 1, 0]}>
module attributes {"ttg.target" = "cuda:75", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func @full_batch(
      %a: tensor<8x32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>,
      %b: tensor<8x32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>,
      %c: tensor<8x32x32xf32, #blocked>) -> tensor<8x32x32xf32, #blocked> {
    %d = tt.dot %a, %b, %c :
        tensor<8x32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> *
        tensor<8x32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<8x32x32xf32, #blocked>
    tt.return %d : tensor<8x32x32xf32, #blocked>
  }
}

// -----

// The same wide tile keeps the original SM80 layout.
// CHECK: #ttg.nvidia_mma<{{.*}}warpsPerCTA = [8, 1, 1], instrShape = [1, 16, 8]
// CHECK-LABEL: @ampere(
#blocked = #ttg.blocked<{sizePerThread = [1, 1, 1], threadsPerWarp = [1, 2, 16], warpsPerCTA = [1, 8, 1], order = [2, 1, 0]}>
module attributes {"ttg.target" = "cuda:80", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func @ampere(
      %a: tensor<1x64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>,
      %b: tensor<1x32x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>,
      %c: tensor<1x64x128xf32, #blocked>) -> tensor<1x64x128xf32, #blocked> {
    %d = tt.dot %a, %b, %c :
        tensor<1x64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> *
        tensor<1x32x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<1x64x128xf32, #blocked>
    tt.return %d : tensor<1x64x128xf32, #blocked>
  }
}
