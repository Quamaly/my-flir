// RUN: not triton-shared-opt --triton-to-linalg-incubated %s 2>&1 | FileCheck %s --check-prefix=ERROR
// REQUIRES: flir-incubated

// Two different l2_cache_mode hints on the pointer of one access are rejected
// instead of picking one of them.
// ERROR: conflicting l2_cache_mode annotations
module attributes {hacc.target = #hacc.target<"Ascend910B4">} {
  tt.func public @conflicting_modes(%src: !tt.ptr<f16>, %dst: !tt.ptr<f16>) {
    %range = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %src_splat = tt.splat %src : !tt.ptr<f16> -> tensor<32x!tt.ptr<f16>>
    %src_ptr = tt.addptr %src_splat, %range : tensor<32x!tt.ptr<f16>>, tensor<32xi32>
    annotation.mark %src_ptr {l2_cache_mode = 4 : i32} : tensor<32x!tt.ptr<f16>>
    annotation.mark %src_ptr {l2_cache_mode = 1 : i32} : tensor<32x!tt.ptr<f16>>
    %value = tt.load %src_ptr : tensor<32x!tt.ptr<f16>>
    %dst_splat = tt.splat %dst : !tt.ptr<f16> -> tensor<32x!tt.ptr<f16>>
    %dst_ptr = tt.addptr %dst_splat, %range : tensor<32x!tt.ptr<f16>>, tensor<32xi32>
    tt.store %dst_ptr, %value : tensor<32x!tt.ptr<f16>>
    tt.return
  }
}
