// RUN: triton-shared-opt --triton-to-linalg-incubated --split-input-file %s | FileCheck %s
// REQUIRES: flir-incubated

// The l2_cache_mode hint of an access is taken from the annotation.mark on its
// pointer (tl.compile_hint) or from the .l2_disable cache modifier, and is
// stamped on the memref ops created for the access.

// tl.compile_hint on the load and store pointers: the mark follows the
// canonicalized pointer and the mode reaches the copy / the store.
// CHECK-LABEL: func.func @annotated_load_store
// CHECK: annotation.mark {{.*}} {l2_cache_mode = 4 : i32}
// CHECK: memref.copy {{.*}} {l2_cache_mode = 4 : i32}
// CHECK: annotation.mark {{.*}} {l2_cache_mode = 0 : i32}
// CHECK: bufferization.materialize_in_destination {{.*}} {l2_cache_mode = 0 : i32}
module attributes {hacc.target = #hacc.target<"Ascend910B4">} {
  tt.func public @annotated_load_store(%src: !tt.ptr<f16>, %dst: !tt.ptr<f16>) {
    %range = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %src_splat = tt.splat %src : !tt.ptr<f16> -> tensor<32x!tt.ptr<f16>>
    %src_ptr = tt.addptr %src_splat, %range : tensor<32x!tt.ptr<f16>>, tensor<32xi32>
    annotation.mark %src_ptr {l2_cache_mode = 4 : i32} : tensor<32x!tt.ptr<f16>>
    %value = tt.load %src_ptr : tensor<32x!tt.ptr<f16>>
    %dst_splat = tt.splat %dst : !tt.ptr<f16> -> tensor<32x!tt.ptr<f16>>
    %dst_ptr = tt.addptr %dst_splat, %range : tensor<32x!tt.ptr<f16>>, tensor<32xi32>
    annotation.mark %dst_ptr {l2_cache_mode = 0 : i32} : tensor<32x!tt.ptr<f16>>
    tt.store %dst_ptr, %value : tensor<32x!tt.ptr<f16>>
    tt.return
  }
}

// -----

// The cache modifier needs no annotation.
// CHECK-LABEL: func.func @cache_modifier_load_store
// CHECK-NOT: annotation.mark
// CHECK: memref.copy {{.*}} {l2_cache_mode = 4 : i32}
// CHECK: bufferization.materialize_in_destination {{.*}} {l2_cache_mode = 4 : i32}
module attributes {hacc.target = #hacc.target<"Ascend910B4">} {
  tt.func public @cache_modifier_load_store(%src: !tt.ptr<f16>, %dst: !tt.ptr<f16>) {
    %range = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %src_splat = tt.splat %src : !tt.ptr<f16> -> tensor<32x!tt.ptr<f16>>
    %src_ptr = tt.addptr %src_splat, %range : tensor<32x!tt.ptr<f16>>, tensor<32xi32>
    %value = tt.load %src_ptr cacheModifier = l2_disable : tensor<32x!tt.ptr<f16>>
    %dst_splat = tt.splat %dst : !tt.ptr<f16> -> tensor<32x!tt.ptr<f16>>
    %dst_ptr = tt.addptr %dst_splat, %range : tensor<32x!tt.ptr<f16>>, tensor<32xi32>
    tt.store %dst_ptr, %value cacheModifier = l2_disable : tensor<32x!tt.ptr<f16>>
    tt.return
  }
}

// -----

// A masked access is clipped to its in-bounds prefix; the mode stays on the
// subview of the hinted side and on the copy / store.
// CHECK-LABEL: func.func @masked_load_store
// CHECK: memref.subview {{.*}} {l2_cache_mode = 4 : i32}
// CHECK: memref.copy {{.*}} {l2_cache_mode = 4 : i32}
// CHECK: memref.subview {{.*}} {l2_cache_mode = 4 : i32}
// CHECK: bufferization.materialize_in_destination {{.*}} {l2_cache_mode = 4 : i32}
module attributes {hacc.target = #hacc.target<"Ascend910B4">} {
  tt.func public @masked_load_store(%src: !tt.ptr<f16>, %dst: !tt.ptr<f16>, %limit: i32) {
    %range = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %limit_splat = tt.splat %limit : i32 -> tensor<32xi32>
    %mask = arith.cmpi slt, %range, %limit_splat : tensor<32xi32>
    %zero = arith.constant dense<0.000000e+00> : tensor<32xf16>
    %src_splat = tt.splat %src : !tt.ptr<f16> -> tensor<32x!tt.ptr<f16>>
    %src_ptr = tt.addptr %src_splat, %range : tensor<32x!tt.ptr<f16>>, tensor<32xi32>
    annotation.mark %src_ptr {l2_cache_mode = 4 : i32} : tensor<32x!tt.ptr<f16>>
    %value = tt.load %src_ptr, %mask, %zero : tensor<32x!tt.ptr<f16>>
    %dst_splat = tt.splat %dst : !tt.ptr<f16> -> tensor<32x!tt.ptr<f16>>
    %dst_ptr = tt.addptr %dst_splat, %range : tensor<32x!tt.ptr<f16>>, tensor<32xi32>
    annotation.mark %dst_ptr {l2_cache_mode = 4 : i32} : tensor<32x!tt.ptr<f16>>
    tt.store %dst_ptr, %value, %mask : tensor<32x!tt.ptr<f16>>
    tt.return
  }
}

// -----

// Without a hint nothing is stamped.
// CHECK-LABEL: func.func @no_hint
// CHECK-NOT: l2_cache_mode
module attributes {hacc.target = #hacc.target<"Ascend910B4">} {
  tt.func public @no_hint(%src: !tt.ptr<f16>, %dst: !tt.ptr<f16>) {
    %range = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %src_splat = tt.splat %src : !tt.ptr<f16> -> tensor<32x!tt.ptr<f16>>
    %src_ptr = tt.addptr %src_splat, %range : tensor<32x!tt.ptr<f16>>, tensor<32xi32>
    %value = tt.load %src_ptr : tensor<32x!tt.ptr<f16>>
    %dst_splat = tt.splat %dst : !tt.ptr<f16> -> tensor<32x!tt.ptr<f16>>
    %dst_ptr = tt.addptr %dst_splat, %range : tensor<32x!tt.ptr<f16>>, tensor<32xi32>
    tt.store %dst_ptr, %value : tensor<32x!tt.ptr<f16>>
    tt.return
  }
}
