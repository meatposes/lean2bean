// T006 window C kernels (bench/t006.cc): the DPAS latency (P-028) and the after-crossing experiment (P-029).

// --- P-028: a chain of dependent bf16 DPAS (the form iais uses: q4_hc.cl:992, gemm_sm.cl:550/572/626) ---
__attribute__((intel_reqd_sub_group_size(16)))
kernel void dpas_chain16(global float* out, uint n, float s) {
  const short8 a = (short8)((short)0x3F80);                                       // bf16 1.0
  const int8 b = (int8)(0x3C003C00 ^ (int)(get_sub_group_local_id() & 1u));       // small bf16s
  float8 acc = (float8)(s);
  for (uint i = 0; i < n; i += 16) {
    __attribute__((opencl_unroll_hint(16)))
    for (uint j = 0; j < 16; ++j) acc = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, acc);
  }
  vstore8(acc, get_global_id(0), out);
}
// four independent accumulators a step: the issue rate (4 DPAS a step)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void dpas_ind4(global float* out, uint n, float s) {
  const short8 a = (short8)((short)0x3F80);
  const int8 b = (int8)(0x3C003C00 ^ (int)(get_sub_group_local_id() & 1u));
  float8 c0 = (float8)(s), c1 = c0 + 1.0f, c2 = c0 + 2.0f, c3 = c0 + 3.0f;
  for (uint i = 0; i < n; i += 16) {
    __attribute__((opencl_unroll_hint(16)))
    for (uint j = 0; j < 16; ++j) {
      c0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, c0);
      c1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, c1);
      c2 = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, c2);
      c3 = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, c3);
    }
  }
  vstore8(c0 + c1 + c2 + c3, get_global_id(0), out);
}
// a DPAS then a dependent fma on its result (the hc_down step: t = mad(a, b, 0); av = fma(t, sv, av))
__attribute__((intel_reqd_sub_group_size(16)))
kernel void dpas_fma16(global float* out, uint n, float s) {
  const short8 a = (short8)((short)0x3F80);
  const int8 b = (int8)(0x3C003C00 ^ (int)(get_sub_group_local_id() & 1u));
  float8 acc = (float8)(s);
  for (uint i = 0; i < n; i += 16) {
    __attribute__((opencl_unroll_hint(16)))
    for (uint j = 0; j < 16; ++j) acc = fma(intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, acc), (float8)(0.5f), (float8)(1.0f));
  }
  vstore8(acc, get_global_id(0), out);
}

// --- P-029: does a kernel that holds or touches a peer card's memory make the NEXT kernel's reads miss L2? ---
// writer: copies the chase permutation src -> x (all lanes, so x's lines are written by this kernel), then by mode:
//   0: nothing more; 1: lane 0 stores one word through `side` (the caller passes a local or a peer pointer);
//   2: a system-scope release fence and a system-scope atomic add on `side` (the wire's pattern, no peer memory).
kernel void writer(global const uint* src, global uint* x, uint words, global uint* side, uint mode, uint it) {
  for (uint i = get_global_id(0); i < words; i += get_global_size(0)) x[i] = src[i];
  if (mode == 1 && get_global_id(0) == 0) side[0] = it;
  if (mode == 2 && get_global_id(0) == 0) {
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_all_svm_devices);
    atomic_fetch_add_explicit((volatile global atomic_uint*)side, 1u, memory_order_relaxed, memory_scope_all_svm_devices);
  }
}
// one lane follows x n hops (each line once: the first touch of every line, as a reader of fresh data)
kernel void chase1(global const uint* x, global uint* out, uint n) {
  if (get_global_id(0) != 0) return;
  uint p = 0;
  for (uint i = 0; i < n; ++i) p = x[p];
  out[0] = p;
}
// streams a big buffer (evicts L2: the VRAM baseline)
kernel void evict(global const uint4* buf, uint n4, global uint* sink) {
  uint acc = 0;
  for (size_t i = get_global_id(0); i < n4; i += get_global_size(0)) { uint4 v = buf[i]; acc += v.x ^ v.y ^ v.z ^ v.w; }
  if (acc == 0x12345678u) sink[0] = acc;
}
kernel void touch(global uint* side, uint it) { if (get_global_id(0) == 0) side[0] = it; }

// --- P-031: the real crossing (finish_mail's pattern) before a short combine-like reader, two cards at once ---
#define SYSA(p) ((volatile global atomic_uint*)(p))
// each lane: its word to the peer's box (mode & 1), then waits for the peer's word in its own box (mode & 2), then
// writes its column of y (bf16, the combine's input). `it` marks this repetition's words.
kernel void cross(global uint* peer_box, global uint* box, global ushort* y, uint mode, uint it, uint spin_limit,
                  global uint* fail) {
  const size_t g = get_global_id(0);
  uint v = it;
  if (mode & 1u) atomic_store_explicit(SYSA(peer_box + g), it, memory_order_relaxed, memory_scope_all_svm_devices);
  if (mode & 2u) {
    uint n = 0;
    while ((v = atomic_load_explicit(SYSA(box + g), memory_order_relaxed, memory_scope_all_svm_devices)) != it)
      if (++n > spin_limit) { fail[0] = 1u; break; }
  }
  for (uint k = 0; k < 4; ++k) y[g + (size_t)k * get_global_size(0)] = (ushort)(0x3F80u + ((v + k) & 7u));
}
// the combine's shape: 32 groups of 256 (4 a row, 8 rows), 8 bf16 a lane, a sum of squares, a work-group sum, rsqrt
kernel void mini_combine(global const ushort* y, global ushort* o) {
  const uint lid = get_local_id(0);
  const size_t base = (size_t)get_group_id(0) * 2048;
  float h[8], acc = 0.0f;
  for (uint j = 0; j < 8; ++j) { h[j] = as_float((uint)y[base + j * 256 + lid] << 16); acc = fma(h[j], h[j], acc); }
  const float t = work_group_reduce_add(acc);
  const float rs = rsqrt(t / 2048.0f + 1e-6f);
  for (uint j = 0; j < 8; ++j) o[base + j * 256 + lid] = (ushort)(as_uint(h[j] * rs) >> 16);
}
// streams words into a buffer (a peer's, for the incoming-traffic case)
kernel void push(global uint* dst, uint words, uint it) {
  for (uint i = get_global_id(0); i < words; i += get_global_size(0)) dst[i] = i ^ it;
}
