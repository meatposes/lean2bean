// T006 latency constants (bench/t005_lat.cc). Each kernel runs one dependent chain of n steps a lane, so its time
ulong __attribute__((overloadable)) intel_get_cycle_counter(void);
// over n is one step's latency. Launch with one work-group unless noted.
kernel void fma_chain(global float* out, uint n, float a, float b, global ulong* cyc) {
  const ulong c0 = intel_get_cycle_counter();
  float x = (float)get_global_id(0) * 1e-7f;
  for (uint i = 0; i < n; ++i) x = fma(x, a, b);
  out[get_global_id(0)] = x;
  if (get_global_id(0) == 0) cyc[0] = intel_get_cycle_counter() - c0;
}
kernel void add_chain(global float* out, uint n, float b) {
  float x = (float)get_global_id(0);
  for (uint i = 0; i < n; ++i) x = x + b;
  out[get_global_id(0)] = x;
}
kernel void rsqrt_chain(global float* out, uint n) {
  float x = 2.0f + (float)get_global_id(0) * 1e-7f;
  for (uint i = 0; i < n; ++i) x = rsqrt(x) + 1.5f;
  out[get_global_id(0)] = x;
}
kernel void exp_chain(global float* out, uint n) {
  float x = (float)get_global_id(0) * 1e-9f;
  for (uint i = 0; i < n; ++i) x = exp(x) * 1e-3f;
  out[get_global_id(0)] = x;
}
__attribute__((intel_reqd_sub_group_size(16)))
kernel void shuffle_chain(global float* out, uint n) {
  float x = (float)get_global_id(0);
  for (uint i = 0; i < n; ++i) x = intel_sub_group_shuffle_xor(x, 1u) + 1.0f;
  out[get_global_id(0)] = x;
}
// a value through SLM and a work-group barrier, n times (a tree level's round trip)
kernel void barrier_chain(global float* out, uint n) {
  local float s[1024];
  const uint l = get_local_id(0), w = get_local_size(0);
  float x = (float)l;
  for (uint i = 0; i < n; ++i) {
    s[l] = x;
    barrier(CLK_LOCAL_MEM_FENCE);
    x = s[(l + 1) % w] + 1.0f;
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  out[get_global_id(0)] = x;
}
// pointer chase: one lane follows next[] n times (each load's address is the previous load's value)
kernel void chase(global const uint* next, global uint* out, uint n, global ulong* cyc) {
  if (get_global_id(0) != 0) return;
  const ulong c0 = intel_get_cycle_counter();
  uint p = 0;
  for (uint i = 0; i < n; ++i) p = next[p];
  out[0] = p;
  cyc[0] = intel_get_cycle_counter() - c0;
}

// keeps the card busy (and its clock up) on the other cores while a chain runs: passes over a 64 MB buffer
kernel void busy(global const uint4* buf, uint n4, uint passes, global uint* sink) {
  uint acc = 0;
  for (uint p = 0; p < passes; ++p)
    for (size_t i = get_global_id(0); i < n4; i += get_global_size(0)) { uint4 v = buf[i]; acc += v.x ^ v.y ^ v.z ^ v.w; }
  if (acc == 0x12345678u) sink[0] = acc;
}

// unrolled forms: 16 dependent operations an iteration, so the loop's own branch is 1/16 of a step
kernel void fma_chain16(global float* out, uint n, float a, float b) {
  float x = (float)get_global_id(0) * 1e-7f;
  for (uint i = 0; i < n; i += 16) {
    #pragma unroll
    for (uint j = 0; j < 16; ++j) x = fma(x, a, b);
  }
  out[get_global_id(0)] = x;
}
__attribute__((intel_reqd_sub_group_size(16)))
kernel void shuffle_chain16(global float* out, uint n) {
  float x = (float)get_global_id(0);
  for (uint i = 0; i < n; i += 16) {
    #pragma unroll
    for (uint j = 0; j < 16; ++j) x = intel_sub_group_shuffle_xor(x, 1u) + 1.0f;
  }
  out[get_global_id(0)] = x;
}
kernel void rsqrt_chain16(global float* out, uint n) {
  float x = 2.0f + (float)get_global_id(0) * 1e-7f;
  for (uint i = 0; i < n; i += 16) {
    #pragma unroll
    for (uint j = 0; j < 16; ++j) x = rsqrt(x) + 1.5f;
  }
  out[get_global_id(0)] = x;
}
