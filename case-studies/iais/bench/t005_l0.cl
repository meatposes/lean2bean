// T005 step 3 kernels (bench/t005_l0.cc).
kernel void empty(global uint* x) { }

// A software grid barrier, K times, in one launch of W work-groups (all resident). Lane 0 of each work-group arrives
// on a monotone counter (device-scope acq_rel add), then spins until the counter reaches W * (k + 1); a work-group
// barrier releases the rest. ctr is zeroed before the launch. A spin cap sets fail[0] instead of hanging.
kernel void gridbar(global atomic_uint* ctr, uint K, uint W, global uint* fail) {
  for (uint k = 0; k < K; ++k) {
    if (get_local_id(0) == 0) {
      atomic_fetch_add_explicit(ctr, 1u, memory_order_acq_rel, memory_scope_device);
      const uint target = W * (k + 1);
      uint spins = 0;
      while (atomic_load_explicit(ctr, memory_order_acquire, memory_scope_device) < target) {
        if (++spins > 20000000u) { fail[0] = 1u; break; }
      }
    }
    work_group_barrier(CLK_GLOBAL_MEM_FENCE);
  }
}

// P-022: a bandwidth-bound launch (stand-in for the qkvz gemm: 192 work-groups stream `n4` uint4) and a latency-bound
// one (stand-in for the a||b gemv: 2 work-groups, a dependent ALU chain of `iters` steps a lane).
kernel void stream(global const uint4* buf, uint n4, global uint* sink) {
  uint acc = 0;
  for (size_t i = get_global_id(0); i < n4; i += get_global_size(0)) { uint4 v = buf[i]; acc += v.x ^ v.y ^ v.z ^ v.w; }
  if (acc == 0x12345678u) sink[0] = acc;
}
kernel void chain(global uint* sink, uint iters) {
  uint x = get_global_id(0);
  for (uint i = 0; i < iters; ++i) x = x * 1664525u + 1013904223u;
  if (x == 0x12345678u) sink[1] = x;
}
