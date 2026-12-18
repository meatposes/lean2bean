// P2P payload inside a VRAM-streaming kernel (as the MoE down mails from inside itself): one kernel a card, both cards
// at once. Work-groups [0, 64) each send S / 64 bytes into the peer's landing (4 B a lane), release, raise a padded
// flag, then spin until the peer's flag of the same index arrives, and record the device clock from their start to
// that arrival. Every other work-group streams a 1 GiB buffer (`passes` times; 0 = no load). Reports the median
// arrival time over the 64 senders and the reps, idle (passes 0) and under load.
// Usage: p2p_fused [reps=7]
#include <sycl/sycl.hpp>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace sycl;
#ifdef __SYCL_DEVICE_ONLY__
extern SYCL_EXTERNAL uint64_t __spirv_ReadClockKHR(int);
static inline uint64_t dclock() { return __spirv_ReadClockKHR(1); }
#else
static inline uint64_t dclock() { return 0; }
#endif
constexpr int NS = 64, WG = 256, FPAD = 64, NSTREAM = 32 * 32;

static event run(queue& q, uint32_t* peer_land, uint32_t* peer_flags, uint32_t* own_flags, const uint32_t* buf,
                 size_t n, int passes, size_t bytes, uint32_t it, uint64_t* out, uint32_t* sink) {
  return q.parallel_for(nd_range<1>((NS + NSTREAM) * WG, WG), [=](nd_item<1> x) {
    const size_t g = x.get_group(0), l = x.get_local_id(0);
    if (g < NS) {
      const uint64_t t0 = dclock();
      const size_t words = bytes / NS / 4;
      uint32_t* dst = peer_land + g * words;
      for (size_t i = l; i < words; i += WG) dst[i] = uint32_t(i) ^ it;
      atomic_fence(memory_order::release, memory_scope::system);
      group_barrier(x.get_group());
      if (l == 0) {
        atomic_ref<uint32_t, memory_order::relaxed, memory_scope::system, access::address_space::global_space> f(peer_flags[g * FPAD]);
        f.store(it);
        atomic_ref<uint32_t, memory_order::relaxed, memory_scope::system, access::address_space::global_space> w(own_flags[g * FPAD]);
        while (w.load() < it) {}
        out[g] = dclock() - t0;
      }
    } else {
      uint32_t acc = 0;
      const size_t gid = (g - NS) * WG + l, gs = size_t(NSTREAM) * WG;
      for (int p = 0; p < passes; ++p)
        for (size_t i = gid * 4; i + 3 < n; i += gs * 4) {
          const vec<uint32_t, 4> v = *reinterpret_cast<const vec<uint32_t, 4>*>(buf + i);
          acc += v.x() ^ v.y() ^ v.z() ^ v.w();
        }
      if (acc == 0x12345678u) sink[0] = acc;
    }
  });
}

int main(int argc, char** argv) {
  const int reps = argc > 1 ? std::atoi(argv[1]) : 7;
  auto gpus = device::get_devices(info::device_type::gpu);
  if (gpus.size() < 2) { std::printf("need 2 GPUs\n"); return 1; }
  device A = gpus[0], B = gpus[1];
  A.ext_oneapi_enable_peer_access(B);
  B.ext_oneapi_enable_peer_access(A);
  context ctx({A, B});
  const property_list pl{property::queue::in_order{}, property::queue::enable_profiling{}};
  queue qa(ctx, A, pl), qb(ctx, B, pl);
  const size_t maxb = 1 << 20, big = size_t(1) << 30;
  auto* land_a = malloc_device<uint32_t>(maxb / 4, qa);
  auto* land_b = malloc_device<uint32_t>(maxb / 4, qb);
  auto* fl_a = malloc_device<uint32_t>(NS * FPAD, qa);
  auto* fl_b = malloc_device<uint32_t>(NS * FPAD, qb);
  auto* buf_a = malloc_device<uint32_t>(big / 4, qa);
  auto* buf_b = malloc_device<uint32_t>(big / 4, qb);
  auto* out_a = malloc_shared<uint64_t>(NS, qa);
  auto* out_b = malloc_shared<uint64_t>(NS, qb);
  auto* sink_a = malloc_device<uint32_t>(16, qa);
  auto* sink_b = malloc_device<uint32_t>(16, qb);
  qa.memset(buf_a, 1, big).wait();
  qb.memset(buf_b, 1, big).wait();
  // the device clock's rate: a timed no-load kernel against its profiled duration
  double ns_per_tick = 0;
  {
    qa.memset(fl_a, 0, NS * FPAD * 4).wait();
    qb.memset(fl_b, 0, NS * FPAD * 4).wait();
    auto ea = run(qa, land_b, fl_b, fl_a, buf_a, big / 4, 2, 4096 * NS, 1, out_a, sink_a);
    auto eb = run(qb, land_a, fl_a, fl_b, buf_b, big / 4, 2, 4096 * NS, 1, out_b, sink_b);
    ea.wait(); eb.wait();
  }
  std::printf("arrival of the peer's payload from the sender's start, card 0, us (median of 64 senders, median rep):\n");
  for (size_t S : {size_t(65536), size_t(131072)})
    for (int passes : {0, 3}) {
      std::vector<double> med;
      double kern_us = 0;
      for (int r = 0; r < reps; ++r) {
        qa.memset(fl_a, 0, NS * FPAD * 4).wait();
        qb.memset(fl_b, 0, NS * FPAD * 4).wait();
        auto ea = run(qa, land_b, fl_b, fl_a, buf_a, big / 4, passes, S, 1, out_a, sink_a);
        auto eb = run(qb, land_a, fl_a, fl_b, buf_b, big / 4, passes, S, 1, out_b, sink_b);
        ea.wait(); eb.wait();
        std::vector<double> v(out_a, out_a + NS);
        std::sort(v.begin(), v.end());
        med.push_back(v[NS / 2]);
        kern_us = (ea.get_profiling_info<info::event_profiling::command_end>() -
                   ea.get_profiling_info<info::event_profiling::command_start>()) * 1e-3;
      }
      std::sort(med.begin(), med.end());
      std::printf("S %7zu  %s  arrival %10.0f ticks  (kernel %.1f us)\n", S, passes ? "under load" : "idle      ",
                  med[reps / 2], kern_us);
    }
  (void)ns_per_tick;
  return 0;
}
