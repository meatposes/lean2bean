// P2P payload under VRAM load: both cards exchange S bytes (G work-groups, 4 B a lane, padded flags, as
// bench/p2p_exchange.cpp) while, on a second queue of each card, a read kernel streams a large device buffer (the
// MoE down's regime: reads near the roof). Reports the exchange's send + wait device time idle and under load, and
// the read kernel's bandwidth. Usage: p2p_contend [iters=400] [reps=5]
#include <sycl/sycl.hpp>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace sycl;
constexpr int G = 64, WG = 256, FPAD = 64;

static event send(queue& q, uint32_t* land, uint32_t* flags, size_t bytes, uint32_t it) {
  const size_t per_wg = bytes / G, words = per_wg / 4;
  return q.parallel_for(nd_range<1>(G * WG, WG), [=](nd_item<1> x) {
    const size_t g = x.get_group(0), l = x.get_local_id(0);
    uint32_t* dst = land + g * words;
    for (size_t i = l; i < words; i += WG) dst[i] = uint32_t(i) ^ it;
    atomic_fence(memory_order::release, memory_scope::system);
    group_barrier(x.get_group());
    if (l == 0) {
      atomic_ref<uint32_t, memory_order::relaxed, memory_scope::system, access::address_space::global_space> f(flags[g * FPAD]);
      f.store(it);
    }
  });
}
static event wait_flags(queue& q, uint32_t* flags, uint32_t it) {
  return q.parallel_for(nd_range<1>(G * 16, 16), [=](nd_item<1> x) {
    if (x.get_local_id(0) == 0) {
      atomic_ref<uint32_t, memory_order::relaxed, memory_scope::system, access::address_space::global_space> f(flags[x.get_group(0) * FPAD]);
      while (f.load() < it) {}
    }
  });
}
// streams `n` u32 `passes` times; the sum to `sink` so nothing is elided
static event vram_stream(queue& q, const uint32_t* buf, size_t n, int passes, uint32_t* sink) {
  return q.parallel_for(nd_range<1>(32 * 64 * 256, 256), [=](nd_item<1> x) {
    uint32_t acc = 0;
    const size_t gid = x.get_global_id(0), gs = x.get_global_range(0);
    for (int p = 0; p < passes; ++p)
      for (size_t i = gid * 4; i + 3 < n; i += gs * 4) {
        const vec<uint32_t, 4> v = *reinterpret_cast<const vec<uint32_t, 4>*>(buf + i);
        acc += v.x() ^ v.y() ^ v.z() ^ v.w();
      }
    if (acc == 0x12345678u) sink[0] = acc;
  });
}

int main(int argc, char** argv) {
  const int iters = argc > 1 ? std::atoi(argv[1]) : 400;
  const int reps = argc > 2 ? std::atoi(argv[2]) : 5;
  auto gpus = device::get_devices(info::device_type::gpu);
  if (gpus.size() < 2) { std::printf("need 2 GPUs\n"); return 1; }
  device A = gpus[0], B = gpus[1];
  A.ext_oneapi_enable_peer_access(B);
  B.ext_oneapi_enable_peer_access(A);
  context ctx({A, B});
  const property_list pl{property::queue::in_order{}, property::queue::enable_profiling{}};
  queue qa(ctx, A, pl), qb(ctx, B, pl), la(ctx, A, pl), lb(ctx, B, pl);
  const size_t maxb = 1 << 20, big = size_t(1) << 30;   // 1 GiB a card to stream
  auto* land_on_b = malloc_device<uint32_t>(maxb / 4, qb);
  auto* land_on_a = malloc_device<uint32_t>(maxb / 4, qa);
  auto* flags_on_b = malloc_device<uint32_t>(G * FPAD, qb);
  auto* flags_on_a = malloc_device<uint32_t>(G * FPAD, qa);
  auto* buf_a = malloc_device<uint32_t>(big / 4, qa);
  auto* buf_b = malloc_device<uint32_t>(big / 4, qb);
  auto* sink_a = malloc_device<uint32_t>(16, qa);
  auto* sink_b = malloc_device<uint32_t>(16, qb);
  qa.memset(buf_a, 1, big).wait();
  qb.memset(buf_b, 1, big).wait();
  auto dur = [](event& e) {
    return (e.get_profiling_info<info::event_profiling::command_end>() -
            e.get_profiling_info<info::event_profiling::command_start>()) * 1e-3;
  };
  {  // the stream alone: its bandwidth
    auto e = vram_stream(la, buf_a, big / 4, 4, sink_a); e.wait();
    std::printf("stream alone: %.1f GB/s (4 GiB in %.0f us)\n", 4.0 * big / (dur(e) * 1e3), dur(e));
  }
  std::printf("exchange (send + wait, card 0 device us, median over iterations then reps): idle | under the stream\n");
  for (size_t S : {size_t(65536), size_t(131072)}) {
    for (int loaded = 0; loaded < 2; ++loaded) {
      std::vector<double> per;
      for (int r = 0; r < reps; ++r) {
        qa.memset(flags_on_a, 0, G * FPAD * 4).wait();
        qb.memset(flags_on_b, 0, G * FPAD * 4).wait();
        event sa, sb;
        if (loaded) { sa = vram_stream(la, buf_a, big / 4, 40, sink_a); sb = vram_stream(lb, buf_b, big / 4, 40, sink_b); }
        std::vector<event> es, ew;
        for (uint32_t it = 1; it <= (uint32_t)iters; ++it) {
          es.push_back(send(qa, land_on_b, flags_on_b, S, it));
          send(qb, land_on_a, flags_on_a, S, it);
          ew.push_back(wait_flags(qa, flags_on_a, it));
          wait_flags(qb, flags_on_b, it);
        }
        qa.wait(); qb.wait();
        // only the iterations that ran while the stream did (loaded): starts before the stream's end
        uint64_t s_end = loaded ? sa.get_profiling_info<info::event_profiling::command_end>() : ~0ull;
        std::vector<double> v;
        for (size_t i = 0; i < es.size(); ++i)
          if (ew[i].get_profiling_info<info::event_profiling::command_end>() < s_end) v.push_back(dur(es[i]) + dur(ew[i]));
        if (loaded) { la.wait(); lb.wait(); }
        if (v.empty()) continue;
        std::sort(v.begin(), v.end());
        per.push_back(v[v.size() / 2]);
        if (loaded && r == 0) std::printf("  (S %zu: %zu of %d iterations inside the stream)\n", S, v.size(), iters);
      }
      std::sort(per.begin(), per.end());
      std::printf("S %7zu B  %s: %8.2f us (%.2f GB/s a direction)\n", S, loaded ? "under load" : "idle      ",
                  per.empty() ? -1.0 : per[per.size() / 2], per.empty() ? 0.0 : S / (per[per.size() / 2] * 1e3));
    }
  }
  return 0;
}
