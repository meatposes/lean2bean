// T005 step 3, P-020 (A-022): does data a kernel stores to the peer reach the peer while that kernel still runs, if
// the kernel then waits for the peer? Two cards at once, 64 sender work-groups a card (as out_proj's 64 tiles), each
// its S / 64 bytes into the peer's landing (4 B a lane), a system release fence, a barrier, a padded flag in the peer's
// memory (the wire's order: data, fence, flag).
//   fused: the same work-group then spins on its own flag from the peer (send and wait in ONE kernel: out_proj + tp_sum
//          merged; the finish_mail pattern).
//   split: the kernel ends after the flag; a second kernel of 64 work-groups spins on the flags (today: out_proj sends,
//          tp_sum waits).
// Time from the send's start to the last waiter's release = fused: the kernel's duration; split: second kernel's end -
// first kernel's start (event profiling, one in-order queue a card). A spin cap marks a run invalid instead of hanging.
// Usage: t005_p2p [reps=21]
#include <sycl/sycl.hpp>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace sycl;
constexpr int NS = 64, WG = 256, FPAD = 64;
using aref = atomic_ref<uint32_t, memory_order::relaxed, memory_scope::system, access::address_space::global_space>;

static event send(queue& q, uint32_t* peer_land, uint32_t* peer_flags, uint32_t* own_flags, size_t bytes, uint32_t it,
                  bool wait, uint32_t* fail) {
  return q.parallel_for(nd_range<1>(NS * WG, WG), [=](nd_item<1> x) {
    const size_t g = x.get_group(0), l = x.get_local_id(0);
    const size_t words = bytes / NS / 4;
    uint32_t* dst = peer_land + g * words;
    for (size_t i = l; i < words; i += WG) dst[i] = uint32_t(i) ^ it;
    atomic_fence(memory_order::release, memory_scope::system);
    group_barrier(x.get_group());
    if (l == 0) {
      aref(peer_flags[g * FPAD]).store(it);
      if (wait) {
        aref w(own_flags[g * FPAD]);
        uint32_t n = 0;
        while (w.load() < it) if (++n > 50000000u) { fail[0] = 1; break; }
      }
    }
  });
}
static event waitk(queue& q, uint32_t* own_flags, uint32_t it, uint32_t* fail) {
  return q.parallel_for(nd_range<1>(NS * WG, WG), [=](nd_item<1> x) {
    if (x.get_local_id(0) == 0) {
      aref w(own_flags[x.get_group(0) * FPAD]);
      uint32_t n = 0;
      while (w.load() < it) if (++n > 50000000u) { fail[0] = 1; break; }
    }
  });
}
static double ns(const event& a, const event& b) {
  return double(b.get_profiling_info<info::event_profiling::command_end>() -
                a.get_profiling_info<info::event_profiling::command_start>());
}
static double gap(const event& a, const event& b) {
  return double(b.get_profiling_info<info::event_profiling::command_start>()) -
         double(a.get_profiling_info<info::event_profiling::command_end>());
}
static double med(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

int main(int argc, char** argv) {
  const int reps = argc > 1 ? std::atoi(argv[1]) : 21;
  auto gpus = device::get_devices(info::device_type::gpu);
  if (gpus.size() < 2) { std::printf("need 2 GPUs\n"); return 1; }
  device A = gpus[0], B = gpus[1];
  A.ext_oneapi_enable_peer_access(B);
  B.ext_oneapi_enable_peer_access(A);
  context ctx({A, B});
  const property_list pl{property::queue::in_order{}, property::queue::enable_profiling{}};
  queue qa(ctx, A, pl), qb(ctx, B, pl);
  const size_t maxb = 1 << 20;
  auto* land_a = malloc_device<uint32_t>(maxb / 4, qa);
  auto* land_b = malloc_device<uint32_t>(maxb / 4, qb);
  auto* fl_a = malloc_device<uint32_t>(NS * FPAD, qa);
  auto* fl_b = malloc_device<uint32_t>(NS * FPAD, qb);
  auto* fail = malloc_shared<uint32_t>(4, qa);
  qa.memset(fl_a, 0, NS * FPAD * 4).wait();
  qb.memset(fl_b, 0, NS * FPAD * 4).wait();
  uint32_t it = 0;
  std::printf("send start -> every waiter released, us (median of %d; both cards at once)\n", reps);
  for (int warm = 0; warm < 2; ++warm)
    for (size_t S : {size_t(0), size_t(32768), size_t(65536)})
      for (int fused = 1; fused >= 0; --fused) {
        std::vector<double> ta, tb, ga;
        fail[0] = 0;
        for (int r = 0; r < reps; ++r) {
          ++it;
          if (fused) {
            auto ea = send(qa, land_b, fl_b, fl_a, S, it, true, fail);
            auto eb = send(qb, land_a, fl_a, fl_b, S, it, true, fail);
            ea.wait(); eb.wait();
            ta.push_back(ns(ea, ea) * 1e-3); tb.push_back(ns(eb, eb) * 1e-3);
          } else {
            auto ea = send(qa, land_b, fl_b, fl_a, S, it, false, fail);
            auto eb = send(qb, land_a, fl_a, fl_b, S, it, false, fail);
            auto wa = waitk(qa, fl_a, it, fail);
            auto wb = waitk(qb, fl_b, it, fail);
            wa.wait(); wb.wait();
            ta.push_back(ns(ea, wa) * 1e-3); tb.push_back(ns(eb, wb) * 1e-3);
            ga.push_back(gap(ea, wa) * 1e-3);
          }
        }
        if (!warm) continue;
        std::printf("S %6zu  %s  card0 %7.2f  card1 %7.2f%s%s\n", S, fused ? "fused" : "split", med(ta), med(tb),
                    fused ? "" : "", fail[0] ? "  [SPIN CAP HIT: invalid]" : "");
        if (!fused) std::printf("               (card0: send end -> wait start %.2f us)\n", med(ga));
      }
  return 0;
}
