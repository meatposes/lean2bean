// P2P exchange cost as iais's tp crossings pay it: both cards at once send S bytes into the other's landing (G
// work-groups, each its S / G slice, W bytes a lane a store), then each work-group raises its own padded flag in the
// peer's memory; a second launch waits until every peer flag reached this iteration. Times the pair of launches a
// crossing (per iteration, both cards in step), so cost(S) - cost(0) is the payload's price and cost(0) the flags'
// and the launches'. Fit c(S) = a + S / b.
// Usage: p2p_exchange [iters=2000] [reps=5]   Devices: the first two Level Zero GPUs (ZE_AFFINITY_MASK decides).
#include <sycl/sycl.hpp>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace sycl;
using clk = std::chrono::steady_clock;
constexpr int G = 32, WG = 256, FPAD = 64;   // work-groups, lanes, flag stride in u32 (256 B)

static void print_dev(const device& d, int i) {
  auto u = d.get_info<ext::intel::info::device::uuid>();
  std::printf("dev%d: %s uuid ", i, d.get_info<info::device::name>().c_str());
  for (int k = 0; k < 16; ++k) std::printf("%02x", u[k]);
  std::printf("\n");
}

template <int W>
static event send(queue& q, uint32_t* land, uint32_t* flags, size_t bytes, uint32_t it) {
  const size_t per_wg = bytes / G;                       // bytes a work-group
  const size_t vecs = per_wg / (W);                      // stores a work-group (W bytes each)
  return q.parallel_for(nd_range<1>(G * WG, WG), [=](nd_item<1> x) {
    const size_t g = x.get_group(0), l = x.get_local_id(0);
    if constexpr (W == 4) {
      uint32_t* dst = land + g * (per_wg / 4);
      for (size_t i = l; i < vecs; i += WG) dst[i] = uint32_t(i) ^ it;
    } else {
      vec<uint32_t, 4>* dst = reinterpret_cast<vec<uint32_t, 4>*>(land + g * (per_wg / 4));
      for (size_t i = l; i < vecs; i += WG) dst[i] = vec<uint32_t, 4>(uint32_t(i), it, 0u, 1u);
    }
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
    const size_t g = x.get_group(0);
    if (x.get_local_id(0) == 0) {
      atomic_ref<uint32_t, memory_order::relaxed, memory_scope::system, access::address_space::global_space> f(flags[g * FPAD]);
      while (f.load() < it) {}
      atomic_fence(memory_order::acquire, memory_scope::system);
    }
  });
}

int main(int argc, char** argv) {
  const int iters = argc > 1 ? std::atoi(argv[1]) : 2000;
  const int reps = argc > 2 ? std::atoi(argv[2]) : 5;
  auto gpus = device::get_devices(info::device_type::gpu);
  if (gpus.size() < 2) { std::printf("need 2 GPUs, have %zu\n", gpus.size()); return 1; }
  device A = gpus[0], B = gpus[1];
  print_dev(A, 0);
  print_dev(B, 1);
  A.ext_oneapi_enable_peer_access(B);
  B.ext_oneapi_enable_peer_access(A);
  context ctx({A, B});
  const property_list pl{property::queue::in_order{}, property::queue::enable_profiling{}};
  queue qa(ctx, A, pl), qb(ctx, B, pl);
  const size_t maxb = 1 << 20;
  // land_on_b / flags_on_b: B's memory, A writes; and the reverse
  auto* land_on_b = malloc_device<uint32_t>(maxb / 4, qb);
  auto* land_on_a = malloc_device<uint32_t>(maxb / 4, qa);
  auto* flags_on_b = malloc_device<uint32_t>(G * FPAD, qb);
  auto* flags_on_a = malloc_device<uint32_t>(G * FPAD, qa);
  const size_t sizes[] = {0, 8192, 65536, 131072, 262144, 1048576};
  auto dur = [](event& e) {
    return (e.get_profiling_info<info::event_profiling::command_end>() -
            e.get_profiling_info<info::event_profiling::command_start>()) * 1e-3;
  };
  std::printf("a crossing (both cards send S, then wait for the peer's flags); card 0's device times, us (medians over "
              "iterations, then the median rep): send launch, wait launch, send+wait; wall a crossing (host-bound)\n");
  for (int w : {4, 16})
    for (size_t S : sizes) {
      std::vector<double> per, ps, pw;
      for (int r = 0; r < reps; ++r) {
        std::vector<event> es, ew;
        qa.memset(flags_on_a, 0, G * FPAD * 4).wait();
        qb.memset(flags_on_b, 0, G * FPAD * 4).wait();
        auto t0 = clk::now();
        for (uint32_t it = 1; it <= (uint32_t)iters; ++it) {
          if (w == 4) {
            es.push_back(send<4>(qa, land_on_b, flags_on_b, S, it));
            send<4>(qb, land_on_a, flags_on_a, S, it);
          } else {
            es.push_back(send<16>(qa, land_on_b, flags_on_b, S, it));
            send<16>(qb, land_on_a, flags_on_a, S, it);
          }
          ew.push_back(wait_flags(qa, flags_on_a, it));
          wait_flags(qb, flags_on_b, it);
        }
        qa.wait();
        qb.wait();
        per.push_back(std::chrono::duration<double>(clk::now() - t0).count() / iters * 1e6);
        std::vector<double> a, b;
        for (size_t i = 0; i < es.size(); ++i) { a.push_back(dur(es[i])); b.push_back(dur(ew[i])); }
        std::sort(a.begin(), a.end()); std::sort(b.begin(), b.end());
        ps.push_back(a[a.size() / 2]); pw.push_back(b[b.size() / 2]);
      }
      std::sort(per.begin(), per.end()); std::sort(ps.begin(), ps.end()); std::sort(pw.begin(), pw.end());
      std::printf("W %2d B/lane  S %8zu B  send %8.3f  wait %8.3f  sum %8.3f  wall %8.3f (spread send %.3f)\n", w, S,
                  ps[reps / 2], pw[reps / 2], ps[reps / 2] + pw[reps / 2], per[reps / 2], ps.back() - ps.front());
    }
  free(land_on_b, qb); free(land_on_a, qa); free(flags_on_b, qb); free(flags_on_a, qa);
  return 0;
}
