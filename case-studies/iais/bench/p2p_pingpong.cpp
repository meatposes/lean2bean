// P2P one-way latency between two GPUs: persistent single-work-item kernels ping-pong a counter through
// each other's device memory (peer USM). One-way latency = round trip / 2. Also times an empty-kernel
// launch floor on one device. Usage: p2p_pingpong [iters=20000] [reps=7]
// Device selection: the first two Level Zero GPUs in this process's view (ZE_AFFINITY_MASK decides which
// host GPUs those are); each device's UUID is printed so the log names the cards.
#include <sycl/sycl.hpp>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace sycl;
using clk = std::chrono::steady_clock;

static void print_dev(const device& d, int i) {
  auto u = d.get_info<ext::intel::info::device::uuid>();
  std::printf("dev%d: %s uuid ", i, d.get_info<info::device::name>().c_str());
  for (int k = 0; k < 16; ++k) std::printf("%02x", u[k]);
  std::printf("\n");
}

int main(int argc, char** argv) {
  const int iters = argc > 1 ? std::atoi(argv[1]) : 20000;
  const int reps = argc > 2 ? std::atoi(argv[2]) : 7;
  auto gpus = device::get_devices(info::device_type::gpu);
  if (gpus.size() < 2) { std::printf("need 2 GPUs, have %zu\n", gpus.size()); return 1; }
  device A = gpus[0], B = gpus[1];
  print_dev(A, 0);
  print_dev(B, 1);
  std::printf("peer access A->B %d, B->A %d\n", A.ext_oneapi_can_access_peer(B), B.ext_oneapi_can_access_peer(A));
  A.ext_oneapi_enable_peer_access(B);
  B.ext_oneapi_enable_peer_access(A);
  context ctx({A, B});
  queue qa(ctx, A, property::queue::in_order{}), qb(ctx, B, property::queue::in_order{});
  // flag_on_b: lives in B's memory, written by A, polled by B. flag_on_a: lives in A's memory, written by B.
  auto* flag_on_b = malloc_device<uint32_t>(16, qb);
  auto* flag_on_a = malloc_device<uint32_t>(16, qa);

  std::vector<double> oneway;
  for (int r = 0; r < reps; ++r) {
    qa.memset(flag_on_a, 0, 64).wait();
    qb.memset(flag_on_b, 0, 64).wait();
    const int n = iters;
    auto t0 = clk::now();
    auto eb = qb.single_task([=] {
      atomic_ref<uint32_t, memory_order::relaxed, memory_scope::system, access::address_space::global_space> in(*flag_on_b);
      atomic_ref<uint32_t, memory_order::relaxed, memory_scope::system, access::address_space::global_space> out(*flag_on_a);
      for (uint32_t i = 1; i <= (uint32_t)n; ++i) {
        while (in.load() != i) {}
        out.store(i);
      }
    });
    auto ea = qa.single_task([=] {
      atomic_ref<uint32_t, memory_order::relaxed, memory_scope::system, access::address_space::global_space> out(*flag_on_b);
      atomic_ref<uint32_t, memory_order::relaxed, memory_scope::system, access::address_space::global_space> in(*flag_on_a);
      for (uint32_t i = 1; i <= (uint32_t)n; ++i) {
        out.store(i);
        while (in.load() != i) {}
      }
    });
    ea.wait();
    eb.wait();
    double s = std::chrono::duration<double>(clk::now() - t0).count();
    // includes two kernel launches once; amortised over n round trips
    oneway.push_back(s / n / 2 * 1e6);
  }
  std::sort(oneway.begin(), oneway.end());
  std::printf("p2p one-way latency us: median %.3f min %.3f max %.3f (iters %d, reps %d)\n", oneway[reps / 2],
              oneway.front(), oneway.back(), iters, reps);

  // empty-kernel launch floor on A: back-to-back in-order launches, device time per launch
  {
    const int m = 20000;
    std::vector<double> per;
    for (int r = 0; r < reps; ++r) {
      qa.wait();
      auto t0 = clk::now();
      for (int i = 0; i < m; ++i) qa.single_task([] {});
      qa.wait();
      per.push_back(std::chrono::duration<double>(clk::now() - t0).count() / m * 1e6);
    }
    std::sort(per.begin(), per.end());
    std::printf("empty kernel back-to-back (host submit, in-order) us: median %.3f min %.3f\n", per[reps / 2], per.front());
  }
  free(flag_on_b, qb);
  free(flag_on_a, qa);
  return 0;
}
