// T006 latency constants (fma, add, rsqrt, exp, shuffle, barrier, load); based on t005_l0.cc. Was: P-018 / P-019 (one card, Level Zero as iais uses it: a regular in-order command list, executed on an
// in-order queue; l0/cmdlist.cc:37-45, l0/queue.cc:24).
// P-018: N dependent launches of an empty kernel in one list. Per-launch cost = host wall of the list / N (median of
//   reps), without events (iais serving) and with a kernel-timestamp event on every launch (iais --launches); with
//   events also the device gap: sum(start[i+1] - end[i]) / (N - 1).
// P-019: one launch of W work-groups doing K software grid barriers (t005_l0.cl gridbar); cost per barrier =
//   (duration(K) - duration(0)) / K from the launch's kernel timestamp.
// Build: g++ -O2 -std=c++20 t005_l0.cc -lze_loader; kernels: ocloc compile -file t005_l0.cl -device bmg-g31
//   -options "-cl-std=CL2.0" -output t005_l0 (-> t005_l0_bmg-g31.bin, or the name ocloc prints).
// Usage: t005_l0 BIN [N=1000] [reps=15]
#include <level_zero/ze_api.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <vector>

#define CK(x) do { ze_result_t r_ = (x); if (r_) { std::printf("%s -> 0x%x (line %d)\n", #x, r_, __LINE__); std::exit(1); } } while (0)
using clk = std::chrono::steady_clock;

static ze_context_handle_t ctx;
static ze_device_handle_t dev;
static ze_command_queue_handle_t q;
static double ts_ns;    // ns per kernel-timestamp tick
static uint64_t ts_mask;

static ze_command_list_handle_t new_list() {
  ze_command_list_desc_t d{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC};
  d.commandQueueGroupOrdinal = 0;
  d.flags = ZE_COMMAND_LIST_FLAG_IN_ORDER;
  ze_command_list_handle_t l;
  CK(zeCommandListCreate(ctx, dev, &d, &l));
  return l;
}
static double run_ms(ze_command_list_handle_t l) {
  const auto t0 = clk::now();
  CK(zeCommandQueueExecuteCommandLists(q, 1, &l, nullptr));
  CK(zeCommandQueueSynchronize(q, UINT64_MAX));
  return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}
static double med(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
static double span_ns(const ze_kernel_timestamp_result_t& r) {
  return double((r.global.kernelEnd - r.global.kernelStart) & ts_mask) * ts_ns;
}


static double kernel_us(ze_kernel_handle_t k, uint32_t gx, uint32_t wg, ze_event_handle_t ev, int reps) {
  CK(zeKernelSetGroupSize(k, wg, 1, 1));
  ze_group_count_t gc{gx, 1, 1};
  ze_command_list_handle_t l = new_list();
  CK(zeCommandListAppendLaunchKernel(l, k, &gc, ev, 0, nullptr));
  CK(zeCommandListClose(l));
  std::vector<double> v;
  for (int r = 0; r < reps + 1; ++r) {
    CK(zeEventHostReset(ev)); run_ms(l);
    ze_kernel_timestamp_result_t t; CK(zeEventQueryKernelTimestamp(ev, &t));
    if (r) v.push_back(span_ns(t) * 1e-3);
  }
  CK(zeCommandListDestroy(l)); return med(v);
}

int main(int argc, char** argv) {
  if (argc < 2) { std::printf("usage: t005_lat BIN [reps]\n"); return 1; }
  const int reps = argc > 2 ? std::atoi(argv[2]) : 9;
  CK(zeInit(ZE_INIT_FLAG_GPU_ONLY));
  uint32_t nd = 0; CK(zeDriverGet(&nd, nullptr));
  std::vector<ze_driver_handle_t> drv(nd); CK(zeDriverGet(&nd, drv.data()));
  uint32_t ndev = 0; CK(zeDeviceGet(drv[0], &ndev, nullptr));
  std::vector<ze_device_handle_t> devs(ndev); CK(zeDeviceGet(drv[0], &ndev, devs.data()));
  dev = devs[0];
  ze_device_properties_t dp{ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES};
  CK(zeDeviceGetProperties(dev, &dp));
  ts_ns = 1e9 / double(dp.timerResolution);
  if (dp.timerResolution < 1000) ts_ns = double(dp.timerResolution);
  ts_mask = dp.kernelTimestampValidBits >= 64 ? ~0ull : ((1ull << dp.kernelTimestampValidBits) - 1);
  std::printf("device %s, core clock %u MHz\n", dp.name, dp.coreClockRate);
  ze_context_desc_t cd{ZE_STRUCTURE_TYPE_CONTEXT_DESC}; CK(zeContextCreate(drv[0], &cd, &ctx));
  ze_command_queue_desc_t qd{ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC};
  qd.ordinal = 0; qd.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS; qd.flags = ZE_COMMAND_QUEUE_FLAG_IN_ORDER;
  CK(zeCommandQueueCreate(ctx, dev, &qd, &q));
  std::ifstream f(argv[1], std::ios::binary);
  std::vector<uint8_t> bin((std::istreambuf_iterator<char>(f)), {});
  ze_module_desc_t md{ZE_STRUCTURE_TYPE_MODULE_DESC};
  md.format = ZE_MODULE_FORMAT_NATIVE; md.inputSize = bin.size(); md.pInputModule = bin.data();
  ze_module_handle_t mod; CK(zeModuleCreate(ctx, dev, &md, &mod, nullptr));
  auto kern = [&](const char* name) {
    ze_kernel_desc_t kd{ZE_STRUCTURE_TYPE_KERNEL_DESC}; kd.pKernelName = name;
    ze_kernel_handle_t k; CK(zeKernelCreate(mod, &kd, &k)); return k;
  };
  ze_device_mem_alloc_desc_t ad{ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC};
  ze_host_mem_alloc_desc_t hd{ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC};
  void* out; CK(zeMemAllocDevice(ctx, &ad, 1 << 20, 64, dev, &out));
  uint64_t* cyc; CK(zeMemAllocShared(ctx, &ad, &hd, 64, 64, dev, (void**)&cyc));
  ze_event_pool_desc_t pd{ZE_STRUCTURE_TYPE_EVENT_POOL_DESC};
  pd.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE | ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP; pd.count = 1;
  ze_event_pool_handle_t pool; CK(zeEventPoolCreate(ctx, &pd, 1, &dev, &pool));
  ze_event_desc_t ed{ZE_STRUCTURE_TYPE_EVENT_DESC}; ed.index = 0;
  ed.signal = ZE_EVENT_SCOPE_FLAG_HOST; ed.wait = ZE_EVENT_SCOPE_FLAG_HOST;
  ze_event_handle_t ev; CK(zeEventCreate(pool, &ed, &ev));

  // per-step latency = (t(n2) - t(n1)) / (n2 - n1): the launch and the tail cancel
  const uint32_t n1 = 20000, n2 = 220000;
  auto per_step = [&](ze_kernel_handle_t k, uint32_t wg, auto set_n) {
    set_n(n1); const double a = kernel_us(k, 1, wg, ev, reps);
    set_n(n2); const double b = kernel_us(k, 1, wg, ev, reps);
    return (b - a) * 1e3 / (n2 - n1);   // ns a step
  };
  const float fa = 0.999f, fb = 1e-6f;
  ze_kernel_handle_t kf = kern("fma_chain"), ka = kern("add_chain"), kr = kern("rsqrt_chain"), ke = kern("exp_chain"),
                     ks = kern("shuffle_chain"), kb = kern("barrier_chain"), kc = kern("chase");
  CK(zeKernelSetArgumentValue(kf, 0, 8, &out)); CK(zeKernelSetArgumentValue(kf, 2, 4, &fa)); CK(zeKernelSetArgumentValue(kf, 3, 4, &fb)); CK(zeKernelSetArgumentValue(kf, 4, 8, &cyc));
  CK(zeKernelSetArgumentValue(ka, 0, 8, &out)); CK(zeKernelSetArgumentValue(ka, 2, 4, &fb));
  for (auto k : {kr, ke, ks, kb}) CK(zeKernelSetArgumentValue(k, 0, 8, &out));
  auto setn = [&](ze_kernel_handle_t k, uint32_t i) { return [=](uint32_t n) { CK(zeKernelSetArgumentValue(k, i, 4, &n)); }; };
  std::printf("\nper dependent step, ns (median of %d; one work-group)\n", reps);
  {
    uint32_t n = n1; CK(zeKernelSetArgumentValue(kf, 1, 4, &n)); const double ta = kernel_us(kf, 1, 16, ev, reps); const double ca = double(cyc[0]);
    n = n2; CK(zeKernelSetArgumentValue(kf, 1, 4, &n)); const double tb = kernel_us(kf, 1, 16, ev, reps); const double cb = double(cyc[0]);
    std::printf("  fma (16 lanes)        %.3f ns, %.2f cycles a step (clock %.0f MHz in that run)\n",
                (tb - ta) * 1e3 / (n2 - n1), (cb - ca) / (n2 - n1), cb / (tb * 1e3) * 1e3);
  }
  std::printf("  fma (256 lanes)       %.3f\n", per_step(kf, 256, setn(kf, 1)));
  {
    ze_kernel_handle_t k16 = kern("fma_chain16"), s16 = kern("shuffle_chain16"), r16 = kern("rsqrt_chain16");
    CK(zeKernelSetArgumentValue(k16, 0, 8, &out)); CK(zeKernelSetArgumentValue(k16, 2, 4, &fa)); CK(zeKernelSetArgumentValue(k16, 3, 4, &fb));
    CK(zeKernelSetArgumentValue(s16, 0, 8, &out)); CK(zeKernelSetArgumentValue(r16, 0, 8, &out));
    std::printf("  fma, unrolled x16     %.3f\n", per_step(k16, 16, setn(k16, 1)));
    std::printf("  shuffle+add, x16      %.3f\n", per_step(s16, 16, setn(s16, 1)));
    std::printf("  rsqrt+add, x16        %.3f\n", per_step(r16, 16, setn(r16, 1)));
  }
  std::printf("  add (16 lanes)        %.3f\n", per_step(ka, 16, setn(ka, 1)));
  std::printf("  rsqrt + add           %.3f\n", per_step(kr, 16, setn(kr, 1)));
  std::printf("  exp + mul             %.3f\n", per_step(ke, 16, setn(ke, 1)));
  std::printf("  shuffle_xor + add     %.3f\n", per_step(ks, 16, setn(ks, 1)));
  for (uint32_t wg : {64u, 256u, 512u, 1024u})
    std::printf("  2 barriers + SLM, wg %4u  %.3f  (one barrier ~ half)\n", wg, per_step(kb, wg, setn(kb, 1)));
  // pointer chase over footprints: a random cyclic permutation at a 64 B line stride
  std::printf("\nload latency (pointer chase, ns a hop)\n");
  for (size_t bytes : {size_t(16) << 10, size_t(256) << 10, size_t(4) << 20, size_t(16) << 20, size_t(64) << 20, size_t(256) << 20, size_t(1024) << 20}) {
    const size_t lines = bytes / 64, words = bytes / 4;
    std::vector<uint32_t> perm(lines);
    for (size_t i = 0; i < lines; ++i) perm[i] = uint32_t(i);
    uint64_t s = 88172645463325252ull;
    for (size_t i = lines - 1; i > 0; --i) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; std::swap(perm[i], perm[s % (i + 1)]); }
    std::vector<uint32_t> nx(words, 0);
    for (size_t i = 0; i < lines; ++i) nx[size_t(perm[i]) * 16] = perm[(i + 1) % lines] * 16;
    void* buf; CK(zeMemAllocDevice(ctx, &ad, bytes, 4096, dev, &buf));
    ze_command_list_handle_t l = new_list();
    CK(zeCommandListAppendMemoryCopy(l, buf, nx.data(), bytes, nullptr, 0, nullptr));
    CK(zeCommandListClose(l)); run_ms(l); CK(zeCommandListDestroy(l));
    CK(zeKernelSetArgumentValue(kc, 0, 8, &buf)); CK(zeKernelSetArgumentValue(kc, 1, 8, &out)); CK(zeKernelSetArgumentValue(kc, 3, 8, &cyc));
    const uint32_t h1 = bytes >= (size_t(64) << 20) ? 100000 : 2000, h2 = bytes >= (size_t(64) << 20) ? 1100000 : 22000;
    CK(zeKernelSetArgumentValue(kc, 2, 4, &h1)); const double a = kernel_us(kc, 1, 16, ev, reps); const double ca = double(cyc[0]);
    CK(zeKernelSetArgumentValue(kc, 2, 4, &h2)); const double b = kernel_us(kc, 1, 16, ev, reps); const double cb = double(cyc[0]);
    std::printf("  %8zu KB  %.1f ns, %.0f cycles a hop\n", bytes >> 10, (b - a) * 1e3 / (h2 - h1), (cb - ca) / (h2 - h1));
    CK(zeMemFree(ctx, buf));
  }
  return 0;
}
