// T005 step 3, P-018 / P-019 (one card, Level Zero as iais uses it: a regular in-order command list, executed on an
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

int main(int argc, char** argv) {
  if (argc < 2) { std::printf("usage: t005_l0 BIN [N] [reps]\n"); return 1; }
  const uint32_t N = argc > 2 ? std::atoi(argv[2]) : 1000;
  const int reps = argc > 3 ? std::atoi(argv[3]) : 15;
  CK(zeInit(ZE_INIT_FLAG_GPU_ONLY));
  uint32_t nd = 0; CK(zeDriverGet(&nd, nullptr));
  std::vector<ze_driver_handle_t> drv(nd); CK(zeDriverGet(&nd, drv.data()));
  uint32_t ndev = 0; CK(zeDeviceGet(drv[0], &ndev, nullptr));
  std::vector<ze_device_handle_t> devs(ndev); CK(zeDeviceGet(drv[0], &ndev, devs.data()));
  dev = devs[0];
  ze_device_properties_t dp{ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES};
  CK(zeDeviceGetProperties(dev, &dp));
  ts_ns = 1e9 / double(dp.timerResolution);    // v1.2+: timerResolution in cycles/s
  if (dp.timerResolution < 1000) ts_ns = double(dp.timerResolution);    // older: ns per tick
  ts_mask = dp.kernelTimestampValidBits >= 64 ? ~0ull : ((1ull << dp.kernelTimestampValidBits) - 1);
  std::printf("device %s, %u devices visible; timestamp %.3f ns a tick\n", dp.name, ndev, ts_ns);
  ze_context_desc_t cd{ZE_STRUCTURE_TYPE_CONTEXT_DESC};
  CK(zeContextCreate(drv[0], &cd, &ctx));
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
  void* scratch; CK(zeMemAllocDevice(ctx, &ad, 4096, 64, dev, &scratch));
  void* ctr; CK(zeMemAllocDevice(ctx, &ad, 256, 256, dev, &ctr));
  uint32_t* fail; CK(zeMemAllocShared(ctx, &ad, &hd, 64, 64, dev, (void**)&fail));

  // events: N timestamp events, host visible (as l0/event.cc:34)
  ze_event_pool_desc_t pd{ZE_STRUCTURE_TYPE_EVENT_POOL_DESC};
  pd.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE | ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP; pd.count = N;
  ze_event_pool_handle_t pool; CK(zeEventPoolCreate(ctx, &pd, 1, &dev, &pool));
  std::vector<ze_event_handle_t> ev(N);
  for (uint32_t i = 0; i < N; ++i) {
    ze_event_desc_t ed{ZE_STRUCTURE_TYPE_EVENT_DESC}; ed.index = i;
    ed.signal = ZE_EVENT_SCOPE_FLAG_HOST; ed.wait = ZE_EVENT_SCOPE_FLAG_HOST;
    CK(zeEventCreate(pool, &ed, &ev[i]));
  }

  // ---- P-018: the launch boundary's floor ----
  ze_kernel_handle_t ke = kern("empty");
  CK(zeKernelSetArgumentValue(ke, 0, sizeof(void*), &scratch));
  std::printf("\nP-018: %u dependent empty launches in one regular in-order list (median of %d)\n", N, reps);
  for (uint32_t wg : {1u, 32u, 128u}) {
    for (uint32_t lanes : {16u, 256u}) {
      CK(zeKernelSetGroupSize(ke, lanes, 1, 1));
      ze_group_count_t gc{wg, 1, 1};
      for (int withev = 0; withev < 2; ++withev) {
        ze_command_list_handle_t l = new_list();
        for (uint32_t i = 0; i < N; ++i)
          CK(zeCommandListAppendLaunchKernel(l, ke, &gc, withev ? ev[i] : nullptr, 0, nullptr));
        CK(zeCommandListClose(l));
        run_ms(l);
        std::vector<double> per, gap, kdur;
        for (int r = 0; r < reps; ++r) {
          if (withev) for (auto e : ev) CK(zeEventHostReset(e));
          per.push_back(run_ms(l) * 1e3 / N);
          if (withev) {
            std::vector<ze_kernel_timestamp_result_t> t(N);
            for (uint32_t i = 0; i < N; ++i) CK(zeEventQueryKernelTimestamp(ev[i], &t[i]));
            double g = 0, d = 0;
            for (uint32_t i = 0; i + 1 < N; ++i)
              g += double((t[i + 1].global.kernelStart - t[i].global.kernelEnd) & ts_mask) * ts_ns;
            for (uint32_t i = 0; i < N; ++i) d += span_ns(t[i]);
            gap.push_back(g / (N - 1) * 1e-3);
            kdur.push_back(d / N * 1e-3);
          }
        }
        if (withev)
          std::printf("  wg %4u x %3u lanes, events : %.3f us a launch (host); device: kernel %.3f us + gap %.3f us\n",
                      wg, lanes, med(per), med(kdur), med(gap));
        else
          std::printf("  wg %4u x %3u lanes, no events: %.3f us a launch (host)\n", wg, lanes, med(per));
        CK(zeCommandListDestroy(l));
      }
    }
  }

  // ---- P-019: a software grid barrier ----
  ze_kernel_handle_t kb = kern("gridbar");
  CK(zeKernelSetGroupSize(kb, 256, 1, 1));
  std::printf("\nP-019: K software grid barriers in one launch of W work-groups x 256 lanes (median of %d)\n", reps);
  const uint32_t K = 2000;
  for (uint32_t W : {8u, 32u, 64u, 128u}) {
    double base = 0;
    for (uint32_t k : {0u, K}) {
      CK(zeKernelSetArgumentValue(kb, 0, sizeof(void*), &ctr));
      CK(zeKernelSetArgumentValue(kb, 1, sizeof(uint32_t), &k));
      CK(zeKernelSetArgumentValue(kb, 2, sizeof(uint32_t), &W));
      CK(zeKernelSetArgumentValue(kb, 3, sizeof(void*), &fail));
      ze_command_list_handle_t l = new_list();
      const uint32_t zero = 0;
      CK(zeCommandListAppendMemoryFill(l, ctr, &zero, 4, 256, nullptr, 0, nullptr));
      ze_group_count_t gc{W, 1, 1};
      CK(zeCommandListAppendLaunchKernel(l, kb, &gc, ev[0], 0, nullptr));
      CK(zeCommandListClose(l));
      fail[0] = 0;
      std::vector<double> d;
      for (int r = 0; r < reps; ++r) {
        CK(zeEventHostReset(ev[0]));
        run_ms(l);
        ze_kernel_timestamp_result_t t; CK(zeEventQueryKernelTimestamp(ev[0], &t));
        d.push_back(span_ns(t) * 1e-3);
      }
      const double m = med(d);
      if (k == 0) base = m;
      else std::printf("  W %4u: launch %.1f us (K 0: %.2f us) -> %.3f us a barrier%s\n", W, m, base,
                       (m - base) / K, fail[0] ? "  [SPIN CAP HIT: not all resident, invalid]" : "");
      CK(zeCommandListDestroy(l));
    }
  }

  // ---- P-022: running an independent launch beside another (a non-in-order list) ----
  // (a) the boundary in a list without ZE_COMMAND_LIST_FLAG_IN_ORDER: each empty launch followed by a barrier
  auto new_ooo = [&]() {
    ze_command_list_desc_t d{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC};
    d.commandQueueGroupOrdinal = 0; d.flags = 0;
    ze_command_list_handle_t l; CK(zeCommandListCreate(ctx, dev, &d, &l)); return l;
  };
  std::printf("\nP-022 (a): %u empty launches (32 x 256), a barrier after each, in a non-in-order list\n", N);
  {
    CK(zeKernelSetGroupSize(ke, 256, 1, 1));
    ze_group_count_t gc{32, 1, 1};
    ze_command_list_handle_t l = new_ooo();
    for (uint32_t i = 0; i < N; ++i) {
      CK(zeCommandListAppendLaunchKernel(l, ke, &gc, nullptr, 0, nullptr));
      CK(zeCommandListAppendBarrier(l, nullptr, 0, nullptr));
    }
    CK(zeCommandListClose(l));
    run_ms(l);
    std::vector<double> per;
    for (int r = 0; r < reps; ++r) per.push_back(run_ms(l) * 1e3 / N);
    std::printf("  %.3f us a launch + barrier (in-order list: see P-018)\n", med(per));
    CK(zeCommandListDestroy(l));
  }
  // (b) a stream launch (192 x 256, 6 MB) and a chain launch (2 x 256): P pairs a list
  const uint32_t P = 200;
  const size_t sbytes = size_t(6) << 20;
  void* sbuf; CK(zeMemAllocDevice(ctx, &ad, sbytes, 4096, dev, &sbuf));
  {
    ze_command_list_handle_t l = new_list(); const uint32_t one = 1;
    CK(zeCommandListAppendMemoryFill(l, sbuf, &one, 4, sbytes, nullptr, 0, nullptr));
    CK(zeCommandListClose(l)); run_ms(l); CK(zeCommandListDestroy(l));
  }
  ze_kernel_handle_t ks = kern("stream"), kc = kern("chain");
  const uint32_t n4 = uint32_t(sbytes / 16);
  CK(zeKernelSetGroupSize(ks, 256, 1, 1)); CK(zeKernelSetGroupSize(kc, 256, 1, 1));
  CK(zeKernelSetArgumentValue(ks, 0, sizeof(void*), &sbuf)); CK(zeKernelSetArgumentValue(ks, 1, 4, &n4));
  CK(zeKernelSetArgumentValue(ks, 2, sizeof(void*), &scratch)); CK(zeKernelSetArgumentValue(kc, 0, sizeof(void*), &scratch));
  ze_group_count_t gs{192, 1, 1}, gch{2, 1, 1};
  std::printf("\nP-022 (b): %u pairs a list, us a pair (median of %d)\n", P, reps);
  for (uint32_t iters : {4000u, 12000u}) {
    CK(zeKernelSetArgumentValue(kc, 1, 4, &iters));
    auto time_list = [&](int mode) {   // 0 stream alone, 1 chain alone, 2 in-order S;C, 3 ooo C,S,barrier, 4 ooo S,C,barrier
      ze_command_list_handle_t l = mode >= 3 ? new_ooo() : new_list();
      for (uint32_t i = 0; i < P; ++i) {
        if (mode == 0) CK(zeCommandListAppendLaunchKernel(l, ks, &gs, nullptr, 0, nullptr));
        if (mode == 1) CK(zeCommandListAppendLaunchKernel(l, kc, &gch, nullptr, 0, nullptr));
        if (mode == 2) { CK(zeCommandListAppendLaunchKernel(l, ks, &gs, nullptr, 0, nullptr));
                         CK(zeCommandListAppendLaunchKernel(l, kc, &gch, nullptr, 0, nullptr)); }
        if (mode == 3) { CK(zeCommandListAppendLaunchKernel(l, kc, &gch, nullptr, 0, nullptr));
                         CK(zeCommandListAppendLaunchKernel(l, ks, &gs, nullptr, 0, nullptr));
                         CK(zeCommandListAppendBarrier(l, nullptr, 0, nullptr)); }
        if (mode == 4) { CK(zeCommandListAppendLaunchKernel(l, ks, &gs, nullptr, 0, nullptr));
                         CK(zeCommandListAppendLaunchKernel(l, kc, &gch, nullptr, 0, nullptr));
                         CK(zeCommandListAppendBarrier(l, nullptr, 0, nullptr)); }
      }
      CK(zeCommandListClose(l)); run_ms(l);
      std::vector<double> v; for (int r = 0; r < reps; ++r) v.push_back(run_ms(l) * 1e3 / P);
      CK(zeCommandListDestroy(l)); return med(v);
    };
    const double s = time_list(0), c = time_list(1), io = time_list(2), cs = time_list(3), sc = time_list(4);
    std::printf("  chain %5u: stream %.2f, chain %.2f | in-order S;C %.2f | ooo C,S,bar %.2f | ooo S,C,bar %.2f"
                "  (saved vs in-order: %.2f / %.2f; ideal max %.2f)\n",
                iters, s, c, io, cs, sc, io - cs, io - sc, std::max(s, c));
  }
  // ---- T006: do timestamp events change a kernel's own time? (cache state after a signalled event) ----
  {
    const uint32_t iters = 4000;
    CK(zeKernelSetArgumentValue(kc, 1, 4, &iters));
    std::printf("\nT006: 200 launches of the 6 MB stream (192 x 256) in one in-order list (median of %d)\n", reps);
    for (int withev = 0; withev < 2; ++withev) {
      ze_command_list_handle_t l = new_list();
      for (uint32_t i = 0; i < 200; ++i) CK(zeCommandListAppendLaunchKernel(l, ks, &gs, withev ? ev[i] : nullptr, 0, nullptr));
      CK(zeCommandListClose(l)); run_ms(l);
      std::vector<double> per, kd;
      for (int r = 0; r < reps; ++r) {
        if (withev) for (uint32_t i = 0; i < 200; ++i) CK(zeEventHostReset(ev[i]));
        per.push_back(run_ms(l) * 1e3 / 200);
        if (withev) {
          double d = 0;
          for (uint32_t i = 0; i < 200; ++i) { ze_kernel_timestamp_result_t t; CK(zeEventQueryKernelTimestamp(ev[i], &t)); d += span_ns(t); }
          kd.push_back(d / 200 * 1e-3);
        }
      }
      if (withev) std::printf("  events : %.3f us a launch (host); kernel %.3f us (device)\n", med(per), med(kd));
      else std::printf("  none   : %.3f us a launch (host)\n", med(per));
      CK(zeCommandListDestroy(l));
    }
  }
  return 0;
}
