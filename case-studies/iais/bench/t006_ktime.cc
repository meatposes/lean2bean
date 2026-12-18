// T006 (lean2bean): times one kernel of an iais .bin standalone. Every buffer argument is zero-filled device memory;
// the buffer argument `rot` rotates over `copies` copies (copies > 1: cold, from VRAM; 1: warm in L2). A list of
// `n` launches, a kernel timestamp on each; prints the median kernel time and the list's wall time a launch.
// Usage: ZE_AFFINITY_MASK=0 t006_ktime BIN ENTRY WG GX GY N COPIES ROT ARG...   ARG = b<bytes> | u<value>
#include <level_zero/ze_api.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>
#define CK(x) do { ze_result_t r_ = (x); if (r_) { std::printf("%s -> 0x%x (line %d)\n", #x, r_, __LINE__); std::exit(1); } } while (0)
int main(int argc, char** argv) {
  if (argc < 10) { std::printf("usage: t006_ktime BIN ENTRY WG GX GY N COPIES ROT ARG...\n"); return 1; }
  const uint32_t wg = std::atoi(argv[3]), gx = std::atoi(argv[4]), gy = std::atoi(argv[5]), n = std::atoi(argv[6]);
  const uint32_t copies = std::atoi(argv[7]); const int rot = std::atoi(argv[8]);
  CK(zeInit(ZE_INIT_FLAG_GPU_ONLY));
  uint32_t nd = 0; CK(zeDriverGet(&nd, nullptr)); std::vector<ze_driver_handle_t> drv(nd); CK(zeDriverGet(&nd, drv.data()));
  uint32_t ndev = 0; CK(zeDeviceGet(drv[0], &ndev, nullptr)); std::vector<ze_device_handle_t> devs(ndev); CK(zeDeviceGet(drv[0], &ndev, devs.data()));
  ze_device_handle_t dev = devs[0];
  ze_device_properties_t dp{ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES}; CK(zeDeviceGetProperties(dev, &dp));
  const double ts_ns = dp.timerResolution < 1000 ? double(dp.timerResolution) : 1e9 / double(dp.timerResolution);
  const uint64_t mask = dp.kernelTimestampValidBits >= 64 ? ~0ull : ((1ull << dp.kernelTimestampValidBits) - 1);
  ze_context_desc_t cd{ZE_STRUCTURE_TYPE_CONTEXT_DESC}; ze_context_handle_t ctx; CK(zeContextCreate(drv[0], &cd, &ctx));
  ze_command_queue_desc_t qd{ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC}; qd.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS; qd.flags = ZE_COMMAND_QUEUE_FLAG_IN_ORDER;
  ze_command_queue_handle_t q; CK(zeCommandQueueCreate(ctx, dev, &qd, &q));
  std::ifstream f(argv[1], std::ios::binary); std::vector<uint8_t> bin((std::istreambuf_iterator<char>(f)), {});
  ze_module_desc_t md{ZE_STRUCTURE_TYPE_MODULE_DESC}; md.format = ZE_MODULE_FORMAT_NATIVE; md.inputSize = bin.size(); md.pInputModule = bin.data();
  ze_module_handle_t mod; CK(zeModuleCreate(ctx, dev, &md, &mod, nullptr));
  ze_device_mem_alloc_desc_t ad{ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC};
  ze_command_list_desc_t ld{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC}; ld.flags = ZE_COMMAND_LIST_FLAG_IN_ORDER;
  ze_command_list_handle_t l; CK(zeCommandListCreate(ctx, dev, &ld, &l));
  std::vector<std::vector<void*>> bufs(argc - 9);
  for (int a = 9; a < argc; ++a) if (argv[a][0] == 'b') {
    const size_t bytes = std::strtoull(argv[a] + 1, nullptr, 10);
    for (uint32_t c = 0; c < (a - 9 == rot ? copies : 1u); ++c) {
      void* p; CK(zeMemAllocDevice(ctx, &ad, bytes, 4096, dev, &p)); const uint32_t z = 0;
      CK(zeCommandListAppendMemoryFill(l, p, &z, 4, bytes & ~size_t(3), nullptr, 0, nullptr)); bufs[a - 9].push_back(p);
    }
  }
  CK(zeCommandListClose(l)); CK(zeCommandQueueExecuteCommandLists(q, 1, &l, nullptr)); CK(zeCommandQueueSynchronize(q, UINT64_MAX)); CK(zeCommandListReset(l));
  ze_event_pool_desc_t pd{ZE_STRUCTURE_TYPE_EVENT_POOL_DESC}; pd.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE | ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP; pd.count = n;
  ze_event_pool_handle_t pool; CK(zeEventPoolCreate(ctx, &pd, 1, &dev, &pool));
  std::vector<ze_event_handle_t> ev(n);
  for (uint32_t i = 0; i < n; ++i) { ze_event_desc_t ed{ZE_STRUCTURE_TYPE_EVENT_DESC}; ed.index = i; ed.signal = ZE_EVENT_SCOPE_FLAG_HOST; ed.wait = ZE_EVENT_SCOPE_FLAG_HOST; CK(zeEventCreate(pool, &ed, &ev[i])); }
  for (uint32_t i = 0; i < n; ++i) {
    ze_kernel_desc_t kd{ZE_STRUCTURE_TYPE_KERNEL_DESC}; kd.pKernelName = argv[2]; ze_kernel_handle_t k; CK(zeKernelCreate(mod, &kd, &k));
    CK(zeKernelSetGroupSize(k, wg, 1, 1));
    for (int a = 9; a < argc; ++a) {
      if (argv[a][0] == 'b') { void* p = bufs[a - 9][i % bufs[a - 9].size()]; CK(zeKernelSetArgumentValue(k, a - 9, 8, &p)); }
      else { const uint32_t v = std::strtoul(argv[a] + 1, nullptr, 10); CK(zeKernelSetArgumentValue(k, a - 9, 4, &v)); }
    }
    ze_group_count_t gc{gx, gy, 1}; CK(zeCommandListAppendLaunchKernel(l, k, &gc, ev[i], 0, nullptr));
  }
  CK(zeCommandListClose(l));
  {   // warm the card (clocks) for ~300 ms on this list before timing: short bursts run at a low clock (P-031)
    const auto w0 = std::chrono::steady_clock::now();
    while (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count() < 300) {
      for (auto e : ev) CK(zeEventHostReset(e));
      CK(zeCommandQueueExecuteCommandLists(q, 1, &l, nullptr)); CK(zeCommandQueueSynchronize(q, UINT64_MAX));
    }
  }
  std::vector<double> reps;
  std::vector<double> ks;
  for (int r = 0; r < 6; ++r) {
    for (auto e : ev) CK(zeEventHostReset(e));
    const auto t0 = std::chrono::steady_clock::now();
    CK(zeCommandQueueExecuteCommandLists(q, 1, &l, nullptr)); CK(zeCommandQueueSynchronize(q, UINT64_MAX));
    const double w = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / n;
    if (r < 2) continue;
    reps.push_back(w);
    for (auto e : ev) { ze_kernel_timestamp_result_t t; CK(zeEventQueryKernelTimestamp(e, &t)); ks.push_back(double((t.global.kernelEnd - t.global.kernelStart) & mask) * ts_ns * 1e-3); }
  }
  std::sort(ks.begin(), ks.end()); std::sort(reps.begin(), reps.end());
  std::printf("%-58s copies %3u: kernel %.2f us (p10 %.2f p90 %.2f), wall %.2f us a launch\n", (std::string(argv[1]).substr(std::string(argv[1]).rfind('/') + 1) + "@" + argv[2]).c_str(), copies,
              ks[ks.size() / 2], ks[ks.size() / 10], ks[ks.size() * 9 / 10], reps[reps.size() / 2]);
  return 0;
}
