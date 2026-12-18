// T006 window C (lean2bean): P-028, the bf16 DPAS latency (dependent chain) and issue rate (4 independent chains);
// P-029, whether a kernel that holds or touches a peer card's memory (iais's crossing kernels: tp_sum, finish_mail)
// makes the next kernel's reads of fresh data miss L2. Level Zero as iais uses it: one context, regular in-order lists
// on an in-order queue (l0/cmdlist.cc, l0/queue.cc).
// Build: g++ -O2 -std=c++20 t006.cc -lze_loader -o t006; ocloc compile -file t006.cl -device bmg-g31
//   -options "-cl-std=CL2.0" -output t006
// Usage: ZE_AFFINITY_MASK=0,1 t006 BIN [reps=15]   (the cross part needs both cards; the DPAS part runs on card 0)
#include <level_zero/ze_api.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iterator>
#include <vector>

#define CK(x) do { ze_result_t r_ = (x); if (r_) { std::printf("%s -> 0x%x (line %d)\n", #x, r_, __LINE__); std::exit(1); } } while (0)

static ze_context_handle_t ctx;
static ze_device_handle_t dev;
static ze_command_queue_handle_t q;
static double ts_ns;
static uint64_t ts_mask;
static ze_module_handle_t mod;

static ze_command_list_handle_t new_list() {
  ze_command_list_desc_t d{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC};
  d.flags = ZE_COMMAND_LIST_FLAG_IN_ORDER;
  ze_command_list_handle_t l;
  CK(zeCommandListCreate(ctx, dev, &d, &l));
  return l;
}
static void run(ze_command_list_handle_t l) {
  CK(zeCommandQueueExecuteCommandLists(q, 1, &l, nullptr));
  CK(zeCommandQueueSynchronize(q, UINT64_MAX));
}
static double med(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
static double span_us(ze_event_handle_t e) {
  ze_kernel_timestamp_result_t r; CK(zeEventQueryKernelTimestamp(e, &r));
  return double((r.global.kernelEnd - r.global.kernelStart) & ts_mask) * ts_ns * 1e-3;
}
static ze_kernel_handle_t kern(const char* name) {
  ze_kernel_desc_t kd{ZE_STRUCTURE_TYPE_KERNEL_DESC}; kd.pKernelName = name;
  ze_kernel_handle_t k; CK(zeKernelCreate(mod, &kd, &k)); return k;
}
template <class T> static void arg(ze_kernel_handle_t k, uint32_t i, const T& v) { CK(zeKernelSetArgumentValue(k, i, sizeof(T), &v)); }
static void launch(ze_command_list_handle_t l, ze_kernel_handle_t k, uint32_t groups, uint32_t wg, ze_event_handle_t ev = nullptr) {
  CK(zeKernelSetGroupSize(k, wg, 1, 1));
  ze_group_count_t gc{groups, 1, 1};
  CK(zeCommandListAppendLaunchKernel(l, k, &gc, ev, 0, nullptr));
}

int main(int argc, char** argv) {
  if (argc < 2) { std::printf("usage: t006 BIN [reps]\n"); return 1; }
  const int reps = argc > 2 ? std::atoi(argv[2]) : 15;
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
  std::printf("devices %u; card 0 %s, core clock %u MHz\n", ndev, dp.name, dp.coreClockRate);
  ze_context_desc_t cd{ZE_STRUCTURE_TYPE_CONTEXT_DESC}; CK(zeContextCreate(drv[0], &cd, &ctx));
  ze_command_queue_desc_t qd{ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC};
  qd.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS; qd.flags = ZE_COMMAND_QUEUE_FLAG_IN_ORDER;
  CK(zeCommandQueueCreate(ctx, dev, &qd, &q));
  std::ifstream f(argv[1], std::ios::binary);
  std::vector<uint8_t> bin((std::istreambuf_iterator<char>(f)), {});
  ze_module_desc_t md{ZE_STRUCTURE_TYPE_MODULE_DESC};
  md.format = ZE_MODULE_FORMAT_NATIVE; md.inputSize = bin.size(); md.pInputModule = bin.data();
  CK(zeModuleCreate(ctx, dev, &md, &mod, nullptr));
  ze_device_mem_alloc_desc_t ad{ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC};
  ze_host_mem_alloc_desc_t hd{ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC};
  void* out; CK(zeMemAllocDevice(ctx, &ad, 1 << 20, 64, dev, &out));
  ze_event_pool_desc_t pd{ZE_STRUCTURE_TYPE_EVENT_POOL_DESC};
  pd.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE | ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP; pd.count = 1;
  ze_event_pool_handle_t pool; CK(zeEventPoolCreate(ctx, &pd, 1, &dev, &pool));
  ze_event_desc_t ed{ZE_STRUCTURE_TYPE_EVENT_DESC};
  ed.signal = ZE_EVENT_SCOPE_FLAG_HOST; ed.wait = ZE_EVENT_SCOPE_FLAG_HOST;
  ze_event_handle_t ev; CK(zeEventCreate(pool, &ed, &ev));

  // ---------------- P-028: DPAS ----------------
  {
    const uint32_t n1 = 20000, n2 = 220000;
    const float s = 0.25f;
    auto per_step = [&](const char* name) {
      ze_kernel_handle_t k = kern(name);
      arg(k, 0, out); arg(k, 2, s);
      double t[2]; const uint32_t ns[2] = {n1, n2};
      for (int j = 0; j < 2; ++j) {
        arg(k, 1, ns[j]);
        ze_command_list_handle_t l = new_list(); launch(l, k, 1, 16, ev); CK(zeCommandListClose(l));
        std::vector<double> v;
        for (int r = 0; r < reps + 1; ++r) { CK(zeEventHostReset(ev)); run(l); if (r) v.push_back(span_us(ev)); }
        CK(zeCommandListDestroy(l)); t[j] = med(v);
      }
      return (t[1] - t[0]) * 1e3 / (n2 - n1);
    };
    std::printf("\nP-028 DPAS, ns a step (one sub-group of 16, median of %d)\n", reps);
    std::printf("  dpas bf16 k16 dependent chain      %.3f\n", per_step("dpas_chain16"));
    std::printf("  4 independent chains (4 DPAS/step) %.3f\n", per_step("dpas_ind4"));
    std::printf("  dpas -> fma dependent              %.3f\n", per_step("dpas_fma16"));
  }

  // ---------------- P-029: after a crossing kernel ----------------
  if (ndev < 2) { std::printf("\nP-029 skipped: one device\n"); return 0; }
  {
    ze_bool_t peer_ok = 0; CK(zeDeviceCanAccessPeer(devs[0], devs[1], &peer_ok));
    std::printf("\nP-029 card 0 -> card 1 peer access: %d\n", int(peer_ok));
    if (!peer_ok) return 0;
    const uint32_t lines = 4096, words = lines * 16;           // 256 KB, the combine's input footprint
    std::vector<uint32_t> perm(lines);
    for (uint32_t i = 0; i < lines; ++i) perm[i] = i;
    uint64_t sd = 88172645463325252ull;
    for (uint32_t i = lines - 1; i > 0; --i) { sd ^= sd << 13; sd ^= sd >> 7; sd ^= sd << 17; std::swap(perm[i], perm[sd % (i + 1)]); }
    std::vector<uint32_t> nx(words, 0);
    for (uint32_t i = 0; i < lines; ++i) nx[perm[i] * 16] = perm[(i + 1) % lines] * 16;
    void *src, *x, *local_side, *peer_side, *host_side, *big;
    const size_t big_bytes = size_t(256) << 20;
    CK(zeMemAllocDevice(ctx, &ad, words * 4, 4096, dev, &src));
    CK(zeMemAllocDevice(ctx, &ad, words * 4, 4096, dev, &x));
    CK(zeMemAllocDevice(ctx, &ad, 4096, 64, dev, &local_side));
    CK(zeMemAllocDevice(ctx, &ad, 4096, 64, devs[1], &peer_side));
    CK(zeMemAllocHost(ctx, &hd, 4096, 64, &host_side));
    CK(zeMemAllocDevice(ctx, &ad, big_bytes, 4096, dev, &big));
    {
      ze_command_list_handle_t l = new_list();
      CK(zeCommandListAppendMemoryCopy(l, src, nx.data(), words * 4, nullptr, 0, nullptr));
      CK(zeCommandListAppendMemoryCopy(l, x, nx.data(), words * 4, nullptr, 0, nullptr));
      const uint32_t z = 0;
      CK(zeCommandListAppendMemoryFill(l, local_side, &z, 4, 4096, nullptr, 0, nullptr));
      CK(zeCommandListAppendMemoryFill(l, big, &z, 4, big_bytes, nullptr, 0, nullptr));
      CK(zeCommandListClose(l)); run(l); CK(zeCommandListDestroy(l));
    }
    // a fresh kernel object a role, so one list's arguments never leak into another's
    auto writer = [&](void* side, uint32_t mode, uint32_t it) {
      ze_kernel_handle_t k = kern("writer");
      arg(k, 0, src); arg(k, 1, x); arg(k, 2, words); arg(k, 3, side); arg(k, 4, mode); arg(k, 5, it);
      return k;
    };
    auto chase = [&]() { ze_kernel_handle_t k = kern("chase1"); arg(k, 0, x); arg(k, 1, out); arg(k, 2, lines); return k; };
    auto touch = [&](void* side) { ze_kernel_handle_t k = kern("touch"); arg(k, 0, side); arg(k, 1, uint32_t(7)); return k; };
    auto evict = [&]() {
      ze_kernel_handle_t k = kern("evict"); const uint32_t n4 = uint32_t(big_bytes / 16);
      arg(k, 0, big); arg(k, 1, n4); arg(k, 2, out); return k;
    };
    struct Case { const char* name; std::function<void(ze_command_list_handle_t)> build; };
    const uint32_t WG = 256, G = 32;
    std::vector<Case> cases = {
      {"A writer(local side), chase                    ", [&](auto l) { launch(l, writer(local_side, 0, 1), G, WG); launch(l, chase(), 1, 16, ev); }},
      {"B writer(PEER side held, untouched), chase     ", [&](auto l) { launch(l, writer(peer_side, 0, 1), G, WG); launch(l, chase(), 1, 16, ev); }},
      {"C writer(PEER side, 1 store), chase            ", [&](auto l) { launch(l, writer(peer_side, 1, 1), G, WG); launch(l, chase(), 1, 16, ev); }},
      {"D writer(local, system fence + atomic), chase  ", [&](auto l) { launch(l, writer(local_side, 2, 1), G, WG); launch(l, chase(), 1, 16, ev); }},
      {"E writer(HOST side, 1 store), chase            ", [&](auto l) { launch(l, writer(host_side, 1, 1), G, WG); launch(l, chase(), 1, 16, ev); }},
      {"F writer(local), touch(PEER), chase            ", [&](auto l) { launch(l, writer(local_side, 0, 1), G, WG); launch(l, touch(peer_side), 1, 16); launch(l, chase(), 1, 16, ev); }},
      {"G writer(local), touch(local), chase           ", [&](auto l) { launch(l, writer(local_side, 0, 1), G, WG); launch(l, touch(local_side), 1, 16); launch(l, chase(), 1, 16, ev); }},
      {"H chase, chase (2nd timed; read-only, warm)    ", [&](auto l) { launch(l, chase(), 1, 16); launch(l, chase(), 1, 16, ev); }},
      {"I writer(local), evict 256 MB, chase (VRAM)    ", [&](auto l) { launch(l, writer(local_side, 0, 1), G, WG); launch(l, evict(), 1024, 256); launch(l, chase(), 1, 16, ev); }},
    };
    std::printf("chase of %u lines (256 KB, each line once) after the list's earlier kernels; us (median of %d), ns a hop\n", lines, reps);
    for (int pass = 0; pass < 2; ++pass)
      for (auto& c : cases) {
        ze_command_list_handle_t l = new_list(); c.build(l); CK(zeCommandListClose(l));
        std::vector<double> v;
        for (int r = 0; r < reps + 1; ++r) { CK(zeEventHostReset(ev)); run(l); if (r) v.push_back(span_us(ev)); }
        CK(zeCommandListDestroy(l));
        const double m = med(v);
        std::printf("  pass %d  %s %8.1f us  %6.1f ns/hop  (min %.1f max %.1f)\n", pass, c.name, m, m * 1e3 / lines,
                    *std::min_element(v.begin(), v.end()), *std::max_element(v.begin(), v.end()));
      }
  }
  return 0;
}
