// T006 P-031 (lean2bean): why hc_combine_norm runs ~1.5 us longer right after a card-to-card kernel (finish_mail,
// tp_sum) than after other kernels. Two cards, one context, one in-order queue and regular in-order list a card (as
// iais). Card 0's list: [first kernel] -> mini_combine (32 x 256, the combine's shape, reading y that the first kernel
// wrote), timed by a kernel timestamp on mini_combine only. Card 1 runs its side concurrently from a second thread.
// Cases (first kernel on card 0 | card 1):
//   A cross(mode 0: no crossing, writes y)            | idle
//   B cross(mode 3: send + wait, the real handshake)  | cross(mode 3), at the same time
//   C cross(mode 2: wait only; the peer's words land first) | cross(mode 1) run and finished BEFORE card 0 starts
//   D cross(mode 1: send only, no wait)               | idle
//   E cross(mode 0)                                   | push: 32 MB of stores into card 0's memory meanwhile
// Usage: ZE_AFFINITY_MASK=0,1 t006x BIN [reps=21]
#include <level_zero/ze_api.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <thread>
#include <vector>

#define CK(x) do { ze_result_t r_ = (x); if (r_) { std::printf("%s -> 0x%x (line %d)\n", #x, r_, __LINE__); std::exit(1); } } while (0)
static double med(std::vector<double> v) { std::sort(v.begin(), v.end()); return v.empty() ? -1 : v[v.size() / 2]; }

struct Card {
  ze_device_handle_t dev; ze_command_queue_handle_t q; ze_module_handle_t mod; ze_command_list_handle_t l;
  ze_event_pool_handle_t pool; ze_event_handle_t ev[2]; double ts_ns; uint64_t mask;
};
static ze_context_handle_t ctx;

int main(int argc, char** argv) {
  if (argc < 2) { std::printf("usage: t006x BIN [reps]\n"); return 1; }
  const int reps = argc > 2 ? std::atoi(argv[2]) : 21;
  CK(zeInit(ZE_INIT_FLAG_GPU_ONLY));
  uint32_t nd = 0; CK(zeDriverGet(&nd, nullptr));
  std::vector<ze_driver_handle_t> drv(nd); CK(zeDriverGet(&nd, drv.data()));
  uint32_t ndev = 0; CK(zeDeviceGet(drv[0], &ndev, nullptr));
  if (ndev < 2) { std::printf("needs two cards\n"); return 1; }
  std::vector<ze_device_handle_t> devs(ndev); CK(zeDeviceGet(drv[0], &ndev, devs.data()));
  ze_context_desc_t cd{ZE_STRUCTURE_TYPE_CONTEXT_DESC}; CK(zeContextCreate(drv[0], &cd, &ctx));
  std::ifstream f(argv[1], std::ios::binary);
  std::vector<uint8_t> bin((std::istreambuf_iterator<char>(f)), {});
  Card c[2];
  for (int i = 0; i < 2; ++i) {
    c[i].dev = devs[i];
    ze_device_properties_t dp{ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES}; CK(zeDeviceGetProperties(c[i].dev, &dp));
    c[i].ts_ns = dp.timerResolution < 1000 ? double(dp.timerResolution) : 1e9 / double(dp.timerResolution);
    c[i].mask = dp.kernelTimestampValidBits >= 64 ? ~0ull : ((1ull << dp.kernelTimestampValidBits) - 1);
    ze_command_queue_desc_t qd{ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC};
    qd.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS; qd.flags = ZE_COMMAND_QUEUE_FLAG_IN_ORDER;
    CK(zeCommandQueueCreate(ctx, c[i].dev, &qd, &c[i].q));
    ze_module_desc_t md{ZE_STRUCTURE_TYPE_MODULE_DESC};
    md.format = ZE_MODULE_FORMAT_NATIVE; md.inputSize = bin.size(); md.pInputModule = bin.data();
    CK(zeModuleCreate(ctx, c[i].dev, &md, &c[i].mod, nullptr));
    ze_command_list_desc_t ld{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC}; ld.flags = ZE_COMMAND_LIST_FLAG_IN_ORDER;
    CK(zeCommandListCreate(ctx, c[i].dev, &ld, &c[i].l));
    ze_event_pool_desc_t pd{ZE_STRUCTURE_TYPE_EVENT_POOL_DESC};
    pd.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE | ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP; pd.count = 2;
    CK(zeEventPoolCreate(ctx, &pd, 1, &c[i].dev, &c[i].pool));
    for (uint32_t e = 0; e < 2; ++e) {
      ze_event_desc_t ed{ZE_STRUCTURE_TYPE_EVENT_DESC}; ed.index = e;
      ed.signal = ZE_EVENT_SCOPE_FLAG_HOST; ed.wait = ZE_EVENT_SCOPE_FLAG_HOST;
      CK(zeEventCreate(c[i].pool, &ed, &c[i].ev[e]));
    }
  }
  const uint32_t lanes = 64 * 256;                  // finish_mail's grid: (8, 8) x 256
  const size_t push_words = size_t(8) << 20;        // 32 MB
  ze_device_mem_alloc_desc_t ad{ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC};
  void *box[2], *y[2], *o[2], *fail[2], *sink0;
  for (int i = 0; i < 2; ++i) {
    CK(zeMemAllocDevice(ctx, &ad, lanes * 4, 4096, c[i].dev, &box[i]));
    CK(zeMemAllocDevice(ctx, &ad, 32 * 2048 * 2, 4096, c[i].dev, &y[i]));
    CK(zeMemAllocDevice(ctx, &ad, 32 * 2048 * 2, 4096, c[i].dev, &o[i]));
    ze_host_mem_alloc_desc_t hd{ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC};
    CK(zeMemAllocShared(ctx, &ad, &hd, 64, 64, c[i].dev, &fail[i]));
    ((uint32_t*)fail[i])[0] = 0;
  }
  CK(zeMemAllocDevice(ctx, &ad, push_words * 4, 4096, c[0].dev, &sink0));
  for (int i = 0; i < 2; ++i) {   // zero the boxes
    const uint32_t z = 0;
    CK(zeCommandListAppendMemoryFill(c[i].l, box[i], &z, 4, lanes * 4, nullptr, 0, nullptr));
    CK(zeCommandListClose(c[i].l));
    CK(zeCommandQueueExecuteCommandLists(c[i].q, 1, &c[i].l, nullptr)); CK(zeCommandQueueSynchronize(c[i].q, UINT64_MAX));
    CK(zeCommandListReset(c[i].l));
  }
  auto kern = [&](int i, const char* n) {
    ze_kernel_desc_t kd{ZE_STRUCTURE_TYPE_KERNEL_DESC}; kd.pKernelName = n;
    ze_kernel_handle_t k; CK(zeKernelCreate(c[i].mod, &kd, &k)); return k;
  };
  auto setp = [](ze_kernel_handle_t k, uint32_t a, const void* v, size_t s) { CK(zeKernelSetArgumentValue(k, a, s, v)); };
  auto go = [&](int i, ze_kernel_handle_t k, uint32_t groups, uint32_t wg, ze_event_handle_t ev) {
    CK(zeKernelSetGroupSize(k, wg, 1, 1)); ze_group_count_t gc{groups, 1, 1};
    CK(zeCommandListAppendLaunchKernel(c[i].l, k, &gc, ev, 0, nullptr));
  };
  const uint32_t spin_limit = 20000000;
  // card i's list: cross(mode) [timed ev0] then, on card 0, mini_combine [timed ev1]; push instead of cross if push
  auto build = [&](int i, int mode, uint32_t it, bool reader, bool push) {
    CK(zeCommandListReset(c[i].l));
    if (push) {
      ze_kernel_handle_t k = kern(i, "push"); const uint32_t w = uint32_t(push_words);
      setp(k, 0, &sink0, 8); setp(k, 1, &w, 4); setp(k, 2, &it, 4);
      go(i, k, 256, 256, c[i].ev[0]);
    } else {
      ze_kernel_handle_t k = kern(i, "cross"); const uint32_t m = uint32_t(mode);
      setp(k, 0, &box[1 - i], 8); setp(k, 1, &box[i], 8); setp(k, 2, &y[i], 8); setp(k, 3, &m, 4);
      setp(k, 4, &it, 4); setp(k, 5, &spin_limit, 4); setp(k, 6, &fail[i], 8);
      go(i, k, 64, 256, c[i].ev[0]);
    }
    if (reader) {
      ze_kernel_handle_t r = kern(i, "mini_combine"); setp(r, 0, &y[i], 8); setp(r, 1, &o[i], 8);
      go(i, r, 32, 256, c[i].ev[1]);
    }
    CK(zeCommandListClose(c[i].l));
  };
  auto exec = [&](int i) { CK(zeCommandQueueExecuteCommandLists(c[i].q, 1, &c[i].l, nullptr)); CK(zeCommandQueueSynchronize(c[i].q, UINT64_MAX)); };
  auto span = [&](int i, int e) {
    ze_kernel_timestamp_result_t r; CK(zeEventQueryKernelTimestamp(c[i].ev[e], &r));
    return double((r.global.kernelEnd - r.global.kernelStart) & c[i].mask) * c[i].ts_ns * 1e-3;
  };
  auto reset_ev = [&]() { for (int i = 0; i < 2; ++i) for (int e = 0; e < 2; ++e) CK(zeEventHostReset(c[i].ev[e])); };
  struct Case { const char* name; int m0; int m1; int how; };   // how: 0 card 0 alone, 1 both at once, 2 card 1 first, 3 push
  const Case cases[] = {
    {"A no crossing (card 1 idle)                 ", 0, -1, 0},
    {"B send + wait, both cards at once (real)    ", 3, 3, 1},
    {"C wait only, the peer's words already landed", 2, 1, 2},
    {"D send only, no wait (card 1 idle)          ", 1, -1, 0},
    {"E no crossing, card 1 pushes 32 MB into card 0", 0, -1, 3},
  };
  uint32_t it = 1;
  std::printf("mini_combine (32 x 256) after card 0's first kernel; us, median of %d (first kernel's us in brackets)\n", reps);
  for (int pass = 0; pass < 2; ++pass)
    for (const Case& cs : cases) {
      std::vector<double> rd, fk;
      for (int r = 0; r < reps + 1; ++r, ++it) {
        reset_ev();
        build(0, cs.m0, it, true, false);
        if (cs.how == 0) { exec(0); }
        else if (cs.how == 1) { build(1, cs.m1, it, false, false); std::thread t([&] { exec(1); }); exec(0); t.join(); }
        else if (cs.how == 2) { build(1, cs.m1, it, false, false); exec(1); exec(0); }
        else { build(1, 0, it, false, true); std::thread t([&] { exec(1); }); exec(0); t.join(); }
        if (r) { rd.push_back(span(0, 1)); fk.push_back(span(0, 0)); }
      }
      std::printf("  pass %d  %s  %6.2f us  [%7.2f]  min %.2f max %.2f  fail %u/%u\n", pass, cs.name, med(rd), med(fk),
                  *std::min_element(rd.begin(), rd.end()), *std::max_element(rd.begin(), rd.end()),
                  ((uint32_t*)fail[0])[0], ((uint32_t*)fail[1])[0]);
    }
  return 0;
}
