// T006 (lean2bean) P-030: how many work-groups of each verify-list kernel the card holds at once, from the kernel's
// own binary (iais's /opt/b70/build/kernels/*.bin): zeKernelSuggestMaxCooperativeGroupCount at the launch's group
// size (it counts the GRF mode, SLM and barriers), with the kernel's properties (SIMD width, SLM, private/spill).
// rounds = ceil(grid / resident): a grid above one round runs a second wave of work-groups on the freed slots.
// Build: g++ -O2 -std=c++20 t006_occ.cc -lze_loader -o t006_occ
// Usage: ZE_AFFINITY_MASK=0 t006_occ SPEC...   SPEC = file.bin[@kernel]:wg:grid  (no @kernel: every kernel in it)
#include <level_zero/ze_api.h>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#define CK(x) do { ze_result_t r_ = (x); if (r_) { std::printf("%s -> 0x%x (line %d)\n", #x, r_, __LINE__); std::exit(1); } } while (0)

int main(int argc, char** argv) {
  CK(zeInit(ZE_INIT_FLAG_GPU_ONLY));
  uint32_t nd = 0; CK(zeDriverGet(&nd, nullptr));
  std::vector<ze_driver_handle_t> drv(nd); CK(zeDriverGet(&nd, drv.data()));
  uint32_t ndev = 0; CK(zeDeviceGet(drv[0], &ndev, nullptr));
  std::vector<ze_device_handle_t> devs(ndev); CK(zeDeviceGet(drv[0], &ndev, devs.data()));
  ze_device_handle_t dev = devs[0];
  ze_device_properties_t dp{ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES}; CK(zeDeviceGetProperties(dev, &dp));
  ze_device_compute_properties_t cp{ZE_STRUCTURE_TYPE_DEVICE_COMPUTE_PROPERTIES}; CK(zeDeviceGetComputeProperties(dev, &cp));
  std::printf("%s: %u slices x %u cores x %u EUs x %u threads, SIMD %u; max SLM %u B a group\n", dp.name, dp.numSlices,
              dp.numSubslicesPerSlice, dp.numEUsPerSubslice, dp.numThreadsPerEU, dp.physicalEUSimdWidth, cp.maxSharedLocalMemory);
  ze_context_desc_t cd{ZE_STRUCTURE_TYPE_CONTEXT_DESC}; ze_context_handle_t ctx; CK(zeContextCreate(drv[0], &cd, &ctx));
  std::printf("%-62s %5s %6s %4s %6s %6s %6s %6s %6s\n", "kernel", "wg", "grid", "simd", "slm", "priv", "spill", "resid", "rounds");
  for (int a = 1; a < argc; ++a) {
    std::string s = argv[a];
    const size_t c2 = s.rfind(':'), c1 = s.rfind(':', c2 - 1);
    const uint32_t wg = std::stoul(s.substr(c1 + 1, c2 - c1 - 1)), grid = std::stoul(s.substr(c2 + 1));
    std::string file = s.substr(0, c1), only;
    if (const size_t at = file.find('@'); at != std::string::npos) { only = file.substr(at + 1); file = file.substr(0, at); }
    std::ifstream f(file, std::ios::binary);
    if (!f) { std::printf("%s: cannot open\n", file.c_str()); continue; }
    std::vector<uint8_t> bin((std::istreambuf_iterator<char>(f)), {});
    ze_module_desc_t md{ZE_STRUCTURE_TYPE_MODULE_DESC};
    md.format = ZE_MODULE_FORMAT_NATIVE; md.inputSize = bin.size(); md.pInputModule = bin.data();
    ze_module_handle_t mod;
    if (zeModuleCreate(ctx, dev, &md, &mod, nullptr)) { std::printf("%s: module create failed\n", file.c_str()); continue; }
    uint32_t nk = 0; CK(zeModuleGetKernelNames(mod, &nk, nullptr));
    std::vector<const char*> names(nk); CK(zeModuleGetKernelNames(mod, &nk, names.data()));
    const std::string base = file.substr(file.rfind('/') + 1);
    for (const char* n : names) {
      if (!only.empty() && only != n) continue;
      ze_kernel_desc_t kd{ZE_STRUCTURE_TYPE_KERNEL_DESC}; kd.pKernelName = n;
      ze_kernel_handle_t k; CK(zeKernelCreate(mod, &kd, &k));
      ze_kernel_properties_t kp{ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES}; CK(zeKernelGetProperties(k, &kp));
      uint32_t resid = 0;
      const ze_result_t r1 = zeKernelSetGroupSize(k, wg, 1, 1);
      const ze_result_t r2 = r1 ? r1 : zeKernelSuggestMaxCooperativeGroupCount(k, &resid);
      const std::string label = base.substr(0, base.size() - 4) + "@" + n;
      if (r2) { std::printf("%-62s %5u  error 0x%x\n", label.c_str(), wg, r2); continue; }
      std::printf("%-62s %5u %6u %4u %6u %6u %6u %6u %6u\n", label.c_str(), wg, grid, kp.maxSubgroupSize, kp.localMemSize,
                  kp.privateMemSize, kp.spillMemSize, resid, resid ? (grid + resid - 1) / resid : 0);
    }
  }
  return 0;
}
