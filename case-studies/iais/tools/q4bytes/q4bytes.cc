// Per-component read/token bytes for Qwen4-35B-A3B, one card and a tp card, from iais's own layout functions.
#include <cstdio>
#include <fstream>
#include <sstream>
#include "common/json.h"
#include "loader/qwen4exp_layout.h"
#include "model/qwen4exp.h"
using namespace loader;
static void dump(const char* tag, const model::Qwen4ExpDesc& d, const model::Qwen4ExpDesc& full) {
  size_t hc = 0, gdn_proj = 0, gdn_small = 0, qsa_proj = 0, qsa_small = 0, router = 0, routed = 0, shared = 0, ple = 0;
  for (uint32_t l = 0; l < d.layers; ++l) {
    Q4LayerBytes b = q4_layer_bytes(d, l);
    hc += b.hc_attn + b.hc_mlp; gdn_proj += b.gdn_qkvz + b.gdn_ab + b.gdn_out; gdn_small += b.gdn_small;
    qsa_proj += b.qsa_qkvg + b.qsa_idx + b.qsa_o; qsa_small += b.qsa_small; router += b.router;
    routed += size_t(d.top_k) * (q4_gate_up_block_bytes(d) + q4_down_block_bytes(d)); shared += b.shared(); ple += b.ple;
  }
  size_t mixer = q4_final_mixer_bytes(full), head = q4_lm_head_bytes(d, true);
  size_t tot = hc + gdn_proj + gdn_small + qsa_proj + qsa_small + router + routed + shared + ple + mixer + head;
  std::printf("%s hc %zu gdn_proj %zu gdn_small %zu qsa_proj %zu qsa_small %zu router %zu routed %zu shared %zu ple %zu final_mixer %zu lm_head_i8 %zu TOTAL %zu\n",
              tag, hc, gdn_proj, gdn_small, qsa_proj, qsa_small, router, routed, shared, ple, mixer, head, tot);
  std::printf("%s per_expert_gate_up %zu per_expert_down %zu top_k %u layers %u\n", tag, q4_gate_up_block_bytes(d),
              q4_down_block_bytes(d), d.top_k, d.layers);
}
int main(int argc, char** argv) {
  std::ifstream f(argv[1]); std::stringstream s; s << f.rdbuf();
  auto cfg = common::json::parse(s.str());
  model::Q4Forms forms{};
  model::Qwen4ExpDesc one = model::qwen4exp_desc(cfg, forms);
  dump("one", one, one);
  dump("tp0", model::q4_tp_card(one, 0), one);
  dump("tp1", model::q4_tp_card(one, 1), one);
}
