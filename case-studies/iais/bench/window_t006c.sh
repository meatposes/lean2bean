#!/bin/bash
# T006 window C: P-030 occupancy (iais's kernel binaries), P-028 DPAS latency, P-029 after-crossing; GPU0+1, iais-serve restored after.
cd <repo>/case-studies/iais/bench
docker inspect iais-serve --format '{{.Config.Image}} {{json .Config.Cmd}} {{json .Config.Env}}' | sha256sum > runs/iais-serve-inspect.snapshot
K=/tmp/t006k; rm -rf $K; mkdir -p $K
cid=$(docker create iais:1.9.1-l2b4); docker cp $cid:/opt/b70/build/kernels/. $K/ ; docker rm $cid > /dev/null
docker stop -t 80 iais-serve > /dev/null
trap "./q4probe.sh --restore > runs/t006c-restore.log 2>&1; cat runs/t006c-restore.log; rm -rf $K" EXIT
L=runs/t006c-$(date -u +%Y%m%dT%H%M%SZ).log
ZE_AFFINITY_MASK=0 timeout 120 ./t006_occ \
  $K/q4_hc_combine_norm_M8_Y_D2048L256.bin:256:32 $K/q4_hc_combine_norm_M8_E_D2048L256.bin:256:32 \
  $K/q4_hc_down_i8_M8_N272_KS32_A_R4_D2048L256.bin:512:34 $K/q4_hc_down_i8_M8_N256_KS32_A_R4_D2048L256.bin:512:32 \
  $K/q4_hc_up_mix_M8_Q8_B_KR8_A_D2048L256.bin:512:128 $K/q4_hc_up_mix_M8_I_Q8_B_KR8_A_D2048L256.bin:512:128 \
  $K/q4_hc_up_mix_M8_Q8_B_KR8_A.bin:512:128 \
  $K/gemm_sm_M8_K2048_N6144_S1_L0_ko_mg_g256_b2d.bin:256:192 $K/gemm_sm_M8_K2048_N4608_S2_L0_ko_mg_b2d.bin:256:288 \
  $K/gemm_sm_i8w_M8_K2048_N124160.bin:64:1940 $K/gemm_sm_M8_K2048_N2048_S1_L0_wg_mg_b2d_tp.bin:256:64 \
  $K/gemv_bf16_M8_K2048_N128_C16_S16.bin:256:2 $K/gemv_bf16_M8_K2048_N272_C16_S16.bin:256:17 \
  $K/gemv_bf16_M8_K2048_N640_C16_S16.bin:256:40 $K/gemv_bf16_M8_K2048_N10240.bin:64:160 \
  $K/gdn_step_defer_M8_GK8V16_G1.bin:256:32 $K/prep_gated_head_M8_GK8V16_SIG.bin:128:128 \
  $K/tp_cross_M8_K2048_G16_S1_X_R0_sum_W32.bin:256:128 $K/tp_argmax_M8_N124160_U124160_B0.bin:256:976 \
  $K/q4_route_M8_E256_T8_N272_L256.bin:256:8 \
  $K/q4_moe_M8_E256_T8_D2048_I256_SH4_TBL_U_PL.bin:256:576 $K/q4_moe_M8_E256_T8_D2048_I256_SH4_TBL_U_PL.bin:144:1024 \
  $K/attn_prep_M8_Q8KV1_KV8.bin:256:72 \
  $K/q4_qsa_M8_T512_W1024_PF_I4H_LD640.bin:128:40 $K/q4_qsa_M8_T512_W1024_PF_I4H_LD640.bin:256:64 \
  $K/q4_qsa_M8_T512_W1024_PF_I4H_LD640.bin:1024:128 \
  $K/q4_qsa_attn_M8_T32_Q8KV1_KV8_DP.bin:256:256 $K/tap_mean_H2048_HC1.bin:256:64 \
  $K/q4_ple_gather_M8_BF16_PF_D2048P16x128.bin:128:128 $K/q4_pf_ple_C8_D2048P16x128.bin:256:32 \
  $K/embed_gather_M8_D2048.bin:256:8 > $L 2>&1; echo "occ exit $?" >> $L
ZE_AFFINITY_MASK=0,1 timeout 300 ./t006 t006_bmg.bin 15 >> $L 2>&1; echo "t006 exit $?" >> $L
echo "-> $L"; cat $L
