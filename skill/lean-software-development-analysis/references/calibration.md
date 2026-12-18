# Calibration: microbenchmarks and vector format

## Vector file

The file is `calibration/<key-slug>.json` in the project. The slug is a readable form of the key, for example `b70x2-tp2_xe-cr26.27_oneapi2026.1-vllmX_bandwidth`.

```json
{
  "key": {
    "machine_id": {"gpus": {"GPU0": "0000:1d:00.0", "GPU1": "0000:21:00.0"}, "sku": "Arc Pro B70", "tp": 2,
                    "topology": "PEX9781 Gen3 x16 shared uplink; P2P=<yes|no|unknown>"},
    "driver_version": {"xe": "kernel 7.0.0-48", "compute_runtime": "26.27.39122.11", "ze_loader": "1.34.0"},
    "toolchain_version": {"oneapi": "2026.1", "framework": "<vllm/ipex/torch-xpu build>"},
    "workload_class": "bandwidth"
  },
  "measured_at": "<ISO-8601 UTC>",
  "ttl_days": 30,
  "params": {
    "vram_read_bw_GBps":      {"measured": 0, "datasheet": 608, "ratio": 0, "spread_pct": 0, "bench": "stream-read"},
    "h2d_bw_GBps":            {"measured": 0, "datasheet": 15.75, "ratio": 0, "spread_pct": 0, "bench": "usm memcpy H2D 256MiB"},
    "d2h_bw_GBps":            {"measured": 0, "datasheet": 15.75, "ratio": 0, "spread_pct": 0, "bench": "usm memcpy D2H 256MiB"},
    "p2p_bw_GBps":            {"measured": 0, "datasheet": null, "ratio": null, "spread_pct": 0, "bench": "peer memcpy GPU0->GPU1"},
    "allreduce_busbw_GBps":   {"measured": 0, "datasheet": null, "ratio": null, "spread_pct": 0, "bench": "oneCCL allreduce, msg sweep"},
    "allreduce_latency_us":   {"measured": 0, "datasheet": null, "ratio": null, "spread_pct": 0, "bench": "oneCCL allreduce 8KiB"},
    "xmx_int8_Tops":          {"measured": 0, "datasheet": null, "ratio": null, "spread_pct": 0, "bench": "joint_matrix GEMM, large square"},
    "xmx_fp16_Tflops":        {"measured": 0, "datasheet": null, "ratio": null, "spread_pct": 0, "bench": "joint_matrix GEMM, large square"},
    "kernel_launch_us":       {"measured": 0, "datasheet": null, "ratio": null, "spread_pct": 0, "bench": "empty kernel loop"},
    "sustained_freq_MHz":     {"measured": 0, "datasheet": 2800, "ratio": 0, "spread_pct": 0, "bench": "xmxmon during the GEMM bench"}
  },
  "notes": ""
}
```

Only calibrate the parameters the current workload class needs. Leave the others at 0/null and say so in `notes`. A bandwidth-class decode study needs VRAM read BW, all-reduce, and launch latency. It does not need XMX peaks.

## Microbenchmarks

Build and run these with oneAPI `icpx -fsycl`. Keep the sources in `bench/` in the project so the runs can be repeated.

- **stream-read**: a read-only reduction over a ≥4 GiB USM device buffer. Sweep the work-group size and keep the best. Cross-check against xmxmon `GPU_MEMORY_BYTE_READ`.
- **USM memcpy H2D / D2H**: a pinned host buffer (`malloc_host`) to a device buffer, 256 MiB, ≥20 reps. Run each GPU alone, **then all four B70s at once**, to measure how much the shared Gen3 uplink slows each one.
- **Peer copy**: GPU0 → GPU1 device-to-device. Check whether P2P is used, through Level Zero `zeDeviceCanAccessPeer` or by xmxmon/PCIe counters showing host traffic. This settles the TP all-reduce path.
- **oneCCL all-reduce**: sweep message size from 4 KiB to 256 MiB, TP=2 on GPU0+GPU1. Fit `t(S) = α + S/β` and record both α (latency) and β (bus bandwidth).
- **joint_matrix GEMM**: one per precision. Query `matrix_combinations` first.
- **launch latency**: 10k empty kernels; time per launch.

Methodology: each benchmark selects its device explicitly and logs the device UUID, which contains the PCI address. Warm up first. Take the median of ≥5 runs and record the spread. Fix the GPU frequency if possible, or record it from xmxmon. Nothing else runs on the GPUs under test: check xmxmon `GPU_BUSY` ≈ 0 before starting, because vLLM may be serving on them. Pausing the serving stack needs the user's OK.
