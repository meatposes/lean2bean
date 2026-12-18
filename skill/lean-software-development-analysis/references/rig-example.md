# Example rig description (the reference rig of `case-studies/iais`)

Write one of these for your own rig; numbers measured on a different topology are not comparable.

Measured from sysfs/lspci on 2026-12-15 at idle. Re-check under load: link speed can drop when idle (ASPM), but the switch's own max cannot.

## GPUs

| Name | PCI BDF | SKU | Root port | Use in the case study |
|---|---|---|---|---|
| GPU0 | 0000:1d:00.0 | Arc Pro B70 | 17:00.0 | iais, TP pair with GPU1 (`ZE_AFFINITY_MASK=0,1`) |
| GPU1 | 0000:21:00.0 | Arc Pro B70 | 17:00.0 | iais |
| GPU2 | 0000:25:00.0 | Arc Pro B70 | 17:00.0 | other workload, not measured (`ZE_AFFINITY_MASK=2,3`) |
| GPU3 | 0000:29:00.0 | Arc Pro B70 | 17:00.0 | other workload, not measured |
| GPU4 | 0000:3f:00.0 | Arc Pro B50 | 3a:00.0 | other workload, not measured |

GPUn is the host Level Zero index. Verified with `sycl-ls --verbose`: the device UUIDs embed the BDF (`…-1d00-…` = 1d:00.0), and the order is BDF-ascending. The BMC VGA at 03:00.0 (`ast`) is not a compute GPU.

### Measuring the right card

Pin the target card before the run, from the workload's own config:
1. **Host GPUn the workload runs on** = its container's `ZE_AFFINITY_MASK` / `ONEAPI_DEVICE_SELECTOR` entry, mapped through the host table above. Inside a masked container the indices restart at 0, so a container masked to `2,3` sees host GPU2 as `level_zero:0`.
2. **Select the counters for that same host GPUn.** A Level Zero metrics tool's `device N` follows host Level Zero order, so it matches the table. DRM `cardN` does not (card0 is the BMC). Use the table, never the raw cardN.
3. **Record the mapping** (GPUn + PCI address + mask) in the calibration file and the ledger entry before measuring.

For a benchmark we write ourselves, select the device explicitly and log its UUID at startup. The UUID contains the PCI address, so the log itself proves which card ran.

GPU clock (GPU0): min 1200 MHz, max 2800 MHz.

## PCIe topology (the important part)

```
Skylake-E root port 17:00.0 (Gen3 x16) ── PLX PEX9781 (Gen3) upstream 18:00.0 x16
          ├─ 19:08.0 x16 Gen3 ── B70 card switch 1b:00.0 (cap Gen5 x16, trained Gen3 x16) ── 1d:00.0
          ├─ 19:0c.0 x16 Gen3 ── B70 card switch 1f:00.0 (cap Gen4 x16 reported, trained Gen3 x16) ── 21:00.0
          ├─ 19:10.0 x16 Gen3 ── B70 23:00.0 ── 25:00.0
          └─ 19:14.0 x16 Gen3 ── B70 27:00.0 ── 29:00.0
Skylake-E root port 3a:00.0 (Gen3 x16) ── PLX PEX9781 3b:00.0 x16 Gen3 ── 3c:04.0 ── B50 card switch 3d:00.0 (cap Gen5 x8) ── 3f:00.0
```

What follows:
- **Each B70's host link is at most Gen3 x16**: ~15.75 GB/s line rate, ~13 GB/s practical per direction. That is not the Gen5 x16 (~64 GB/s) on the datasheet.
- **All four B70s share one Gen3 x16 uplink to the CPU.** Simultaneous host↔device traffic from several GPUs divides ~13 GB/s between them.
- **GPU↔GPU traffic between B70s can stay inside the PEX9781**, if peer-to-peer is enabled and used. If it is not, it bounces through host memory and crosses the shared uplink twice. Which path TP all-reduce actually takes (P2P vs host-staged, CCL/oneCCL settings) is an **open question; measure it first**.
- **The B50 is on its own root port (3a:00.0, Gen3 x16).** It does not share the B70s' uplink. Its ceiling is Gen3 at the card's x8 maximum: ~7.9 GB/s line, ~6.5 GB/s practical per direction.
- **Per-hop sysfs link width and speed are not a limit reading.** Card-internal ports (1c:01.0, 20:01.0, …, 3e:01.0) report 2.5 GT/s x1, and an idle hop can show x1 (e.g. 3c:04.0 → 3d:00.0). Those are artifacts of the reading or of idle power states. Reason from the root port and the switch generation, then **measure H2D/D2H under load**. Only the measured bandwidth goes into a calibration vector.

## Datasheet values (UNVERIFIED, bootstrap only; calibration overrides)

| | Arc Pro B70 | Arc Pro B50 |
|---|---|---|
| Arch | Xe2 (BMG-G31), 32 Xe-cores | Xe2 (BMG-G21), 16 Xe-cores |
| VRAM | 32 GB GDDR6, 256-bit | 16 GB GDDR6, 128-bit |
| VRAM BW | ~608 GB/s | ~224 GB/s |
| Host link (card) | PCIe 5.0 x16 | PCIe 5.0 x8 |
| Host link (this rig) | Gen3 x16 via PEX9781, shared uplink, root 17:00.0 | Gen3 x8 (card max) via PEX9781, root 3a:00.0 |

These numbers are from memory, not a fetched source. Fetch Intel's spec pages and record them in SOURCES.md before you quote them in a report. XMX per-clock rates on Xe2 must also be fetched or measured; the Alchemist numbers in KEY_CONCEPTS.md do not apply.

## Software (2026-12-15)

- Kernel 7.0.0-48-generic, `xe` driver
- compute-runtime (libze-intel-gpu1 / intel-opencl-icd) 26.27.39122.11; Level Zero loader 1.34.0
- oneAPI 2026.1 (VTune 2026.2 in the tree; Advisor not installed)
- Lean 4.37.0-rc2 (matches Mathlib's pin), Mathlib rev `6111d4cc` pinned in `Lean/lake-manifest.json`

## Measurement sources

- **Level Zero metrics** (the reference rig used xmxmon, a local exporter): per device `GPU_BUSY`, `XVE_ACTIVE`, `XVE_THREADS_OCCUPANCY_ALL`, `XVE_INST_EXECUTED_XMX_{INT2,INT4,INT8,FP16,BF16}`, `GPU_MEMORY_BYTE_{READ,WRITE}`, `AvgGpuCoreFrequencyMHz`.
- **Power and temperature**: hwmon for the xe cards (node-exporter or direct sysfs).
- **VTune** (`/opt/intel/oneapi/vtune`): gpu-offload and gpu-hotspots, for offline launches only.
- **Application-level**: tok/s, TTFT and ITL from the serving framework's benchmark (vLLM `benchmark_serving`, or the iais scripts). That is the metric the user cares about. Hardware counters explain it; they do not replace it.
