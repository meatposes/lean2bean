# Case study: iais on two Arc Pro B70s

**Target:** [iais (intel-arc-inference-server)](https://github.com/urakozz/intel-arc-inference-server), serving Qwen4-35B-A3B (W4A16 g64) with tensor parallelism over two Arc Pro B70s, using DFlash speculative decoding and an int8 KV cache in the served configuration.

**Rig:** 4× Arc Pro B70 behind a PLX PEX9781 Gen3 switch (one shared Gen3 x16 uplink), `xe` driver, compute-runtime 26.40 in the container. The full topology is in `../../skill/lean-software-development-analysis/references/rig-example.md`.

**Period:** 2026-12-15 to 2026-12-20. This folder keeps the original project layout, so relative paths in the write-ups resolve from here.

## Reading order

| file | what |
|---|---|
| `tests/T001-tp-decode-scaling.md` | First run (skill v1.1). Decode scaling from one card to TP=2. P-001 predicted 204.8 tok/s with interval [174.6, 215.5]; we measured 198.1 (HIT). Hyper-connections replicated on both cards are the largest lever. |
| `tests/T002-served-verify.md` | The served path. The side-thread polling (+1.4% at one request) is the only speed gain in T001–T003, and it came without a model. |
| `tests/T003-verify-list-model.md` | Modelling the 8-row verify list: 8 predictions, about 10 builds, no gain. |
| `tests/T003-SKILL-HANDOFF.md` | Why T003 failed as a process, and the skill v1.2.0 gates that came out of it. |
| `tests/T004-SKILL-HANDOFF.md` | The change of purpose: Lean for correctness gates, measurement for speed (skill v2.0.0). |
| `tests/T005-correctness-gates.md` | First run under v2.0.0: B-gate (bit routines), P-gate (mailbox and wire protocols) and the serial-path model. Findings include `rne_bf16`'s NaN behaviour and the wire's dependence on hardware ordering (A-020). |
| `tests/T008-branch-comparison.md` | Branch comparison (skill v2.0.0) and its review under v2.1.0: the proofs built with clean axioms but did not certify the branches' bitwise claims. The worked example behind `leancheck.py`. |
| `PREDICTIONS.md` | Every prediction, registered before measurement, with results appended. P-001's block is never edited. |
| `ASSUMPTIONS.md` | Hardware and compiler assumptions, with how each was validated or falsified. |
| `DEAD_ENDS.md` | What didn't work, and why. |
| `Lean/Lean2Bean/Iais/` | The proofs. `Bits` = B-gate; `ProtoMail`, `ProtoWire` = P-gate; `TpDecode`, `VerifyList`, `CritPath`, `CritKernels`, `Fusion` = performance models (some theorems are deprecated as falsified; see G6 in the skill). |
| `calibration/` | Calibration vectors (key = machine, driver, toolchain, workload class). |
| `bench/` | Microbenchmark sources, prediction scripts and probe/window wrappers. `bench/runs/` holds the raw logs the verdicts cite. |
| `research/t005/` | T005 working notes, including the measurement-agent briefs. |
| `PROJECT-README.md` | The original project README (its status lines are historical). |

Later work (iais T006, predictions P-027 to P-038) is recorded in `PREDICTIONS.md` and `ASSUMPTIONS.md`, but it has no write-up in `tests/` yet. The vLLM work numbered T006/T007 lives in `../vllm/`.

## Placeholders

Site-specific values were replaced:

| placeholder | meaning |
|---|---|
| `<repo>/case-studies/iais` | this folder (originally the project root) |
| `<iais-src>` | an iais checkout (with the local `l2b-opt` branch) |
| `<iais-deploy>` | the iais deployment directory (compose/up scripts) |
| `<model-dir>`, `<hf-cache>` | the quantized model export and the Hugging Face cache |
| `<qwen4-tools>` | a local helper project (the `ccload*.py` workload generator reads `wl.py` from it; not published) |
| `<agent-profile>`, `<agent-data>`, `<agent-session>` | the measurement agent's profile, data directory and session ids |
| `<elan-home>`, `<home>`, `<storage>`, `<scratch>`, `<lan-host>` | local toolchain, home, storage, scratch paths and LAN addresses |
| `the rig`, `a second host` | the GPU host, and the monitoring host |
| `iais-serve`, `vllm-serve`, `other-svc` | local container names |

`xmxmon`, named in logs and notes, is a local Level Zero metrics exporter. Any Level Zero metrics tool can stand in for it.

## Reproducing

- **Proofs:** `cd Lean && lake exe cache get && lake build Lean2Bean`. No GPU needed.
- **Microbenchmarks:** build the sources in `bench/` with oneAPI `icpx` (SYCL) or `ocloc` + Level Zero. Each binary logs the device UUID it ran on.
- **Engine runs:** build iais from upstream. The wrappers (`bench/*.sh`) show the exact `b70-decode` / server arguments used; set the placeholders for your machine.
