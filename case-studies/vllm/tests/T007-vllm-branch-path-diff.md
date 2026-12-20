# T007 - custom vLLM branch path comparison (2026-12-19)

Compared `<vllm-src>` at `f943c94721` directly with
`<custom-vllm-src>` at `f95a12e` plus uncommitted edits to
`host_offload.py` (prefill timing) and `xpu_worker.py` (allocator setup). Those
edits do not touch the cited runner selection or `load_weights` path.

## Source result

- Upstream selects `GPUModelRunner` in `vllm/v1/worker/gpu_worker.py:679-687`.
- Custom selects `XPUModelRunner` in `vllm/v1/worker/xpu_worker.py:229-232`.
- Custom `XPUModelRunner` inherits `GPUModelRunner` and defines no
  `execute_model` override (`xpu_model_runner.py:13-22`).
- Both resolve execution to `vllm/v1/worker/gpu/model_runner.py`: upstream
  `execute_model` at line 1962, custom at line 1875.
- The `compute_slot_mappings` excerpts at `vllm/v1/worker/gpu/block_table.py:242-273`
  are byte-identical. The `csrc/cache_kernels.cu:270-300` excerpts are also
  byte-identical, including slot decoding at lines 283-284.
- Upstream uses `vllm/models/mistral/mistral5/nvidia/model.py`;
  custom uses `vllm/models/mistral/mistral_large5/nvidia/model.py`.
- Upstream `load_weights` returns directly (`mistral5/nvidia/model.py:1008-1009`).
  Custom appends `host_offload.apply(self)` (`mistral_large5/nvidia/model.py:1016-1022`).
- Custom `model_executor/model_loader/utils.py:213-217` invokes the optional
  `xpu_after_weights_processed` hook; upstream has no corresponding hook after
  `finalize_model_weights` at line 288.
- Whole-file hashes are not equal, so the proof does not claim whole-file or
  whole-revision identity.

## Lean proof

Artifact: `Lean/Lean2Bean/VllmSlotEncoding/BranchDiff.lean`.

The model proves:
- `skill_locates_branch_path_divergence`: first runner-path difference is
  runner selection.
- `custom_branch_paths_differ`: the runner paths are not vacuously equal.
- `paths_converge_before_model_execution`: execution and later steps converge.
- `slot_path_suffix_shared`: slot mapping and cache decoding share a suffix.
- `identical_paths_have_no_difference`: locator sanity check.
- `skill_locates_custom_load_path_divergence`: first load-path difference is
  the appended host-offload step.
- `custom_load_path_appends_host_offload`: custom load path is upstream plus
  `hostOffloadApply`.
- `runner_source_paths_differ` and `model_source_paths_differ`: source paths
  differ at the identified locations.
- `slot_source_paths_match` and `execute_source_paths_match`: shared relative
  source paths for slot mapping and execution.

Verification:
- `lake build Lean2Bean.VllmSlotEncoding.BranchDiff`: success, 4 jobs.
- All eleven `#print axioms` results: no axioms.
- Source assertions: 7/7 PASS. An initial content-based path assertion was
  corrected to compare the actual paths.
- `lake build Lean2Bean`: regression build success, 18451 jobs; existing linter
  warnings only.

## Boundary

This is a source-path and finite path-shape proof. It is not a runtime output
hash check, a proof that both backends execute the same CUDA kernel, an E-gate
proof, a P-gate proof, a microbenchmark, or a speed claim.

## Review (2026-12-20): what the proof adds over `diff`

Reviewed under skill v2.1.0. `scripts/leancheck.py` **fails** `BranchDiff.lean`: no theorem has a
parameter. Every statement is `decide`/`rfl` over step lists and path strings copied by hand from
the source, so the proof restates the diff in Lean syntax. Lean checks the transcription is
self-consistent; it does not check the transcription against the code, and it quantifies over nothing
the code varies. The source findings above (runner selection, the host-offload step, the shared
slot-mapping excerpt) stand as code reading. They are not Lean results.

What would make Lean useful on this comparison:
- The divergences that matter are behavioural. Examples: does `host_offload.apply` leave the
  weights bit-identical to the upstream load, and does the shared `compute_slot_mappings` path stay
  safe for every slot under the custom allocator? Those claims range over all inputs. The
  slot-mapping half already has one: `Bits.lean` (T006) proves the round-trip for every 64-bit
  block, offset and size within the no-wrap domain.
- A next step is a B-gate or E-gate on the code the custom branch adds, with a mutant, rather than a
  model of which files call which.
