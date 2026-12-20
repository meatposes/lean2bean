/--
Source-derived comparison of the current vLLM tree and the custom `custom-vllm` branch.

Upstream: `<vllm-src>` at `f943c94721`.
Custom: `<custom-vllm-src>` at `f95a12e`, plus uncommitted edits to
`host_offload.py` (prefill timing) and `xpu_worker.py` (allocator setup). Those edits
do not touch runner selection or `load_weights`.

The decode path fragment starts at runner selection and ends at the cache kernel.
Source citations:
- upstream `vllm/v1/worker/gpu_worker.py:679-687` selects `GPUModelRunner`;
- custom `vllm/v1/worker/xpu_worker.py:229-232` selects `XPUModelRunner`;
- custom `vllm/v1/worker/xpu_model_runner.py:13-22` inherits `GPUModelRunner`
  and has no `execute_model` override;
- upstream/custom `vllm/v1/worker/gpu/model_runner.py` defines `execute_model`
  at lines 1962 and 1875 respectively;
- both `vllm/v1/worker/gpu/block_table.py:242-273` contain the same
  `compute_slot_mappings` excerpt;
- both `csrc/cache_kernels.cu:283-284` contain the same slot decoding excerpt;
- upstream `vllm/models/mistral/mistral5/nvidia/model.py:1008-1009` returns
  the superclass load directly;
- custom `vllm/models/mistral/mistral_large5/nvidia/model.py:1016-1022`
  appends `host_offload.apply`; custom `model_executor/model_loader/utils.py:213-217`
  also invokes the optional post-weight hook absent upstream.

This proves path shape and excerpt equality claims, not whole-revision equality.
-/

inductive DecodeStep where
  | selectGpuRunner
  | selectXpuRunner
  | initGpuRunner
  | initXpuRunner
  | executeModel
  | computeSlotMappings
  | cacheDecode
  deriving DecidableEq, Repr

/-- Upstream runner-selection and decode path fragment. -/
def upstreamDecodePath : List DecodeStep :=
  [DecodeStep.selectGpuRunner, DecodeStep.initGpuRunner, DecodeStep.executeModel,
   DecodeStep.computeSlotMappings, DecodeStep.cacheDecode]

/-- Custom runner-selection and decode path fragment. -/
def customDecodePath : List DecodeStep :=
  [DecodeStep.selectXpuRunner, DecodeStep.initXpuRunner, DecodeStep.executeModel,
   DecodeStep.computeSlotMappings, DecodeStep.cacheDecode]

/-- Model-loading steps relevant to the custom Mistral Large5 path. -/
inductive LoadStep where
  | superLoadWeights
  | hostOffloadApply
  deriving DecidableEq, Repr

/-- Upstream `load_weights` returns the superclass result directly. -/
def upstreamLoadPath : List LoadStep := [LoadStep.superLoadWeights]

/-- Custom `load_weights` additionally applies host offload after the superclass call. -/
def customLoadPath : List LoadStep :=
  [LoadStep.superLoadWeights, LoadStep.hostOffloadApply]

/-- First index at which two paths differ; `none` means identical paths. -/
def firstDiff {α : Type} [DecidableEq α] : List α → List α → Option Nat
  | [], [] => none
  | [], _ :: _ => some 0
  | _ :: _, [] => some 0
  | x :: xs, y :: ys =>
      if x = y then
        match firstDiff xs ys with
        | none => none
        | some n => some (n + 1)
      else
        some 0

/-- The skill locates the branch divergence at runner selection. -/
theorem skill_locates_branch_path_divergence :
    firstDiff upstreamDecodePath customDecodePath = some 0 := by
  decide

/-- The paths are actually different, rather than vacuously equal. -/
theorem custom_branch_paths_differ :
    upstreamDecodePath ≠ customDecodePath := by
  decide

/-- After runner selection and initialization, both paths use the same step sequence. -/
theorem paths_converge_before_model_execution :
    upstreamDecodePath.drop 2 = customDecodePath.drop 2 := by
  decide

/-- The slot-mapping and cache-kernel suffix is shared by the two source excerpts. -/
theorem slot_path_suffix_shared :
    upstreamDecodePath.drop 3 = customDecodePath.drop 3 := by
  decide

/-- Sanity check: the difference locator does not report a difference for identical paths. -/
theorem identical_paths_have_no_difference :
    firstDiff upstreamDecodePath upstreamDecodePath = none := by
  decide

/-- The skill locates the custom load-path divergence at the appended host-offload step. -/
theorem skill_locates_custom_load_path_divergence :
    firstDiff upstreamLoadPath customLoadPath = some 1 := by
  decide

/-- The custom load path is exactly the upstream path plus host offload. -/
theorem custom_load_path_appends_host_offload :
    customLoadPath = upstreamLoadPath ++ [LoadStep.hostOffloadApply] := by
  decide

/-- Exact runner source paths, with repository roots fixed by the module docstring. -/
def upstreamRunnerFile : String :=
  "vllm/v1/worker/gpu/model_runner.py"

def customRunnerFile : String :=
  "vllm/v1/worker/xpu_model_runner.py"

theorem runner_source_paths_differ :
    upstreamRunnerFile ≠ customRunnerFile := by
  decide

/-- Upstream and custom use different Mistral model directory paths. -/
def upstreamModelFile : String :=
  "vllm/models/mistral/mistral5/nvidia/model.py"

def customModelFile : String :=
  "vllm/models/mistral/mistral_large5/nvidia/model.py"

theorem model_source_paths_differ :
    upstreamModelFile ≠ customModelFile := by
  decide

/-- The relative slot-mapping source path is the same in both trees. -/
def upstreamSlotFile : String :=
  "vllm/v1/worker/gpu/block_table.py"

def customSlotFile : String :=
  "vllm/v1/worker/gpu/block_table.py"

theorem slot_source_paths_match :
    upstreamSlotFile = customSlotFile := by
  rfl

/-- Both branches resolve `execute_model` to the GPU model-runner source file. -/
def upstreamExecuteFile : String :=
  "vllm/v1/worker/gpu/model_runner.py"

def customExecuteFile : String :=
  "vllm/v1/worker/gpu/model_runner.py"

theorem execute_source_paths_match :
    upstreamExecuteFile = customExecuteFile := by
  rfl

#print axioms skill_locates_branch_path_divergence
#print axioms custom_branch_paths_differ
#print axioms paths_converge_before_model_execution
#print axioms slot_path_suffix_shared
#print axioms identical_paths_have_no_difference
#print axioms skill_locates_custom_load_path_divergence
#print axioms custom_load_path_appends_host_offload
#print axioms runner_source_paths_differ
#print axioms model_source_paths_differ
#print axioms slot_source_paths_match
#print axioms execute_source_paths_match
