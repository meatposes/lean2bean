<p align="center"><img src="assets/logo.webp" alt="lean2bean logo" width="220"></p>

<h1 align="center">lean2bean</h1>

A skill and a worked case study for **changing performance-critical GPU code under a correctness contract**, using Lean 4 + Mathlib for the correctness side and registered predictions plus A/B measurement for the speed side.

The short version of what we learned: **Lean does not find speed-ups.** Speed depends on how the hardware behaves, and every one of our wasted builds failed on a hardware assumption, not on a bug. What Lean is good at is making each optimization *safe to try cheaply*:
- proving a change keeps the output bit-identical;
- proving a card-to-card protocol can't lose a word or deadlock;
- proving that bit encodings and roundings are correct for every input.

The speed question is then settled by microbenchmarks and A/B runs. The skill went through four versions to get there, and the case study keeps the whole trail, misses included.

## Layout

| path | what |
|---|---|
| `skill/lean-software-development-analysis/` | The skill (v2.1.0): `SKILL.md`, `references/` and `scripts/leancheck.py`. Drop it into an agent's skills directory (Claude Code: `~/.claude/skills/`). |
| `skill/CHANGELOG.md` | v1.0 → v2.1.0 and why each change was made. |
| `case-studies/<target>/` | One folder per analysed codebase. Each one is self-contained: write-ups, ledgers, Lean proofs, benchmark sources, calibration and raw run logs. |
| `case-studies/iais/` | The first case study: [iais](https://github.com/urakozz/intel-arc-inference-server) serving Qwen4-35B-A3B on two Intel Arc Pro B70s with tensor parallelism. |
| `case-studies/vllm/` | Started: a B-gate on vLLM's KV slot encoding, and a branch comparison kept as the example of Lean that restates a diff. |
| `docs/` | Background research that isn't tied to one target: Lean on existing codebases, GPU performance models, Arc/SYCL/XMX, key concepts, sources. |

Why one folder per target: the ledgers, Lean model, calibration vectors and run logs only make sense together, for one codebase on one rig. A new analysis starts a new `case-studies/<target>/` with the same layout. Generic material lives in `skill/` and `docs/`.

## Using the skill

1. Copy `skill/lean-software-development-analysis` into your agent's skills directory.
2. Create `case-studies/<your-target>/`, using `case-studies/iais/` as the template (empty ledgers, a `Lean/` project pinned like ours).
3. Follow `SKILL.md`'s procedure. Its gates are hard stops:
   - B, P and E proofs before building;
   - hardware assumptions validated by microbenchmark before building;
   - predictions registered before measuring;
   - the model repaired after every miss.

## Validating or attacking our findings

What you can check without our hardware:
- **The proofs.** `cd case-studies/iais/Lean && lake exe cache get && lake build Lean2Bean`. Then `#print axioms` on any theorem. B-gate theorems may also show `<thm>._native.bv_decide.ax_*` (the compiled LRAT check); nothing else beyond `propext`, `Classical.choice` and `Quot.sound` should appear.
- **The statements, not just the proofs.** A theorem can build with clean axioms and still certify nothing. From the repo root, with `lake` on PATH, run `python3 skill/lean-software-development-analysis/scripts/leancheck.py case-studies/iais/Lean/Lean2Bean/Iais/<File>.lean` (it finds the lakefile itself): it fails on warnings (unused hypotheses included), disallowed axioms, assumption ids cited but not used as hypotheses, and files with no quantified theorem. `tests/T008-branch-comparison.md` has a worked example of proofs that passed the old gate and fail this one.
- **The embeddings.** Each modelled step cites iais source as `file:line`. Check the citations against upstream iais. A wrong citation means the proof covers the wrong code.
- **The ledgers.** `PREDICTIONS.md` is append-only: every prediction was written before its measurement, and its result appended afterwards. Check that predictions follow from the model and calibration as stated, and that the verdicts follow from the logs in `bench/runs/`.

What needs an Arc B70 pair (or reasoning about how your rig differs):
- **The microbenchmarks** in `case-studies/iais/bench/` (SYCL / Level Zero / OpenCL sources) and the calibration vectors.
- **The rig facts in the skill**, e.g. "data a kernel writes to peer memory arrives only after the kernel ends". They were measured on one topology (`skill/.../references/rig-example.md`). We'd like to know where they don't hold.

Please open an issue for holes you find: a theorem that is ceremony, an assumption that was never really validated, a verdict the logs don't support.

## Caveats

- This is a research log, not a product. The write-ups are dated working notes and keep the wrong turns.
- Site-specific paths and hosts are replaced with `<placeholders>`. See `case-studies/iais/README.md`.
- The iais builds measured here include local research commits (branch `l2b-opt`) that are not published. The write-ups describe each change, and upstream iais is the base.
- Compiled binaries and compiled iais kernels are not included; build them from source.

## License

- **Code**: MIT (`LICENSE`). That covers the Lean proofs, benchmark sources, scripts and the skill's code snippets.
- **Write-ups and docs**: CC BY 4.0 (`LICENSE-docs`). That covers `SKILL.md` and its references, `docs/`, the case-study write-ups and ledgers, and run logs. Attribution: "lean2bean, github.com/meatposes/lean2bean".
- iais itself is AGPL-3.0 / commercial and is **not** included. Its file and line references are citations.
