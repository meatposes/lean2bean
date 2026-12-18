# Lean toolchain bootstrap

Standing rules for a Lean project that builds against Mathlib. (Toolchain install itself is a one-time host setup; the durable rules are below.)

## Pin matching — the pitfall that bites

- Mathlib pins its own toolchain (e.g. leanprover/lean4:v4.37.0-rc2). A project whose root `lean-toolchain` pin differs from Mathlib's has its cache rejected: "The cache will not work unless your project's toolchain matches Mathlib's toolchain."
- Fix: copy Mathlib's pin into the project root — `cp .lake/packages/mathlib/lean-toolchain ./lean-toolchain` — then `lake update`.
- Never hand-pin a toolchain version. Match Mathlib's pin.

## Scaffold

- lakefile.lean: `require mathlib from git "https://github.com/leanprover-community/mathlib4"` plus a `lean_lib <Name> where srcDir := "."` and `roots := #[`<Name>]`.
- A top-level `<Name>.lean` at the lakefile root is required (it is the roots entry); it re-exports the submodules (e.g. `import <Name>.Smoke`).
- `lake exe cache get` downloads prebuilt .olean — far faster than building from source.

## Verify before trusting

- `lake build <Name>` must exit 0.
- `grep -rn 'sorry' <Name>/` must return nothing. A build that passes but leaves sorries is not a proof.

## Reproducibility

- `lake-manifest.json` pins Mathlib (rev `6111d4cc…` as of 2026-12-15). Do **not** run `lake update` casually; it moves Mathlib and invalidates every proof's build. Upgrade on purpose: `lake update`, re-copy Mathlib's `lean-toolchain`, `lake exe cache get`, rebuild everything, and note it in the README.
- Build the reference case study: `cd case-studies/iais/Lean && lake exe cache get && lake build Lean2Bean`. Verified 2026-12-15: build completed (18435 jobs).

## Stronger check than grep

`grep sorry` misses `axiom` declarations, `sorry` hidden in macros, and `native_decide`. For each headline theorem, add at the end of the file:

```lean
#print axioms Lean2Bean.Foo.headline_thm
```

The output must list only `propext`, `Classical.choice` and `Quot.sound`. `sorryAx`, `Lean.ofReduceBool` (from native_decide), or any project-declared axiom means the theorem is NOT proved.
