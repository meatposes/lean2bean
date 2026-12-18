import Lake
open Lake DSL

package lean2bean where
  leanOptions := #[]

require mathlib from
  git "https://github.com/leanprover-community/mathlib4"

lean_lib Lean2Bean where
  srcDir := "."
  roots := #[`Lean2Bean]
