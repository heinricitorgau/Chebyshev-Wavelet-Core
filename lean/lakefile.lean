import Lake
open Lake DSL

package «MyMathLib» where
  leanOptions := #[
    ⟨`pp.unicode.fun, true⟩,
    ⟨`autoImplicit, false⟩
  ]

-- Pinned to a commit, not a branch, so the build is reproducible.
require "leanprover-community" / "mathlib" @ git "71a80585ee495fc24472fd0eaffc89d94e4fd8d6"

@[default_target]
lean_lib «MyMathLib» where
