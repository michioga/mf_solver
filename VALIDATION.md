# mf_solver post-solve validation (v6)

This build performs a second matrix-free evaluation after the selected Krylov solver (PCG or FGMRES) and validates the solved state.

Checks performed:

- Selected Krylov solver convergence against the configured relative tolerance.
- Load-vector consistency: requested total force vs assembled nodal force.
- Global force equilibrium: applied load + reactions on constrained DOFs.
- Global moment equilibrium about the global origin.
- Free-DOF equilibrium residual from the independently recomputed `Ku - f`.
- Energy consistency using `U = 1/2 u^T K u` and `(f + R)^T u`.
- Finite-value check for displacement, reaction/residual and Von Mises values.
- Non-negative strain-energy sanity check.
- Maximum displacement and |Uy| locations, reported using both RCM numbering and original Gmsh node tags.

The same key values are written to `validation_report.txt` (configurable with
`output.validation_report_file`) so validation survives terminal truncation and can be used in scripts/CI.

A valid v6 executable prints this banner near startup:

`verification-report: v7 (PCG/FGMRES + Schwarz/Deflation + validation)`

If that banner is absent, a different/older executable is being run.


## v5 PCG reliability

The periodic 500-iteration full restart was removed. v5 recomputes a separate true residual every 500 iterations without discarding the Krylov search direction. A reliable restart is performed only if recursive/true residual drift exceeds 1%. The 3x3 Block-Jacobi inverse blocks are also checked for symmetry and positive definiteness before PCG.


## v6 FGMRES support

The solver can now be selected with `solver.type = "pcg"` or `solver.type = "fgmres"`.
FGMRES is restarted, right-preconditioned flexible GMRES with separate V and Z bases.
It uses Modified Gram-Schmidt, optional second-pass reorthogonalization, Givens rotations,
and an explicit matrix-free true-residual check at every restart/update before convergence
is accepted. See `SOLVERS.md` for configuration and GPU-memory scaling.
