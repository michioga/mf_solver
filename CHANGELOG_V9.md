# v9 changes

- Added Matrix-Free Chebyshev preconditioner selectable with `solver.preconditioner = "chebyshev"`.
- Added `deflation_base = "chebyshev"` for Linear/Rigid Deflation + Chebyshev experiments.
- Chebyshev uses the existing Tet10 Matrix-Free operator and 3x3 Block-Jacobi scaling; no global stiffness matrix is assembled.
- Added deterministic GPU power iteration for automatic `B*A` lambda-max estimation.
- Added manual/automatic spectral-bound controls and safety factor.
- Added a CUDA vector kernel for `p = alpha*z + beta*p`.
- Added resolved Chebyshev bounds to `SolveStats` and `validation_report.txt` v9.
- Added `mf_solver_chebyshev.toml`, `mf_solver_deflation_chebyshev.toml`, and `CHEBYSHEV.md`.
- Retains all v8 Gmsh Tet10 ordering/Jacobian fixes.
