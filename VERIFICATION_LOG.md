# Verification / solver log v6

The solver now emits a numerical verification report after the post-processing stage.

The report checks:

1. Selected Krylov solver convergence (PCG/FGMRES)
2. Load-vector consistency
3. Global force equilibrium
4. Global moment equilibrium about the origin
5. Free-DOF residual `||Ku-f||`
6. Energy consistency
7. Displacement extrema
8. Maximum element-averaged von Mises stress
9. Overall PASS/WARN/FAIL status

For the standard zero-Dirichlet L-angle case, the key identities are:

- `F_external + R_reaction = 0`
- `M_external + M_reaction = 0`
- `r_free = (Ku-f)_free`
- `U = 1/2 u^T K u`
- `(f + R)^T u = u^T K u = 2U`

The force and moment checks use the reactions only on constrained DOFs. The free-DOF residual is checked separately.

The earlier v7 build printed `verification-report: v7`; the current v9 build prints `verification-report: v9` near the program header.

`cargo check`/`cargo build` could not be run in the packaging environment because Rust/CUDA toolchains are not installed there. Build and run on the Windows CUDA development machine.

## v9 - Matrix-Free Chebyshev preconditioner

Added `solver.preconditioner = "chebyshev"` and `deflation_base = "chebyshev"`.

- No global sparse stiffness matrix is assembled.
- The inner scaling is the existing SPD 3x3 nodal Block-Jacobi inverse.
- Automatic `lambda_max` estimation uses deterministic GPU power iteration on `B*A`.
- Fixed-degree Chebyshev semi-iteration starts from zero, so every application is a fixed linear polynomial operator.
- `degree=1` is a scaled Block-Jacobi regression path.
- Validation report v9 records configured and resolved Chebyshev spectral bounds.
- Sample files: `mf_solver_chebyshev.toml` and `mf_solver_deflation_chebyshev.toml`.

The v8 Gmsh Tet10 ordering/Jacobian corrections are retained unchanged.
