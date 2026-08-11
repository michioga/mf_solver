# Preconditioners (v9)

`[solver].preconditioner` selects the GPU preconditioner independently from the Krylov solver (`pcg` / `fgmres`). The global Tet10 stiffness matrix is never assembled.

## 1. Block-Jacobi

```toml
[solver]
type = "pcg"
preconditioner = "block_jacobi"
```

3x3 nodal Block-Jacobi. This remains the low-cost baseline.

## 2. Matrix-Free Chebyshev

```toml
[solver]
type = "pcg"
preconditioner = "chebyshev"
chebyshev_degree = 3
chebyshev_lambda_max = 0.0
chebyshev_lambda_min = 0.0
chebyshev_lambda_min_ratio = 0.10
chebyshev_power_iterations = 20
chebyshev_lambda_max_safety = 1.20
```

Chebyshev uses the existing Matrix-Free Tet10 `A*x` and the SPD 3x3 Block-Jacobi inverse `B`. No global CSR/COO stiffness matrix is created. Starting from zero, a fixed number of Chebyshev semi-iteration stages defines a fixed polynomial operator `q(B*A)B`.

`chebyshev_lambda_max <= 0` enables a deterministic GPU power iteration on `B*A`. The estimate is multiplied by `chebyshev_lambda_max_safety`. `chebyshev_lambda_min <= 0` uses `chebyshev_lambda_min_ratio * resolved_lambda_max`.

For PCG the coefficients and spectral interval must remain fixed during the solve. The upper bound is especially important: if automatic power iteration is still changing noticeably, increase `chebyshev_power_iterations` and/or `chebyshev_lambda_max_safety`.

`degree=1` is a scaled Block-Jacobi preconditioner and is useful as a regression check. Degree `m` performs `m-1` extra Matrix-Free `A*x` operations per preconditioner application, so compare wall time rather than iteration count alone.

## 3. Additive Schwarz (experimental)

```toml
[solver]
type = "pcg"
preconditioner = "schwarz"
schwarz_core_nodes = 16
schwarz_overlap_nodes = 4
schwarz_diagonal_shift = 1.0e-12
```

The RCM-ordered node range is partitioned into cores and extended by overlap nodes. Each local principal stiffness matrix is dense-Cholesky factored during setup. Symmetric overlap weights are applied on restriction and prolongation so the implementation remains PCG-compatible when all local factors are SPD.

This is an RCM-contiguous prototype. It can reduce iteration count strongly but is currently much more expensive per iteration than Block-Jacobi/Deflation.

## 4. Deflation / additive coarse correction

```toml
[solver]
type = "pcg"
preconditioner = "deflation"
deflation_base = "block_jacobi" # block_jacobi / chebyshev / schwarz
deflation_basis = "linear"
```

The preconditioner is

```text
M^-1 = M_base^-1 + Z (Z^T A Z)^-1 Z^T
```

Base choices are `block_jacobi`, `chebyshev`, and `schwarz`.

Basis choices:

- `rigid`: up to 6 translation/rotation modes.
- `linear`: up to 12 translation/first-order coordinate modes.

The coarse operator `Z^T A Z` is built with the same Matrix-Free Tet10 operator.

## Suggested v9 comparison

With mesh/load/tolerance fixed:

1. `block_jacobi`
2. `chebyshev`, degree 1 (regression)
3. `chebyshev`, degree 2
4. `chebyshev`, degree 3
5. `deflation + block_jacobi`, basis `linear`
6. `deflation + chebyshev`, basis `linear`, starting with degree 2

Record iteration count, solve time, setup time, resolved Chebyshev spectral bounds, and `validation_report.txt` PASS status.
