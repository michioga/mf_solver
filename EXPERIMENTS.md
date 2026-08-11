# Suggested v9 experiments

Use the corrected Gmsh Tet10 ordering and keep mesh, loading, tolerance, and Krylov solver fixed while changing only the preconditioner.

Current corrected baseline measurements supplied during development:

```text
PCG + Block-Jacobi                    3637 iter / 14.918 s
PCG + Linear Deflation + BJ           2507 iter / 10.945 s
PCG + Schwarz(16,4)                   2535-2536 iter / 21.6-21.8 s
PCG + Linear Deflation + Schwarz      1728 iter / 16.171 s
```

## Chebyshev regression: degree 1

```toml
[solver]
type = "pcg"
preconditioner = "chebyshev"
chebyshev_degree = 1
chebyshev_lambda_max = 0.0
chebyshev_lambda_min = 0.0
chebyshev_lambda_min_ratio = 0.10
chebyshev_power_iterations = 20
chebyshev_lambda_max_safety = 1.20
```

Since degree 1 is only a positive scalar multiple of Block-Jacobi, PCG iteration count should be essentially the Block-Jacobi baseline. This is the first regression test for the new path.

## Matrix-Free Chebyshev

Repeat with:

```text
chebyshev_degree = 2
chebyshev_degree = 3
chebyshev_degree = 4
```

The primary metric is total `Matrix-Free GPU 求解時間`. Degree `m` adds `m-1` Matrix-Free products to every preconditioner application.

## Linear Deflation + Chebyshev

```toml
[solver]
type = "pcg"
preconditioner = "deflation"
deflation_base = "chebyshev"
deflation_basis = "linear"
chebyshev_degree = 2
chebyshev_lambda_max = 0.0
chebyshev_lambda_min = 0.0
chebyshev_lambda_min_ratio = 0.10
chebyshev_power_iterations = 20
chebyshev_lambda_max_safety = 1.20
```

Start at degree 2, then degree 3 only if degree 2 is competitive. This combination targets global low-frequency modes with Deflation and the remaining spectral interval with a Matrix-Free polynomial.

For every run require `overall_validation=PASS`, positive `r^T M^-1 r` throughout PCG, and a stable automatically estimated `lambda_max` before comparing performance.
