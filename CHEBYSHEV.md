# Matrix-Free Chebyshev preconditioner (v9)

The v9 Chebyshev preconditioner is designed for the existing GPU-resident Matrix-Free architecture. It does not assemble a global sparse stiffness matrix and does not transfer Krylov vectors through PCIe during an iteration.

Let `A` be the constrained Matrix-Free Tet10 operator and `B` the SPD 3x3 nodal Block-Jacobi inverse. The implementation applies a fixed-degree Chebyshev semi-iteration to `A x = r`, starting from `x=0` and using `B r_k` as the residual correction.

For spectral interval `[lambda_min, lambda_max]` of `B*A`, define

```text
theta = (lambda_max + lambda_min)/2
delta = (lambda_max - lambda_min)/2
alpha_0 = 1/theta
```

Then the first stage is

```text
z_0 = B r_0
p_0 = alpha_0 z_0
x_1 = p_0
```

and later stages use

```text
r_k     = r_{k-1} - A p_{k-1}
z_k     = B r_k
beta_k  = (delta * alpha_{k-1} / 2)^2
alpha_k = 1 / (theta - beta_k / alpha_{k-1})
p_k     = alpha_k z_k + beta_k p_{k-1}
x_{k+1} = x_k + p_k
```

Because the degree and coefficients are fixed at setup, each application is the same linear polynomial operator. With SPD `A`/`B` and a safe upper spectral bound, it is intended to remain suitable for PCG.

## Automatic spectral estimate

If `chebyshev_lambda_max <= 0`, setup runs deterministic GPU power iteration on `B*A`. Only scalar norm results are synchronized to the host; vectors and Matrix-Free products remain GPU resident. The largest observed norm ratio is multiplied by `chebyshev_lambda_max_safety`.

The automatic lower bound is

```text
lambda_min = chebyshev_lambda_min_ratio * resolved_lambda_max
```

unless a positive manual `chebyshev_lambda_min` is supplied.

## First experiments

Use the new baseline from the corrected Gmsh Tet10 ordering:

```text
PCG + Block-Jacobi: 3637 iterations / 14.918 s
PCG + Linear Deflation + Block-Jacobi: 2507 iterations / 10.945 s
```

Recommended tests:

```text
Chebyshev degree=1  -> should behave like Block-Jacobi in PCG iteration count
Chebyshev degree=2
Chebyshev degree=3
Linear Deflation + Chebyshev degree=2
Linear Deflation + Chebyshev degree=3
```

Since degree `m` adds `m-1` Matrix-Free products to every preconditioner call, a lower Krylov iteration count is not sufficient by itself; total solve time is the primary metric.
