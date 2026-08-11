# Krylov solver selection (v9)

`mf_solver` supports both the existing preconditioned conjugate-gradient solver
and restarted flexible GMRES. Both use the same Tet10 matrix-free operator and,
the selected GPU preconditioner (Block-Jacobi, Matrix-Free Chebyshev, Schwarz, or additive Deflation).

## PCG

```toml
[solver]
type = "pcg"
max_iterations = 15000
tolerance = 1.0e-5
```

`type = "cg"` is accepted as an alias. Because the current implementation applies
the Block-Jacobi preconditioner, the actual algorithm is PCG.

PCG keeps the v5 reliable-residual behavior: the true residual is periodically
checked without discarding the Krylov direction unless residual replacement is
actually needed.

## FGMRES

```toml
[solver]
type = "fgmres"
max_iterations = 15000
tolerance = 1.0e-5
fgmres_restart = 50
fgmres_reorthogonalize = true
```

`type = "gmres"` is accepted as an alias, but the implemented algorithm is
FGMRES: it stores the Arnoldi basis `V` and the independently preconditioned
basis `Z` with

```text
z_j = M_j^{-1} v_j
w   = A z_j
```

This is right-preconditioned FGMRES. The stored `Z` basis also permits experiments with stationary or variable GPU preconditioners without changing the outer Arnoldi structure.

FGMRES uses restarted Modified Gram-Schmidt Arnoldi and Givens rotations. If
`fgmres_reorthogonalize = true`, a second MGS pass is performed for robustness.
The projected residual is always checked against the true matrix-free residual
before a cycle is accepted as converged.

## Restart memory

FGMRES stores `restart+1` V vectors and `restart` Z vectors on the GPU. For `N`
DOFs in double precision the main Krylov-basis storage is approximately

```text
(2*restart + 1) * N * 8 bytes
```

For the current 363216-DOF L-angle mesh, restart=50 is about 280 MiB just for
V/Z basis storage. Increasing restart can improve convergence but increases both
memory use and orthogonalization reductions.

## Recommended comparison

Start with identical tolerance and Block-Jacobi preconditioner:

- `type = "pcg"`
- `type = "fgmres", fgmres_restart = 50`
- `type = "fgmres", fgmres_restart = 100`

Compare solver iterations, wall time, and the common `validation_report.txt`.
A solver is accepted only after the true residual and global force/moment/energy
validation pass.

## v9 preconditioners

Krylov solver selection and preconditioner selection are independent. See `PRECONDITIONERS.md`.

```toml
[solver]
type = "pcg"          # or "fgmres"
preconditioner = "chebyshev"  # block_jacobi / chebyshev / schwarz / deflation
```

FGMRES is especially useful when experimenting with expensive or changing preconditioners, while the fixed-coefficient Chebyshev, Schwarz, and additive Deflation implementations are constructed for PCG-compatible experiments as well.
