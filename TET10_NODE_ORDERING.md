# Tet10 node ordering (v8)

## Gmsh input ordering

For Gmsh `Tetrahedron10`, local nodes are:

- 0..3: vertices,
- 4: edge (0,1),
- 5: edge (1,2),
- 6: edge (2,0),
- 7: edge (0,3),
- 8: edge (2,3),
- 9: edge (1,3).

The FEM shape functions and their derivatives in the solver use this ordering.
In particular:

- node 8 uses `4 L3 L4`,
- node 9 uses `4 L2 L4`.

The v7 implementation had these last two nodes swapped.  That created an
artificially curved/inverted isoparametric mapping even for straight-sided
Gmsh Tet10 elements and was detected when Schwarz assembled explicit local
stiffness matrices.

## VTK output ordering

`VTK_QUADRATIC_TETRA` orders its last two edge nodes as (1,3), (2,3), so VTU
export converts Gmsh connectivity with

`[0,1,2,3,4,5,6,7,9,8]`.

## Jacobian

The solver stores `J(alpha,i) = dx_i/dxi_alpha`; physical gradients therefore
use the signed `J^{-1}`.  The physical integration measure uses `|det(J)|`.
The host validation checks all 27 quadrature points per Tet10 and rejects
zero/non-finite Jacobians or a sign change inside a curved element.
