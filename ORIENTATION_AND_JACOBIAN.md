# Tet10 orientation and Jacobian handling (v8)

The code stores the Jacobian as

`J(alpha,i) = dx_i / dxi_alpha`, rows `(r,s,t)`, columns `(x,y,z)`.

Therefore the physical gradient is evaluated with the **signed** inverse

`grad_x N = J^{-1} grad_xi N`.

The integration measure is geometric volume and therefore uses

`|det(J)| dxi`.

A consistently negative `det(J)` at all quadrature points means that the
connectivity has the opposite local orientation.  It is accepted.  A sign
change of `det(J)` inside one curved Tet10, a non-finite determinant, or a
near-zero determinant is rejected before the solve.

The same convention is now used by:

- CUDA matrix-free operator,
- CUDA block-Jacobi construction,
- CPU Tet10 element stiffness used by Schwarz,
- CPU stress postprocessing.

This fixes the v7 inconsistency where the Schwarz CPU element matrix rejected
negative-orientation elements even though the matrix-free fine operator used
signed `J^{-1}` and `|detJ|` integration.
