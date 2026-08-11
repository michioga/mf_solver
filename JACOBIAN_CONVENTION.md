# Jacobian / shape-gradient convention (v4)

The CUDA and CPU element routines store the Jacobian as

```text
J = [ dx/dr  dy/dr  dz/dr
      dx/ds  dy/ds  dz/ds
      dx/dt  dy/dt  dz/dt ]
```

Thus, with column gradients,

```text
grad_ref(N) = J * grad_phys(N)
grad_phys(N) = inverse(J) * grad_ref(N)
```

Therefore the component implementation is

```text
dN/dx = iJ00*dN/dr + iJ01*dN/ds + iJ02*dN/dt
dN/dy = iJ10*dN/dr + iJ11*dN/ds + iJ12*dN/dt
dN/dz = iJ20*dN/dr + iJ21*dN/ds + iJ22*dN/dt
```

Using `inverse(J)^T` with this storage convention is incorrect. It generally preserves
translation invariance but breaks the rigid-rotation null mode, which appears as a
large failure of global moment equilibrium even when force equilibrium and PCG residuals
look acceptable.
