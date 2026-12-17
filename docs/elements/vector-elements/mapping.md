# 11.4 Mapping to a physical cell

Consider an affine cell

$$
x = b + J \hat x,
$$

where the values are given at the reference point $\hat x$. The hat marks the quantities of the reference cell. For a curved cell, $J$ is evaluated at each point. The functions are mapped according to `map_type()`:

- With `identity` (Lagrange, Serendipity, DG), the value and the gradient are

    $$
    u = \hat u, \qquad \nabla u = J^{-T} \, \hat\nabla \hat u.
    $$

- With `contravariant_piola` (RT, BDM), the value and the divergence are

    $$
    u = \frac{1}{\det J} \, J \hat u, \qquad \operatorname{div} u = \frac{1}{\det J} \, \widehat{\operatorname{div}} \, \hat u.
    $$

- With `covariant_piola` (N1, N2), the value, the curl in 3D and the scalar curl in 2D are

    $$
    u = J^{-T} \hat u, \qquad
    \operatorname{curl} u = \frac{1}{\det J} \, J \, \widehat{\operatorname{curl}} \, \hat u \ \text{ (3D)}, \qquad
    \operatorname{curl} u = \frac{1}{\det J} \, \widehat{\operatorname{curl}} \, \hat u \ \text{ (2D)}.
    $$

Because of the block layout, the components at each point are given by one small product: `J * phi.middleCols(Dim * q, Dim).transpose()`.
