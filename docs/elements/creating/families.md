# Families and classes

An element is described by four things, which are all given to its constructor.

Its class says what can be evaluated, and in which dimension: `ScalarElement<T, Dim>`, `HdivElement<T, Dim>` or `HcurlElement<T, Dim>`. Its family (`fe::Family`) fixes the space and its degrees of freedom on every shape. Its shape is the reference element. Finally, its orders and options give the degrees and the points.

The families are the following:

- `Lagrange` is a scalar family. Its space is $H^1$, with $P_p$ on simplices, $Q_p$ on the line, the quadrangle and the hexahedron, and the spaces of the section [Prisms and pyramids](../../space/prisms-pyramids/index.md) on the prism and the pyramid. It exists on every shape for $p \ge 1$, and its DOFs are values at points.
- `Serendipity` is a scalar family. Its space is $H^1$, made of the polynomials of superlinear degree at most $p$ ([Arnold-Awanou](../../getting-started/references.md#finite-elements)). It exists on the quadrangle and the hexahedron for $p \ge 1$, and its DOFs are values at points.
- `DG` and `DG_points` are scalar families. Their space is $L^2$, made of discontinuous $P_p$ functions or of the functions of the Lagrange space of the shape, and they exist on every shape for $p \ge 0$. The DOFs of `DG` are modal, because its basis is orthonormal, and those of `DG_points` are values at points.
- `RT` and `RT_points` are $H(\mathrm{div})$ families, used with `HdivElement`. They are the [Raviart-Thomas](../../getting-started/references.md#finite-elements) elements, and they exist in 2D and 3D for $k \ge 0$.
- `BDM` and `BDM_points` are $H(\mathrm{div})$ families. They are the [Brezzi-Douglas-Marini](../../getting-started/references.md#finite-elements) elements ([Arnold-Awanou](../../getting-started/references.md#finite-elements) on the hexahedron), and they exist in 2D and 3D for $k \ge 1$.
- `N1` and `N1_points` are $H(\mathrm{curl})$ families, used with `HcurlElement`. They are the [Nédélec](../../getting-started/references.md#finite-elements) elements of the first kind, and they exist in 2D and 3D for $k \ge 0$.
- `N2` and `N2_points` are $H(\mathrm{curl})$ families. They are the [Nédélec](../../getting-started/references.md#finite-elements) elements of the second kind ([Arnold-Awanou](../../getting-started/references.md#finite-elements) on the hexahedron), and they exist in 2D and 3D for $k \ge 1$.

The vector families do not exist on prisms and pyramids yet, and they throw there.

For the vector families, the plain names have integral degrees of freedom: mean values of the normal or tangential component (or of the field, inside the element) against orthonormal polynomials. The `_points` versions have point values as degrees of freedom. Both versions of a family span the same space; only the basis changes.
