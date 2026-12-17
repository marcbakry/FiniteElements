# Finite elements

The Lagrange prism of order $p$ is $P_p$ of the triangle times $P_p$ of the line. Its triangle faces carry $P_p$ and its quadrangle faces carry $Q_p$, with the equispaced points of the tetrahedra and of the hexahedra, so it is conforming with both.

The Lagrange pyramid of order $p$ uses the space of [Bergot, Cohen and Duruflé (2010)](../../getting-started/references.md#finite-elements). This space contains $P_p$, it gives $Q_p$ on the base and $P_p$ on the triangles, and it has $(p + 1)(p + 2)(2p + 3) / 6$ functions. Its functions are rational. At order 1, the function of vertex 0 and that of the apex are

$$
\varphi_0 = \frac{(1 - x - z)(1 - y - z)}{1 - z}, \qquad \varphi_4 = z.
$$

At the apex, a function has a value but no derivative, so the derivatives there return their limit along the axis of the pyramid. The quadrature points never lie at the apex.

DG and DG_points use the space of Lagrange by default, and $P_p$ with `PolynomialSpace::total_degree`. On both shapes, the points are the closed equispaced lattices (`standard` or `equispaced`, and also `equispaced_open` for DG_points), and there is one order only. The conversion mode is not available. The [members common to all elements](../../elements/members/index.md) work as on the other shapes.

```cpp
const fe::ScalarElement<double, 3> wedge(fe::Family::Lagrange, fe::Shape::prism, 2);   // 18 functions
wedge.trace(2, 0).element;   // Lagrange on the triangle, order 2
wedge.trace(2, 2).element;   // Lagrange on the quadrangle, order 2
const fe::ScalarElement<double, 3> pyr(fe::Family::Lagrange, fe::Shape::pyramid, 2);  // 14 functions
pyr.trace(2, 0).element;     // Lagrange on the quadrangle, order 2: the base
const fe::ScalarElement<double, 3> dg(fe::Family::DG, fe::Shape::prism, 2,
                                      {{}, fe::PolynomialSpace::total_degree});         // 10 functions: P_2

const fe::ScalarElement<double, 3> pyr1(fe::Family::Lagrange, fe::Shape::pyramid, 1); // 5 functions
fe::PointMatrix<double, 3> x(3, 1);
x << 0.25, 0.25, 0.5;
pyr1.bf(x);  // (0.125, 0.125, 0.125, 0.125, 0.5): the 4 base vertices, then the apex

// fe::HdivElement<double, 3>(fe::Family::RT, fe::Shape::prism, 0) throws:
// "fe: RT on the prism: vector families are not available on prisms and pyramids"
```
