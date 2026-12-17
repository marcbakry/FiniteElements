# 6. Quadrature

The quadrature rules are given by the following functions and members:

- `fe::quadrature<T, Dim>(shape, orders, family = gauss_legendre)` returns a rule that is exact up to `orders`. On the line, the quadrangle and the hexahedron, one order can be given per direction.
- `fe::entity_quadrature<T, Dim>(parent, d, i, orders, family)` returns a rule on sub-entity `(d, i)` of the shape `parent`, with its points in the coordinates of the parent. Its weights sum to the measure of the sub-entity.
- `rule.points()` returns the points, as a `Dim x size()` matrix. `rule.weights()` returns the weights, which sum to the measure of the shape, and `rule.size()` returns the number of points.
- `rule.shape()` returns the shape, `rule.family()` returns the family, and `rule.orders()` returns the degree of exactness in each direction, which is at least the requested one.
- `rule.symmetric()` returns true if the rule is invariant under the symmetries of its shape.
- `rule.factor(d)` returns the 1D rule of direction `d`. It exists for tensor rules only.

The family `QuadratureFamily::gauss_legendre` exists on every shape. On simplices, it gives symmetric rules up to the order 40, and collapsed Gauss-Jacobi rules beyond. On the prism, a rule is the product of a triangle rule and a Gauss rule along $z$. On the pyramid, it is the collapsed product of two Gauss-Legendre rules on the base and of a Gauss-Jacobi rule along $z$. These two shapes take one order only, and their rules are not symmetric. The family `QuadratureFamily::gauss_lobatto` exists on the point, the line, the quadrangle and the hexahedron.

Rules are cached: asking twice for the same rule returns the same object, so hold them by reference.

```cpp
const fe::QuadratureRule<double, 2>& q = fe::quadrature<double, 2>(fe::Shape::triangle, 6);
q.size();             // 12 points
q.weights().sum();    // 0.5 = area of the triangle
q.orders()[0];        // 6
q.symmetric();        // true

// Integral of x y over the triangle: 1/24.
double integral = 0;
for (int k = 0; k < q.size(); ++k) integral += q.weights()(k) * q.points()(0, k) * q.points()(1, k);  // 0.0416667

// Gauss-Lobatto on the quadrangle, exact up to 3 along x and 5 along y: a 3 x 4 tensor rule.
const auto& gl = fe::quadrature<double, 2>(fe::Shape::quadrangle, {3, 5}, fe::QuadratureFamily::gauss_lobatto);
gl.size();                               // 12
gl.factor(0).size(); gl.factor(1).size(); // 3, 4

// Rule on edge 0 of the triangle, for boundary integrals: points in triangle coordinates.
const auto& qe = fe::entity_quadrature<double, 2>(fe::Shape::triangle, 1, 0, 4);
qe.size();             // 3
qe.points().col(0);    // (0.887298, 0.112702): a point of edge 0
qe.weights().sum();    // 1.41421 = length of edge 0
qe.shape();            // fe::Shape::line
```
