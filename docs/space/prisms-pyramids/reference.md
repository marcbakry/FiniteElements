# Reference elements, quadrature and polynomials

The reference prism is the reference triangle times $[0, 1]$, and the reference pyramid stands on the reference quadrangle, with its apex at (0,0,1). The section [Reference elements](../../reference/reference-elements.md) gives their vertices and the numbering of their edges and faces. Their faces are triangles and quadrangles, so the [orientations](../../reference/orientation.md) apply to them without change.

```cpp
const fe::ReferenceElement<double, 3>& prism = fe::reference_element<double, 3>(fe::Shape::prism);
prism.num_entities(1);         // 9 edges
prism.num_entities(2);         // 5 faces
prism.entity_shape(2, 0);      // fe::Shape::triangle: the bottom face
prism.entity_vertices(2, 2);   // {1, 2, 5, 4}: a quadrangle face
prism.measure();               // 0.5
prism.num_symmetries();        // 12
const fe::ReferenceElement<double, 3>& pyramid = fe::reference_element<double, 3>(fe::Shape::pyramid);
pyramid.num_entities(1);       // 8 edges
pyramid.entity_vertices(2, 0); // {0, 1, 2, 3}: the base, a quadrangle
pyramid.entity_vertices(2, 1); // {0, 1, 4}: a triangle
pyramid.measure();             // 0.333333
pyramid.num_symmetries();      // 8
```

A rule on the prism is the product of a rule on the triangle and of a Gauss rule along $z$. A rule on the pyramid is the collapsed product of two Gauss-Legendre rules on the base and of a Gauss-Jacobi rule along $z$, so it has no point at the apex. Both take one order only, and they are not symmetric.

```cpp
const fe::QuadratureRule<double, 3>& q = fe::quadrature<double, 3>(fe::Shape::prism, 4);    // 18 points: 6 x 3
const fe::QuadratureRule<double, 3>& r = fe::quadrature<double, 3>(fe::Shape::pyramid, 4);  // 27 points: 3 x 3 x 3
q.weights().sum();  // 0.5
r.weights().sum();  // 0.333333
double height = 0;  // the integral of z over the pyramid: 1/12
for (int k = 0; k < r.size(); ++k) height += r.weights()(k) * r.points()(2, k);  // 0.0833333

fe::orthonormal_size(fe::Shape::prism, 2, fe::PolynomialSpace::tensor);          // 18 = 6 x 3
fe::orthonormal_size(fe::Shape::pyramid, 2, fe::PolynomialSpace::tensor);        // 14 = (p+1)(p+2)(2p+3)/6
fe::orthonormal_size(fe::Shape::pyramid, 2, fe::PolynomialSpace::total_degree);  // 10: P_2
```
