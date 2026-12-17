# User guide: reference elements, finite elements, meshes, function spaces, constraints, assembly, matrix formats and boundary elements

This guide describes the public functions of modules 0 (`fe::reference`: reference elements, orientation, quadrature, polynomials), 1 (`fe::elements`: finite elements), 2 (`fe::mesh`: meshes), 3 (`fe::space`: function spaces on meshes), 4 (`fe::constraints`: affine constraints on linear systems) and 5 (`fe::assembly`: forms and their assembly into matrices and right sides), and the modules of project 6, `linalg` (`fe::linalg`: matrix formats and solvers) and `bem` (`fe::bem`: boundary element methods). Each section says what a function does, what it returns, and how to use it, with commented code.

All the snippets are in `examples/user_guide_examples.cpp` (sections 1 to 13), `examples/user_guide_mesh_examples.cpp` (sections 14 to 24), `examples/user_guide_space_examples.cpp` (sections 25 to 34), `examples/user_guide_constraints_examples.cpp` (sections 35.1 to 35.10), `examples/user_guide_product_examples.cpp` (sections 35.11 and 36), `examples/user_guide_assembly_examples.cpp` (section 37), `examples/user_guide_convergence_examples.cpp` (section 38), `examples/user_guide_linalg_examples.cpp` (section 39), `examples/user_guide_bem_examples.cpp` (section 40) and `examples/user_guide_scattering_examples.cpp` (section 41), which are built with the project (option `FE_BUILD_EXAMPLES`, with `FE_ENABLE_MESH` for the second, `FE_ENABLE_SPACE` for the third, `FE_ENABLE_CONSTRAINTS` for the fourth and the fifth, `FE_ENABLE_ASSEMBLY` for the sixth and the seventh, `FE_ENABLE_LINALG` for the eighth and `FE_ENABLE_BEM` for the last two) and run by ctest as `UserGuideExamples`, `UserGuideMeshExamples`, `UserGuideSpaceExamples`, `UserGuideConstraintsExamples`, `UserGuideProductExamples`, `UserGuideAssemblyExamples`, `UserGuideConvergenceExamples`, `UserGuideLinalgExamples`, `UserGuideBemExamples` and `UserGuideScatteringExamples`. The last eight programs also check the results they print, so ctest fails if one changes. The values in the comments are the results the programs print. When you change a snippet here, change it there too.

## Contents

1. [Getting started](#1-getting-started)
2. [Conventions](#2-conventions)
3. [Common types](#3-common-types)
4. [Reference elements](#4-reference-elements)
5. [Orientation of shared sub-entities](#5-orientation-of-shared-sub-entities)
6. [Quadrature](#6-quadrature)
7. [Orthonormal polynomials and 1D tools](#7-orthonormal-polynomials-and-1d-tools)
8. [Creating finite elements](#8-creating-finite-elements)
9. [Members common to all elements](#9-members-common-to-all-elements)
10. [Evaluating scalar elements](#10-evaluating-scalar-elements)
11. [Evaluating H(div) and H(curl) elements](#11-evaluating-hdiv-and-hcurl-elements)
12. [Derivative matrices](#12-derivative-matrices)
13. [Warnings](#13-warnings)
14. [Meshes](#14-meshes)
15. [Building a mesh](#15-building-a-mesh)
16. [Topology](#16-topology)
17. [Colours](#17-colours)
18. [Geometry of cells](#18-geometry-of-cells)
19. [Projection onto a cell](#19-projection-onto-a-cell)
20. [Orientation and transformations](#20-orientation-and-transformations)
21. [Files](#21-files)
22. [Meshes from meshes](#22-meshes-from-meshes)
23. [Refinement](#23-refinement)
24. [Using the pieces together](#24-using-the-pieces-together)
25. [Function spaces](#25-function-spaces)
26. [A first program](#26-a-first-program)
27. [Creating a space](#27-creating-a-space)
28. [Numbering](#28-numbering)
29. [Values on cells](#29-values-on-cells)
30. [Facets and edges of a cell](#30-facets-and-edges-of-a-cell)
31. [Interpolation, visualisation, derivative and trace matrices](#31-interpolation-visualisation-derivative-and-trace-matrices)
32. [Non-conforming meshes](#32-non-conforming-meshes)
33. [Threads and performance](#33-threads-and-performance)
34. [Prisms and pyramids](#34-prisms-and-pyramids)
35. [Affine constraints](#35-affine-constraints)
36. [Product spaces](#36-product-spaces)
37. [Forms and assembly](#37-forms-and-assembly)
38. [Complete examples](#38-complete-examples)
39. [Matrix formats and solvers](#39-matrix-formats-and-solvers)
40. [Boundary element methods](#40-boundary-element-methods)
41. [Complete scattering problems](#41-complete-scattering-problems)

## 1. Getting started

```cpp
#include <fe/fe.hpp>  // every header of modules 0 to 5 and of the modules linalg and bem
```

```cmake
find_package(FE 0.1 REQUIRED)                    # or: find_package(FE REQUIRED COMPONENTS reference elements mesh space constraints assembly linalg bem)
target_link_libraries(my_target PRIVATE fe::fe)  # fe::reference, fe::elements, fe::mesh, fe::space, fe::constraints, fe::assembly, fe::linalg and fe::bem also exist separately
```

Everything is in the namespace `fe`. Names in `fe::detail` are internal and may change.

With MSVC, `fe::assembly`, and therefore `fe::fe`, adds `/bigobj` to the options of the programs that link it, since a program that assembles several forms can put more sections in one object file than MSVC allows by default (error C1128).

## 2. Conventions

**Scalar type and dimension.** Most functions and classes take two template parameters: `T`, which is `float` or `double`, and `Dim`, which goes from 0 to 3. `Dim` is the dimension of the reference element.

**Reference coordinates.** Everything in modules 0 and 1 is defined on the reference elements of section 4. Mapping a function to a physical cell is up to the caller, with the formulas of section 11.4. The meshes of sections 14 to 23 give the maps and the Jacobians of their cells, and the function spaces of sections 25 to 33 apply these formulas for you.

**Points are columns.** A set of `n` points is a `Dim x n` matrix, with one point per column (`fe::PointMatrix`, section 3).

**One basis function per row.** Every evaluation returns one row per basis function. Each point gets one column, or a block of columns for vector values and for derivatives. For n points, the results are laid out as follows:

- The values of scalar elements (`bf`), and the results of `partial_bf`, `laplacian_bf`, `div_bf` and of `curl_bf` in 2D, have the size `size() x n`. Point q is in column q.
- The values of vector elements (`bf`), the gradients (`grad_bf`) and the curls in 3D (`curl_bf`) have the size `size() x (Dim * n)`. Point q is in the columns `Dim * q` to `Dim * q + Dim - 1`.
- The Hessians (`hessian_bf`) have the size `size() x (Dim^2 * n)`. Column `Dim^2 * q + Dim * a + b` holds the second derivative d2 / dx_a dx_b at point q.

**No copies.** Reference elements, quadrature rules and the tables of the elements are built once, cached, and returned by reference. An element object is a light handle on shared tables, so copying it only copies a pointer.

**Errors.** Errors throw `std::invalid_argument` with a message that starts with `fe: `. This happens, for example, for an invalid order, an unknown sub-entity, or a family that does not exist on a shape. A `std::logic_error` whose message starts with `fe internal error` would be a bug of the library.

**Threads.** The caches are protected by locks, and the evaluations use scratch memory that belongs to each thread, so `const` objects can be shared between threads.

## 3. Common types

The common types are defined in `fe/reference/types.hpp`:

- `fe::PointMatrix<T, Dim>` is `Eigen::Matrix<T, Dim, Eigen::Dynamic>`. It holds a set of points, one per column.
- `fe::PointsIn<T, Dim>` is `Eigen::Ref<const PointMatrix<T, Dim>>`. It is the type of read-only input points, so a function can take a `PointMatrix`, some of its columns or an `Eigen::Map` without a copy.
- `fe::Matrix<T>` is `Eigen::Matrix<T, Dynamic, Dynamic>`, and it holds dense results.
- `fe::Vector<T>` is `Eigen::Matrix<T, Dynamic, 1>`, and it holds dense column vectors.
- `fe::MatrixOut<T>` is `Eigen::Ref<Matrix<T>>`. It is writable output storage that the caller allocates: a `Matrix`, some of its columns or a `Map`.
- `fe::Index` is `std::int64_t`. It holds global numbers, such as the numbers of the mesh vertices and of the global DOFs.
- `fe::Indices` is a read-only view with `size()`, `operator[]` and range-for. The library returns lists of local indices in this form, and their data stays alive as long as the program runs.
- `fe::Orders` holds one order, or one order per direction. It gives polynomial orders and degrees of exactness.

```cpp
// Three points of the plane, one per column.
fe::PointMatrix<double, 2> x(2, 3);
x << 0.0, 0.5, 1.0,   // first coordinates
     0.0, 0.5, 0.0;   // second coordinates
x.col(1);             // (0.5, 0.5): point 1
x(0, 2);              // 1: first coordinate of point 2

const fe::Orders same = 3;        // order 3 in every direction (implicit conversion from int)
const fe::Orders aniso{2, 3};     // quadrangle: order 2 along x, 3 along y
same.size();       // 1: one order given for every direction
same[1];           // 3: an order given once applies to every direction
aniso[1];          // 3
aniso.isotropic(); // false
```

## 4. Reference elements

```cpp
template <class T, int Dim>
const ReferenceElement<T, Dim>& reference_element(Shape shape);
```

`fe::reference_element` returns the unique instance of the reference element of a shape, which cannot be copied. It throws if `dimension(shape) != Dim`. The shapes (`fe::Shape`) and their vertices are the following:

- `point` has the dimension 0, and its only vertex is the origin.
- `line` has the dimension 1, and its vertices are 0 and 1.
- `triangle` has the dimension 2, and its vertices are (0,0), (1,0) and (0,1).
- `quadrangle` has the dimension 2, and its vertices are (0,0), (1,0), (1,1) and (0,1).
- `tetrahedron` has the dimension 3, and its vertices are (0,0,0), (1,0,0), (0,1,0) and (0,0,1).
- `hexahedron` has the dimension 3, and its vertices are (0,0,0), (1,0,0), (1,1,0), (0,1,0), (0,0,1), (1,0,1), (1,1,1) and (0,1,1).
- `prism` has the dimension 3. It is the reference triangle times [0, 1], and its vertices are (0,0,0), (1,0,0) and (0,1,0) at the bottom, then (0,0,1), (1,0,1) and (0,1,1) at the top.
- `pyramid` has the dimension 3. Its base is the reference quadrangle, with the vertices (0,0,0), (1,0,0), (1,1,0) and (0,1,0), and its apex is (0,0,1).

The free functions `fe::dimension(shape)`, `fe::num_vertices(shape)` and `fe::is_simplex(shape)` give the dimension of a shape, its number of vertices, and whether it is a simplex. Prisms and pyramids are not simplices. Section 34 gathers what is particular to them.

**Numbering of the sub-entities.** A sub-entity is a vertex (dimension 0), an edge (dimension 1), a face (dimension 2), or the element itself (dimension Dim). Each sub-entity is given by its local vertices, in the order that defines its orientation:

- On the triangle, the edges are (1,2), (0,2) and (0,1), so edge i lies opposite vertex i.
- On the tetrahedron, the edges are (2,3), (1,3), (1,2), (0,3), (0,2) and (0,1). The faces are (1,2,3), (0,2,3), (0,1,3) and (0,1,2), so face i lies opposite vertex i.
- On the quadrangle, the edges are (0,1), (3,2), (0,3) and (1,2). The edges along x come first, then those along y, and each edge runs towards the positive axis.
- On the hexahedron, the edges along x are (0,1), (3,2), (4,5) and (7,6), the edges along y are (0,3), (1,2), (4,7) and (5,6), and the edges along z are (0,4), (1,5), (3,7) and (2,6). The faces are, in this order, x=0 (0,3,7,4), x=1 (1,2,6,5), y=0 (0,1,5,4), y=1 (3,2,6,7), z=0 (0,1,2,3) and z=1 (4,5,6,7).
- On the prism, the edges are those of the bottom triangle (1,2), (0,2) and (0,1), then those of the top triangle (4,5), (3,5) and (3,4), then the vertical edges (0,3), (1,4) and (2,5). The faces are the triangles z=0 (0,1,2) and z=1 (3,4,5), then the quadrangles (1,2,5,4), (0,2,5,3) and (0,1,4,3), so quadrangle i lies opposite the vertical edge i.
- On the pyramid, the edges are those of the base, (0,1), (3,2), (0,3) and (1,2), in the order of the quadrangle, then the edges to the apex (0,4), (1,4), (2,4) and (3,4). The faces are the base (0,1,2,3), then the triangles (0,1,4), (3,2,4), (0,3,4) and (1,2,4), which stand on the edges of the base in their order.
- On every shape, the edges of a face keep the orientation that they have in the element.

**Member functions.** A reference element has the following member functions:

- `shape()` returns the shape.
- `num_entities(d)` returns the number of sub-entities of dimension `d`, which is 1 for `d = Dim`.
- `entity_vertices(d, i)` returns the local vertices of sub-entity `(d, i)`, as `Indices`.
- `entity_shape(d, i)` returns the shape of sub-entity `(d, i)`.
- `vertices()` returns the coordinates of the vertices, as a `Dim x num_vertices` matrix.
- `measure()` returns the length, area or volume of the element, and `centroid()` returns the mean of its vertices.
- `contains(x, tolerance)` returns true if the point `x` is inside the element, up to `tolerance`.
- `barycentric(x, lambda)` writes the barycentric coordinates of the points `x` into `lambda`, a `(Dim + 1) x n` matrix. It exists on simplices only.
- `entity_map<EDim>(i)` returns an `AffineMap<T, Dim, EDim>`, which maps the reference element of sub-entity `i` onto that sub-entity: `x = origin + jacobian * xi`.
- `outward_normal(f)` returns the unit outward normal of facet `f`.
- `facet_normal(f)` returns the normal that the degrees of freedom use. It is scaled by the measure of the facet, and oriented by the order of the vertices of the facet, so it may point inwards.
- `num_symmetries()`, `symmetry(s)` and `symmetry_map(s)` describe the symmetry group of the element: the number of symmetries, and the permutation of the vertices and the affine map of each symmetry. The prism has 12 symmetries and the pyramid has 8.

```cpp
const fe::ReferenceElement<double, 2>& tri = fe::reference_element<double, 2>(fe::Shape::triangle);

tri.vertices();          // [0 1 0; 0 0 1]: one vertex per column
tri.num_entities(1);     // 3 edges
tri.measure();           // 0.5
tri.centroid();          // (1/3, 1/3)

const fe::Indices v = tri.entity_vertices(1, 0);  // edge 0 goes from local vertex 1 to local vertex 2
v[0]; v[1];                                       // 1, 2
tri.entity_shape(1, 0);                           // fe::Shape::line

// Map from the reference line [0, 1] onto edge 0: x = origin + jacobian * t.
const fe::AffineMap<double, 2, 1>& edge = tri.entity_map<1>(0);
edge.origin;      // (1, 0): vertex 1
edge.jacobian;    // (-1, 1): the edge vector, from vertex 1 to vertex 2
Eigen::Matrix<double, 1, 1> t;
t << 0.25;
edge.origin + edge.jacobian * t;  // (0.75, 0.25)

// Normals. facet_normal follows the orientation of the facet and is scaled by its length.
tri.facet_normal(0);     // (1, 1): length sqrt(2) = length of edge 0, outward here
tri.outward_normal(0);   // (0.707107, 0.707107)
tri.facet_normal(1);     // (1, 0): edge 1 goes from vertex 0 to vertex 2, so this one points inwards
tri.outward_normal(1);   // (-1, 0)

tri.contains(Eigen::Vector2d(0.2, 0.2), 1e-12);  // true
tri.contains(Eigen::Vector2d(0.6, 0.6), 1e-12);  // false

fe::Matrix<double> lambda(3, 1);
tri.barycentric(fe::PointMatrix<double, 2>(Eigen::Vector2d(0.2, 0.3)), lambda);  // (0.5, 0.2, 0.3)

tri.num_symmetries();    // 6

const auto& hex = fe::reference_element<double, 3>(fe::Shape::hexahedron);
hex.num_entities(2);           // 6 faces
hex.entity_vertices(2, 0);     // {0, 3, 7, 4}: the face x = 0
```

## 5. Orientation of shared sub-entities

Two cells that share an edge or a face usually list its vertices in different orders. The orientation index identifies the permutation between the local order of a cell and the order that every cell agrees on, which is the order of increasing global vertex numbers. It is what `dof_transformation` (section 9.5) needs. The following functions deal with orientations:

- `fe::num_orientations(shape)` returns the number of orientations of a shape: 1 for the point, 2 for the line, 6 for the triangle, 8 for the quadrangle, 24 for the tetrahedron and 48 for the hexahedron.
- `fe::orientation(shape, global_vertices)` returns the orientation index of a sub-entity, from the global numbers of its vertices, given in the local order of the cell. The index 0 means that both orders agree. This function exists for the point, the line, the triangle and the quadrangle.
- `fe::orientation_map<T, EDim>(shape, o)` returns an `AffineMap<T, EDim, EDim>`. It sends the reference coordinates of a point of the sub-entity, in the order of the cell, to its coordinates in the agreed order. It is the identity for `o = 0`.

```cpp
const auto& tri = fe::reference_element<double, 2>(fe::Shape::triangle);
const fe::Index cell[3] = {17, 5, 42};                    // global numbers of the triangle's vertices
const fe::Indices ev = tri.entity_vertices(1, 0);         // local vertices (1, 2) of edge 0
const fe::Index edge[2] = {cell[ev[0]], cell[ev[1]]};     // global numbers (5, 42)
fe::orientation(fe::Shape::line, edge);                   // 0: the edge runs in increasing global order

const fe::Index reversed[2] = {42, 5};
fe::orientation(fe::Shape::line, reversed);               // 1: reversed

const fe::Index face[3] = {8, 3, 5};
fe::orientation(fe::Shape::triangle, face);               // 3: one of the 6 permutations

const auto& flip = fe::orientation_map<double, 1>(fe::Shape::line, 1);
flip.origin(0); flip.jacobian(0, 0);                      // 1, -1: t -> 1 - t
```

## 6. Quadrature

The quadrature rules are given by the following functions and members:

- `fe::quadrature<T, Dim>(shape, orders, family = gauss_legendre)` returns a rule that is exact up to `orders`. On the line, the quadrangle and the hexahedron, one order can be given per direction.
- `fe::entity_quadrature<T, Dim>(parent, d, i, orders, family)` returns a rule on sub-entity `(d, i)` of the shape `parent`, with its points in the coordinates of the parent. Its weights sum to the measure of the sub-entity.
- `rule.points()` returns the points, as a `Dim x size()` matrix. `rule.weights()` returns the weights, which sum to the measure of the shape, and `rule.size()` returns the number of points.
- `rule.shape()` returns the shape, `rule.family()` returns the family, and `rule.orders()` returns the degree of exactness in each direction, which is at least the requested one.
- `rule.symmetric()` returns true if the rule is invariant under the symmetries of its shape.
- `rule.factor(d)` returns the 1D rule of direction `d`. It exists for tensor rules only.

The family `QuadratureFamily::gauss_legendre` exists on every shape. On simplices, it gives symmetric rules up to the order 40, and collapsed Gauss-Jacobi rules beyond. On the prism, a rule is the product of a triangle rule and a Gauss rule along z. On the pyramid, it is the collapsed product of two Gauss-Legendre rules on the base and of a Gauss-Jacobi rule along z. These two shapes take one order only, and their rules are not symmetric. The family `QuadratureFamily::gauss_lobatto` exists on the point, the line, the quadrangle and the hexahedron.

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

## 7. Orthonormal polynomials and 1D tools

The following functions give orthonormal polynomials and 1D tools:

- `fe::orthonormal_size(shape, degrees, space)` returns the number of polynomials of the space.
- `fe::orthonormal_polynomials<T, Dim>(shape, degrees, space, x, out, derivative = 0)` writes the values (`derivative = 0`), the first derivatives (1) or the second derivatives (2) of the orthonormal basis at the points `x`, with the layouts of section 2.
- `fe::jacobi<T>(n, alpha, beta, x, out, derivative = 0)` writes the Jacobi polynomials P_0 to P_n on [-1, 1], which are the Legendre polynomials when alpha = beta = 0.
- `fe::gauss_jacobi<T>(n, alpha, beta, points, weights)` computes the n-point Gauss-Jacobi rule on [-1, 1].
- `fe::gauss_lobatto_jacobi<T>(n, alpha, beta, points, weights)` computes the n-point Gauss-Lobatto-Jacobi rule on [-1, 1].

The orthonormal polynomials are products of Legendre polynomials on the line, the quadrangle and the hexahedron, and Dubiner polynomials on simplices. On the prism, they are the products of the Dubiner polynomials of the triangle and of the Legendre polynomials in z. On the pyramid, they are the orthonormal basis of Bergot, Cohen and Durufle, whose functions are rational. They are normalised for the mean value: the mean of phi_i phi_j over the element is delta_ij, so phi_0 = 1. The polynomial space `fe::PolynomialSpace` is either `total_degree` (P_p, on every shape) or `tensor`. On the line, the quadrangle and the hexahedron, `tensor` is Q_p, with one degree per direction. On the prism and the pyramid, `tensor` is the space of the Lagrange element of the shape (section 34), with one degree only.

```cpp
const auto& tri = fe::reference_element<double, 2>(fe::Shape::triangle);
const auto& q = fe::quadrature<double, 2>(fe::Shape::triangle, 4);
const int n = fe::orthonormal_size(fe::Shape::triangle, 2, fe::PolynomialSpace::total_degree);  // 6
fe::Matrix<double> phi(n, q.size());
fe::orthonormal_polynomials<double, 2>(fe::Shape::triangle, 2, fe::PolynomialSpace::total_degree, q.points(), phi);
// Mean-value Gram matrix: the identity (up to 4e-16). phi(0, k) = 1 at every point.
const fe::Matrix<double> gram = phi * q.weights().asDiagonal() * phi.transpose() / tri.measure();

fe::Matrix<double> grad(n, 2 * q.size());  // first derivatives: Dim columns per point
fe::orthonormal_polynomials<double, 2>(fe::Shape::triangle, 2, fe::PolynomialSpace::total_degree, q.points(), grad, 1);

fe::Vector<double> s(3);
s << -1, 0, 1;
fe::Matrix<double> legendre(4, 3);
fe::jacobi<double>(3, 0.0, 0.0, s, legendre);  // rows P_0..P_3: [1 1 1; -1 0 1; 1 -0.5 1; -1 0 1]

fe::Vector<double> points, weights;
fe::gauss_jacobi<double>(3, 0.0, 0.0, points, weights);  // (-0.774597, 0, 0.774597), (0.555556, 0.888889, 0.555556)
```

## 8. Creating finite elements

### 8.1 Families and classes

An element is described by four things, which are all given to its constructor. Its class says what can be evaluated, and in which dimension: `ScalarElement<T, Dim>`, `HdivElement<T, Dim>` or `HcurlElement<T, Dim>`. Its family (`fe::Family`) fixes the space and its degrees of freedom on every shape. Its shape is the reference element. Finally, its orders and options give the degrees and the points.

The families are the following:

- `Lagrange` is a scalar family. Its space is H1, with P_p on simplices, Q_p on the line, the quadrangle and the hexahedron, and the spaces of section 34 on the prism and the pyramid. It exists on every shape for p >= 1, and its DOFs are values at points.
- `Serendipity` is a scalar family. Its space is H1, made of the polynomials of superlinear degree at most p (Arnold-Awanou). It exists on the quadrangle and the hexahedron for p >= 1, and its DOFs are values at points.
- `DG` and `DG_points` are scalar families. Their space is L2, made of discontinuous P_p functions or of the functions of the Lagrange space of the shape, and they exist on every shape for p >= 0. The DOFs of `DG` are modal, because its basis is orthonormal, and those of `DG_points` are values at points.
- `RT` and `RT_points` are H(div) families, used with `HdivElement`. They are the Raviart-Thomas elements, and they exist in 2D and 3D for k >= 0.
- `BDM` and `BDM_points` are H(div) families. They are the Brezzi-Douglas-Marini elements (Arnold-Awanou on the hexahedron), and they exist in 2D and 3D for k >= 1.
- `N1` and `N1_points` are H(curl) families, used with `HcurlElement`. They are the Nedelec elements of the first kind, and they exist in 2D and 3D for k >= 0.
- `N2` and `N2_points` are H(curl) families. They are the Nedelec elements of the second kind (Arnold-Awanou on the hexahedron), and they exist in 2D and 3D for k >= 1.

The vector families do not exist on prisms and pyramids yet, and they throw there. For the vector families, the plain names have integral degrees of freedom: mean values of the normal or tangential component (or of the field, inside the element) against orthonormal polynomials. The `_points` versions have point values as degrees of freedom. Both versions of a family span the same space; only the basis changes.

### 8.2 Options

The options are given by `fe::ElementOptions{nodes, space}`. The member `nodes` (`fe::NodeFamily`) chooses the points:

- `standard`, the default, chooses the default points of the family, and it is replaced by the explicit value in the key of the element. It is allowed for every family.
- `equispaced` gives a closed lattice, with the vertices included. It is the default of Lagrange and Serendipity and the only choice of BDM_points and N2_points, and it is also allowed for DG_points.
- `equispaced_open` gives an open lattice, strictly inside the element; these are the Graglia-Wilton-Peterson points of RT and N1. It is the default of RT_points and N1_points, and it is also allowed for DG_points.
- `gauss_lobatto` gives Gauss-Lobatto points. It is allowed for Lagrange, Serendipity and DG_points on the line, the quadrangle and the hexahedron.
- `gauss` gives Gauss points. It is allowed for DG_points on the line, the quadrangle and the hexahedron, and for RT_points and N1_points on the quadrangle and the hexahedron.
- `padua` gives points based on the Padua points, for P_p. It is the default and the only choice of DG_points with P_p on the quadrangle and the hexahedron.

The member `space` (`fe::PolynomialSpace`) matters only for `DG` and `DG_points` on the quadrangle, the hexahedron, the prism and the pyramid. There it is either `tensor` (the default, the space of Lagrange: Q_p on the first two) or `total_degree` (P_p). Elsewhere, the family fixes it. On the prism and the pyramid, only the points `standard` and `equispaced` are allowed (and `equispaced_open` for DG_points).

Orders per direction, such as `{2, 3}`, are possible only with the tensor spaces of the quadrangle and the hexahedron. These are the spaces of Lagrange, DG and DG_points with Q_p, and of RT, N1 and their point versions.

### 8.3 Constructors and keys

```cpp
ScalarElement(Family family, Shape shape, Orders degrees, ElementOptions options = {});
explicit ScalarElement(const ElementKey& key);   // same for HdivElement and HcurlElement
```

`fe::ElementKey{family, shape, orders, options}` describes an element completely. It can be compared with `==` and hashed (`std::hash<fe::ElementKey>`), so it can be used as a key of an `std::unordered_map`. `fe::normalize(key)` returns the normalised key, which is what `element.key()` reports: `standard` nodes are replaced by the explicit default, and the space is fixed. `normalize` throws for invalid keys.

```cpp
const fe::ScalarElement<double, 2> p3(fe::Family::Lagrange, fe::Shape::triangle, 3);     // 10 functions
const fe::HdivElement<double, 2> rt(fe::Family::RT, fe::Shape::triangle, 1);              // 8 functions
const fe::HcurlElement<double, 3> n1(fe::Family::N1_points, fe::Shape::hexahedron, {1, 2, 2},
                                     {fe::NodeFamily::gauss});                            // 104 functions
const fe::ScalarElement<double, 2> dg(fe::Family::DG, fe::Shape::quadrangle, 2,
                                      {fe::NodeFamily::standard, fe::PolynomialSpace::total_degree});  // P_2: 6

const fe::ElementKey key = p3.key();
key.options.nodes;   // fe::NodeFamily::equispaced: "standard" was made explicit
key.options.space;   // fe::PolynomialSpace::total_degree
fe::normalize({fe::Family::DG_points, fe::Shape::triangle, 2, {}}).options.nodes;  // equispaced_open

// Same element from its key, and copies: all share the same tables.
const fe::ScalarElement<double, 2> again(key);
const fe::ScalarElement<double, 2> copy = p3;
&copy.dof_points() == &p3.dof_points();   // true
&again.dof_points() == &p3.dof_points();  // true

// Invalid descriptions throw.
try {
  const fe::HdivElement<double, 2> wrong(fe::Family::Lagrange, fe::Shape::triangle, 1);
} catch (const std::invalid_argument& e) {
  // e.what(): "fe: HdivElement: Lagrange is not an H(div) family"
}
// fe::ScalarElement<double, 2>(fe::Family::Lagrange, fe::Shape::triangle, 2, {fe::NodeFamily::gauss}) throws:
// "fe: Lagrange on the triangle: the node family gauss is not available"
```

## 9. Members common to all elements

These members are defined in `fe::FiniteElement<T, Dim>`, the base of the three classes.

### 9.1 Identification

The following members identify an element:

- `key()` returns the normalised `ElementKey`.
- `family()`, `shape()` and `orders()` return the parts of the key.
- `map_type()` says how the functions are mapped to a physical cell (`fe::MapType`, section 11.4). It is `identity` for Lagrange, Serendipity and DG, `contravariant_piola` for RT and BDM, and `covariant_piola` for N1 and N2.
- `size()` returns the number of basis functions, which is equal to the number of DOFs.
- `value_size()` returns 1 for scalar elements, and `Dim` for vector elements.

### 9.2 Degrees of freedom: `entity_dofs`, `dof_points`, `lexicographic_order`

**Numbering.** Every DOF is owned by exactly one sub-entity: a vertex, an edge, a face or the interior. The DOFs are numbered sub-entity after sub-entity: all the vertices, then all the edges, then all the faces, and then the interior, in the numbering of section 4. Inside a sub-entity, they follow the order of the element defined on the reference element of that sub-entity, for example along an edge from its first vertex to its second.

The following members describe the DOFs:

- `entity_dofs(d, i)` returns the DOFs owned by sub-entity `(d, i)`, as `Indices`. The list is empty when the sub-entity owns none, as for the vertices of vector elements, for the edges of 3D H(div) elements, and for every sub-entity but the interior with DG. It throws for an invalid `(d, i)`.
- `dof_points()` returns a `Dim x size()` matrix whose column `i` is the location of DOF `i`. For point DOFs (Lagrange, Serendipity and the `_points` families), it is the point itself. For moments (DG, RT, BDM, N1, N2), it is the centroid of the sub-entity that owns the DOF. Several DOFs can share a point.
- `dof_directions()` exists for vector elements only, and returns a `Dim x size()` matrix with the direction of each DOF. It is the scaled facet normal for the DOFs of H(div) facets, and the edge vector or the face tangents for H(curl) elements. For the point versions inside the element, it is the direction of the component that the DOF measures. It is zero for the interior moments of BDM and N2, which are tested against vector fields.
- `lexicographic_order()` exists for the tensor-product elements on the line, the quadrangle and the hexahedron, which are Lagrange and DG_points with Q_p, RT_points and N1_points. Its entry `l` is the DOF of the l-th function in the lexicographic order of the points, with the first coordinate running fastest; vector elements list one component after the other. DG with Q_p returns the identity, because its modal basis is already ordered. The list is empty for the other elements.

```cpp
const fe::ScalarElement<double, 2> q3(fe::Family::Lagrange, fe::Shape::quadrangle, 3);  // 16 DOFs
q3.entity_dofs(0, 2);   // {2}: vertex 2, at (1, 1)
q3.entity_dofs(1, 0);   // {4, 5}: the two inner nodes of edge 0, from vertex 0 to vertex 1
q3.entity_dofs(1, 2);   // {8, 9}: edge 2, from vertex 0 to vertex 3
q3.entity_dofs(2, 0);   // {12, 13, 14, 15}: the interior

for (int i : q3.entity_dofs(1, 0))
  std::cout << q3.dof_points().col(i).transpose() << '\n';  // (1/3, 0), then (2/3, 0)

// Lexicographic order of the nodes: row y = 0, then y = 1/3, ...
q3.lexicographic_order();  // {0, 4, 5, 1,  8, 12, 13, 10,  9, 14, 15, 11,  3, 6, 7, 2}

// q3.entity_dofs(1, 4) throws: "fe: no sub-entity 4 of dimension 1"
```

The next example is a vector element with point DOFs:

```cpp
const fe::HdivElement<double, 2> rt(fe::Family::RT_points, fe::Shape::triangle, 1);  // 8 DOFs
rt.entity_dofs(0, 0).size();   // 0: H(div) elements have no vertex DOFs
rt.entity_dofs(1, 0);          // {0, 1}
rt.entity_dofs(2, 0);          // {6, 7}
// DOF  point          direction
//  0   (2/3, 1/3)     (1, 1)    normal component on edge 0 (scaled normal)
//  1   (1/3, 2/3)     (1, 1)
//  2   (0, 1/3)       (1, 0)    edge 1: facet_normal(1)
//  3   (0, 2/3)       (1, 0)
//  4   (1/3, 0)       (0, -1)   edge 2
//  5   (2/3, 0)       (0, -1)
//  6   (1/3, 1/3)     (1, 2)    interior: two components at the same point
//  7   (1/3, 1/3)     (-1, 1)
rt.dof_points().col(6); rt.dof_directions().col(6);

const fe::HdivElement<double, 2> rti(fe::Family::RT, fe::Shape::triangle, 1);  // integral version
rti.dof_points().col(0);   // (0.5, 0.5): centroid of edge 0 (a moment has no single point)
rti.dof_points().col(6);   // (1/3, 1/3): centroid of the triangle
```

### 9.3 Interpolation: `interpolation_points`, `interpolation_matrix`

Every element computes the DOFs of a function `f` the same way, whatever its kind of DOFs:

```
dofs = interpolation_matrix() * F,   F = values of f at interpolation_points()
```

The two members involved are the following:

- `interpolation_points()` returns the points X where `f` must be evaluated, as a `Dim x m` matrix. These are the DOF points for point DOFs, and quadrature points for moments.
- `interpolation_matrix()` returns the matrix I, of size `size() x (value_size() * m)`. The vector F stores `value_size()` components per point, one point after the other.

The interpolant is the sum over i of `dofs_i phi_i`, and `interpolation_matrix() * bf(interpolation_points()).transpose()` is the identity.

```cpp
// Scalar: f(x, y) = sin(x) y with Lagrange P3.
const fe::ScalarElement<double, 2> p3(fe::Family::Lagrange, fe::Shape::triangle, 3);
const fe::PointMatrix<double, 2>& X = p3.interpolation_points();      // 10 points: the nodes
fe::Vector<double> f(X.cols());
for (Eigen::Index j = 0; j < X.cols(); ++j) f(j) = std::sin(X(0, j)) * X(1, j);
const fe::Vector<double> dofs = p3.interpolation_matrix() * f;        // here: the identity

// Value of the interpolant at (0.3, 0.4): sum of dofs_i phi_i.
const fe::PointMatrix<double, 2> at = Eigen::Vector2d(0.3, 0.4);
const double value = (p3.bf(at).transpose() * dofs)(0);               // 0.118438 (exact: 0.118208)

// Vector: u(x, y) = (x^2, x y) with RT_1 (moments, computed with quadrature points).
const fe::HdivElement<double, 2> rt(fe::Family::RT, fe::Shape::triangle, 1);
const fe::PointMatrix<double, 2>& Y = rt.interpolation_points();      // 18 quadrature points
fe::Vector<double> u(2 * Y.cols());                                   // (u_x, u_y) point after point
for (Eigen::Index j = 0; j < Y.cols(); ++j) u.segment<2>(2 * j) = Eigen::Vector2d(Y(0, j) * Y(0, j), Y(0, j) * Y(1, j));
const fe::Vector<double> c = rt.interpolation_matrix() * u;           // 8 DOFs
rt.bf(at).transpose() * c;          // (0.09, 0.12): u is in RT_1, so it is reproduced
(rt.div_bf(at).transpose() * c)(0); // 0.9 = div u at (0.3, 0.4)
```

### 9.4 Traces: `trace`

```cpp
const fe::Trace& trace(int d, int i) const;   // d < Dim
struct Trace {
  ElementKey element;      // the element on the sub-entity's reference element, with explicit points
  std::vector<int> dofs;   // the volume DOFs whose functions are non-zero on the sub-entity, in the trace element's order
};
```

On sub-entity `(d, i)`, the restriction of the basis is a selection. Function `dofs[k]`, restricted to the sub-entity, is function `k` of the trace element. Every other function is zero there; for H(div) elements this holds for its normal component, and for H(curl) elements for its tangential components.

The trace element is built with `ScalarElement<T, d>(trace.element)`, or with `HcurlElement<T, 2>` for the faces of 3D H(curl) elements. It depends on the family:

- For Lagrange, it is Lagrange on the vertices, edges and faces, with the same points.
- For Serendipity, it is Lagrange on the vertices and edges, and Serendipity on the faces of the hexahedron.
- For RT and BDM, the trace is the normal component on the facets. The trace element is DG on the facet, or DG_points with the same points for the point versions. On the faces of a hexahedron, it is Q_k for RT and P_k for BDM, with Padua points for BDM_points.
- For N1 and N2, the trace element of an edge is DG on the line, for the tangential component. On the faces of a 3D element, it is the 2D element of the same family.

`trace` throws for DG and DG_points, which have no trace DOFs, for the vertices of the vector elements, and for the edges of 3D H(div) elements.

**Difference from `entity_dofs`.** `entity_dofs(d, i)` lists only the DOFs owned by the sub-entity, while `trace(d, i).dofs` lists all the DOFs whose functions see it, including those owned by its vertices and edges.

```cpp
const fe::ScalarElement<double, 2> p3(fe::Family::Lagrange, fe::Shape::triangle, 3);
const fe::Trace& t = p3.trace(1, 0);
t.element;              // Lagrange, line, order 3, equispaced nodes
t.dofs;                 // {1, 2, 3, 4}: vertices 1 and 2 of the triangle, then the 2 nodes of edge 0
p3.entity_dofs(1, 0);   // {3, 4}: only the DOFs owned by the edge

// Check of the selection at points s of the edge.
const fe::ScalarElement<double, 1> line(t.element);
const auto& edge = fe::reference_element<double, 2>(fe::Shape::triangle).entity_map<1>(0);
fe::PointMatrix<double, 1> s(1, 3);
s << 0.1, 0.5, 0.8;
fe::PointMatrix<double, 2> x(2, 3);
for (int j = 0; j < 3; ++j) x.col(j) = edge.origin + edge.jacobian * s.col(j);
fe::Matrix<double> volume = p3.bf(x);           // 10 x 3
const fe::Matrix<double> restricted = line.bf(s);  // 4 x 3
// volume.row(t.dofs[k]) == restricted.row(k) for k = 0..3 (up to 4e-16); the other rows are 0.

// Other families.
const fe::HdivElement<double, 3> bdm(fe::Family::BDM_points, fe::Shape::hexahedron, 2);
bdm.trace(2, 0).element;   // DG_points, quadrangle, P_2, padua: 6 DOFs
const fe::HcurlElement<double, 3> n2(fe::Family::N2, fe::Shape::tetrahedron, 2);
n2.trace(1, 0).element;    // DG on the line
n2.trace(2, 0).element;    // N2 on the triangle
```

### 9.5 Conformity: `dof_transformation`, `dof_conversion`

#### `dof_transformation(d, i, o)`

On a mesh, neighbouring cells must agree on the DOFs of the vertices, edges and faces they share. They may see a shared edge or face in different orientations.

`dof_transformation(d, i, o)` returns the matrix T that recombines the basis functions owned by sub-entity `(d, i)`, when that sub-entity has orientation `o` in the cell (`fe::orientation`, section 5). After recombination, owned function `a` is the function of DOF `a` in the agreed orientation, which is the same in every cell.

If Phi holds the values of the owned functions, one row each in the order of `entity_dofs(d, i)`, the recombined functions are `T * Phi`. The matrix T is a permutation, possibly with sign changes, for Lagrange, Serendipity and most point versions. It is a small dense block for the integral versions on faces, and for the faces of hexahedra whose points are not symmetric. For the vertices and for the interior, T is the identity, and only the orientation 0 exists. `dof_transformation` throws for an orientation that swaps the axes of a face with different orders per direction.

```cpp
const fe::ScalarElement<double, 2> p3(fe::Family::Lagrange, fe::Shape::triangle, 3);
p3.dof_transformation(1, 0, 1);   // [0 1; 1 0]: a reversed edge sees its 2 nodes in the other order
const fe::HcurlElement<double, 2> n1(fe::Family::N1, fe::Shape::triangle, 1);
n1.dof_transformation(1, 0, 1);   // [-1 0; 0 1]: the tangent flips; moment 0 (circulation) changes sign,
                                  // moment 1 (against an odd polynomial) does not
```

As an example, two P3 triangles share the edge with the global vertices {1, 2}. Cell A has the global vertices (0, 1, 2), at (0,0), (1,0) and (0,1). Cell B has the global vertices (3, 2, 1), at (1,1), (0,1) and (1,0). In both cells, the shared edge is local edge 0 (local vertices 1 and 2), but B sees it reversed.

```cpp
const auto& tri = fe::reference_element<double, 2>(fe::Shape::triangle);
const fe::Indices ev = tri.entity_vertices(1, 0);                  // (1, 2)
const fe::Index cell_b[3] = {3, 2, 1};
const fe::Index global[2] = {cell_b[ev[0]], cell_b[ev[1]]};        // (2, 1)
const int o = fe::orientation(fe::Shape::line, global);            // 1 (cell A: 0)
const fe::Matrix<double>& T = p3.dof_transformation(1, 0, o);      // [0 1; 1 0]

// Physical points of the owned DOFs {3, 4} of edge 0, in each cell's own order:
//   cell A: (2/3, 1/3), (1/3, 2/3)      cell B: (1/3, 2/3), (2/3, 1/3)
// After T (T * points, rows = DOFs), both cells list (2/3, 1/3) then (1/3, 2/3): the recombined functions
// T * Phi of the two cells are the same global functions, with the same global numbers.
```

**Recipe for assembly.** The DOFs are assembled in three steps:

1. Number the DOFs of each mesh entity (vertex, edge, face and cell) once.
2. In each cell, map `entity_dofs(d, i)` to the numbers of the matching mesh entity.
3. For the sub-entities whose orientation `o` is not 0, apply `dof_transformation(d, i, o)` to the rows of the local basis. Equivalently, apply it to the local matrix as `B A B^T`, where B is the identity except for the block T.

#### `dof_conversion(d, i, target)`

`dof_conversion` is used for mixed meshes in conversion mode. It applies to the families with points, on edges and faces. It returns the matrix C that turns the DOFs of this element on the closure of sub-entity `(d, i)` into the DOFs owned by the sub-entity in the point family `target`. The columns of C follow `trace(d, i).dofs`, and its rows are the owned DOFs of the target element. It is needed when a cell uses other points than its neighbours on a shared sub-entity, for example a Gauss-Lobatto quadrangle next to an equally spaced triangle.

```cpp
// A Lagrange Q3 quadrangle with Gauss-Lobatto points, next to triangles with equally spaced points.
const fe::ScalarElement<double, 2> quad(fe::Family::Lagrange, fe::Shape::quadrangle, 3, {fe::NodeFamily::gauss_lobatto});
const fe::Matrix<double> C = quad.dof_conversion(1, 0, fe::NodeFamily::equispaced);  // 2 x 4
const fe::Trace& t = quad.trace(1, 0);                                               // 4 DOFs: 2 vertices + 2 edge nodes

// DOFs of f(x, y) = x^3 on the quadrangle, then its edge-0 DOFs at the equally spaced points.
const fe::PointMatrix<double, 2>& X = quad.interpolation_points();
fe::Vector<double> f(X.cols());
for (Eigen::Index j = 0; j < X.cols(); ++j) f(j) = std::pow(X(0, j), 3);
const fe::Vector<double> u = quad.interpolation_matrix() * f;
fe::Vector<double> on_closure(static_cast<Eigen::Index>(t.dofs.size()));
for (std::size_t k = 0; k < t.dofs.size(); ++k) on_closure(static_cast<Eigen::Index>(k)) = u(t.dofs[k]);
C * on_closure;   // (0.037037, 0.296296) = f at x = 1/3 and x = 2/3 on edge 0
```

## 10. Evaluating scalar elements

`ScalarElement<T, Dim>` is used for Lagrange, Serendipity, DG and DG_points. For n points, its members give the following results:

- `bf(x)` gives the values, as a `size() x n` matrix.
- `grad_bf(x)` gives the gradients, as a `size() x (Dim * n)` matrix. Column `Dim * q + a` holds the derivative d/dx_a at point q.
- `partial_bf(a, x)` gives the derivative d/dx_a, as a `size() x n` matrix. These are exactly the matching columns of `grad_bf`.
- `hessian_bf(x)` gives the second derivatives, as a `size() x (Dim^2 * n)` matrix. Column `Dim^2 * q + Dim * a + b` holds d2 / dx_a dx_b at point q.
- `laplacian_bf(x)` gives the Laplacians, as a `size() x n` matrix.

Each function has two forms. The form `Matrix<T> bf(x)` allocates and returns the result. The form `void bf(x, out)` writes into storage that you allocated with the right size, which can be a `Matrix`, some of its columns or a `Map`. Use the second form in loops over cells, so that nothing is allocated there. The input `x` is any `PointsIn`: a `PointMatrix`, a block of columns, or a `Map` over your own memory.

```cpp
const fe::ScalarElement<double, 2> p2(fe::Family::Lagrange, fe::Shape::triangle, 2);  // 6 functions
fe::PointMatrix<double, 2> x(2, 2);
x << 0.2, 0.5,
     0.3, 0.1;
const fe::Matrix<double> v   = p2.bf(x);            // 6 x 2
const fe::Matrix<double> g   = p2.grad_bf(x);       // 6 x 4: (d/dx, d/dy) at point 0, then at point 1
const fe::Matrix<double> dy  = p2.partial_bf(1, x); // 6 x 2
const fe::Matrix<double> h   = p2.hessian_bf(x);    // 6 x 8: (xx, xy, yx, yy) at point 0, then at point 1
const fe::Matrix<double> lap = p2.laplacian_bf(x);  // 6 x 2

v.colwise().sum();   // (1, 1): Lagrange bases sum to 1
g(3, 2 * 1 + 1);     // 2: d phi_3 / dy at point 1 ...
dy(3, 1);            // 2: ... the same value
h(3, 4 * 0 + 2 * 0 + 1);  // 4: d2 phi_3 / dx dy at point 0
lap(3, 0);           // 0 = h(3, 0) + h(3, 3)
```

The next example builds the reference mass and stiffness matrices, with storage allocated once:

```cpp
const auto& q = fe::quadrature<double, 2>(fe::Shape::triangle, 4);
fe::Matrix<double> values(p2.size(), q.size()), gradients(p2.size(), 2 * q.size());
p2.bf(q.points(), values);          // writes into the caller's storage
p2.grad_bf(q.points(), gradients);

fe::Matrix<double> mass = fe::Matrix<double>::Zero(p2.size(), p2.size());
fe::Matrix<double> stiffness = fe::Matrix<double>::Zero(p2.size(), p2.size());
for (int k = 0; k < q.size(); ++k) {
  const double w = q.weights()(k);
  mass.noalias() += w * values.col(k) * values.col(k).transpose();
  const auto grad_k = gradients.middleCols(2 * k, 2);   // 6 x 2: the gradients at point k
  stiffness.noalias() += w * grad_k * grad_k.transpose();
}
mass.sum();                                 // 0.5 = area: the basis sums to 1
stiffness.rowwise().sum();                  // 0 (up to 4e-16): constants have no gradient
```

The points and the outputs can also live in your own memory, without copies:

```cpp
std::vector<double> coords = {0.2, 0.3, 0.5, 0.1};                    // x0 y0 x1 y1
Eigen::Map<const fe::PointMatrix<double, 2>> pts(coords.data(), 2, 2);
fe::Matrix<double> out(p2.size(), 2);
p2.bf(pts, out);                                                      // same values as p2.bf(x)

fe::Matrix<double> big = fe::Matrix<double>::Zero(p2.size(), 10);
p2.bf(x, big.middleCols(4, 2));                                       // writes columns 4 and 5 only
```

## 11. Evaluating H(div) and H(curl) elements

### 11.1 `HdivElement<T, Dim>` (RT, BDM; Dim = 2 or 3)

For n points, `bf(x)` gives the values, as a `size() x (Dim * n)` matrix, where the columns `Dim * q` to `Dim * q + Dim - 1` are the components at point q. `div_bf(x)` gives the divergences, as a `size() x n` matrix. `dof_directions()` is described in section 9.2.

### 11.2 `HcurlElement<T, Dim>` (N1, N2; Dim = 2 or 3)

For n points, `bf(x)` gives the values, as a `size() x (Dim * n)` matrix. `curl_bf(x)` gives the curls. In 2D, the curl is the scalar du_y/dx - du_x/dy, and the result is a `size() x n` matrix; in 3D, the curl is a vector, and the result is a `size() x (3 * n)` matrix. `dof_directions()` is described in section 9.2.

As for scalar elements, each function also has a non-allocating form: `bf(x, out)`, `div_bf(x, out)` and `curl_bf(x, out)`.

### 11.3 Examples

```cpp
const fe::HdivElement<double, 2> rt(fe::Family::RT, fe::Shape::triangle, 0);  // RWG / RT0: 3 functions
const fe::PointMatrix<double, 2> x = Eigen::Vector2d(0.25, 0.25);
rt.bf(x);       // [0.25 0.25; 0.75 -0.25; 0.25 -0.75]: (u_x, u_y) of each function
rt.div_bf(x);   // (2, -2, 2)
rt.dof_directions();  // columns (1, 1), (1, 0), (0, -1): facet_normal of edges 0, 1, 2

// The lowest DOF is the flux: u = (1, 2) has fluxes 3, 1, -2 through the scaled normals.
const fe::PointMatrix<double, 2>& X = rt.interpolation_points();
fe::Vector<double> f(2 * X.cols());
for (Eigen::Index j = 0; j < X.cols(); ++j) f.segment<2>(2 * j) = Eigen::Vector2d(1, 2);
rt.interpolation_matrix() * f;   // (3, 1, -2)

const fe::HcurlElement<double, 3> ned(fe::Family::N1, fe::Shape::tetrahedron, 0);  // Whitney: 6 functions
const fe::PointMatrix<double, 3> y = Eigen::Vector3d(0.1, 0.2, 0.3);
ned.bf(y);                    // 6 x 3
ned.curl_bf(y);               // 6 x 3: row i is the curl of function i
ned.curl_bf(y).row(0);        // (2, 0, 0): edge 0 = (2, 3), curl = 2 grad(lambda_2) x grad(lambda_3)
```

### 11.4 Mapping to a physical cell

Consider an affine cell `x = b + J x_ref`, where the values are given at the reference point x_ref; for a curved cell, J is evaluated at each point. The functions are mapped according to `map_type()`:

- With `identity` (Lagrange, Serendipity, DG), the value is u = u_ref, and the gradient is grad u = J^-T grad_ref u_ref.
- With `contravariant_piola` (RT, BDM), the value is u = J u_ref / det J, and the divergence is div u = div_ref u_ref / det J.
- With `covariant_piola` (N1, N2), the value is u = J^-T u_ref. In 3D, the curl is curl u = J curl_ref u_ref / det J; in 2D, the scalar curl is curl u = curl_ref u_ref / det J.

Because of the block layout, the components at each point are given by one small product: `J * phi.middleCols(Dim * q, Dim).transpose()`.

## 12. Derivative matrices

```cpp
Matrix<T> derivative_matrix(const From& from, const To& to);
```

`derivative_matrix` returns the matrix D, of size `to.size() x from.size()`, such that

```
d(phi_j) = sum_i D(i, j) psi_i
```

where the phi_j are the basis functions of `from` and the psi_i those of `to`. The matrix D depends only on the reference element. It is exact: the function checks that the derivative is contained in `to`, and it throws otherwise, or if the shapes differ. The operator d depends on the classes of the two elements:

- From `ScalarElement` to `HcurlElement`, d is the gradient.
- From `ScalarElement<T, 2>` to `HdivElement<T, 2>`, d is the rotated gradient (dphi/dy, -dphi/dx).
- From `HcurlElement<T, 2>` to `ScalarElement<T, 2>`, d is the scalar curl.
- From `HcurlElement<T, 3>` to `HdivElement<T, 3>`, d is the curl.
- From `HdivElement` to `ScalarElement`, d is the divergence.

The orders must be chosen so that the elements form exact sequences:

- The first family, on all shapes, gives the sequence Lagrange of order p, N1 of order p-1, RT of order p-1, and DG of order p-1.
- The second family, on simplices, gives the sequence Lagrange of order p, N2 of order p-1, BDM of order p-2, and DG with P_{p-3}.
- The second family, on quadrangles and hexahedra, gives the sequence Serendipity of order p, N2 of order p-1, BDM of order p-2, and DG with P_{p-3}. In 2D, the sequence is Serendipity of order p, then N2 or BDM of order p-1, then DG with P_{p-2}. Lagrange with Q_p does not fit there, because its gradients are not in N2.

```cpp
const fe::ScalarElement<double, 2> p2(fe::Family::Lagrange, fe::Shape::triangle, 2);   // 6 functions
const fe::HcurlElement<double, 2> n1(fe::Family::N1, fe::Shape::triangle, 1);          // 8 functions
const fe::Matrix<double> G = fe::derivative_matrix(p2, n1);                             // 8 x 6

// u = sum_j c_j phi_j has gradient sum_i (G c)_i psi_i.
const fe::Vector<double> c = fe::Vector<double>::LinSpaced(p2.size(), 1.0, 2.0);
const fe::PointMatrix<double, 2> x = Eigen::Vector2d(0.3, 0.2);
p2.grad_bf(x).transpose() * c;        // (0.68, 0.4)
n1.bf(x).transpose() * (G * c);       // (0.68, 0.4): the same

const fe::ScalarElement<double, 2> dg(fe::Family::DG, fe::Shape::triangle, 1);
fe::derivative_matrix(n1, dg) * G;    // 0 (up to 1.5e-15): curl grad = 0

// Not contained: throws "fe: derivative_matrix: the derivative of Lagrange is not contained in N2 of this order".
// fe::derivative_matrix(fe::ScalarElement<double, 2>(fe::Family::Lagrange, fe::Shape::quadrangle, 2),
//                       fe::HcurlElement<double, 2>(fe::Family::N2, fe::Shape::quadrangle, 1));
const fe::ScalarElement<double, 2> s(fe::Family::Serendipity, fe::Shape::quadrangle, 2);
const fe::HcurlElement<double, 2> n2(fe::Family::N2, fe::Shape::quadrangle, 1);
fe::derivative_matrix(s, n2);         // 8 x 8: the serendipity element is the right H1 partner
```

## 13. Warnings

Some diagnostics are warnings, not errors: by default they are printed to `std::cerr`.

```cpp
fe::set_warning_handler([](std::string_view message) { my_log(message); });  // redirect
fe::set_warning_handler({});                                                  // silence
fe::warn("message");   // reports through the current handler; thread-safe, never throws
```

## 14. Meshes

Module 2 (`fe::mesh`, headers `fe/mesh/*.hpp`) holds meshes made of the elements of module 1. A mesh is a `fe::Mesh<T, Dim, SpaceDim>`: its cells have the dimension `Dim`, and its nodes have `SpaceDim` coordinates, with `0 <= Dim <= SpaceDim <= 3` and `SpaceDim = Dim` by default. A plane mesh is a `Mesh<T, 2>`, a BEM surface is a `Mesh<T, 2, 3>`, and a wire in the plane is a `Mesh<T, 1, 2>`.

**The geometry of a cell is an element of module 1.** Each cell has a Lagrange or serendipity element, of any order and with any node family. Its nodes are numbered like the DOFs of that element: the vertices first, then the edges, the faces and the interior, in the local order of module 0. The map of the cell is F(xi) = sum over i of x_i phi_i(xi), where x_i holds the coordinates of node i.

**One dimension, mixed shapes.** The cells of a mesh all have the dimension `Dim`, but triangles and quadrangles (or tetrahedra, pyramids, prisms and hexahedra) can be mixed, with any orders.

**No copies.** A mesh can be moved but not copied, and `clone()` makes a copy on purpose. The functions return views on the data of the mesh (`fe::Span`, `Eigen::Ref`), which remain valid while the mesh lives and its cells do not change.

**Threads.** The `const` member functions can be called from several threads. The topology (section 16) is built the first time it is used.

**Precompiled types.** The library is compiled for `float` and `double`, and for the 9 pairs (`Dim`, `SpaceDim`).

The header `fe/mesh/types.hpp` defines the following types:

- `fe::Span<V>` is a read-only view, with `begin()`, `end()`, `size()` and `[i]`.
- `fe::IndexMatrix` holds the cells given to the mesh, with one column per cell and one row per node.
- `fe::CellEntity` names a cell and one of its local sub-entities, in its members `cell` and `entity`.
- `fe::no_color` is `-1`, the colour of an entity that lies outside every physical group.
- `fe::MeshLink` links a mesh built by a function of section 22 to its source, through its members `cell`, `entity`, `mesh` and `node`.
- `fe::DerivedMesh<T, Dim, SpaceDim>` holds such a mesh and its link, in its members `mesh` and `link`.

## 15. Building a mesh

```cpp
fe::PointMatrix<double, 2> nodes(2, 5);
nodes << 0, 1, 1, 0, 2,  // x
    0, 0, 1, 1, 0.5;     // y
fe::Mesh<double, 2> mesh(std::move(nodes));  // the nodes are moved in, not copied
fe::IndexMatrix quadrangle(4, 1), triangle(3, 1);
quadrangle << 0, 1, 2, 3;  // one column per cell, its nodes in the order of the element
triangle << 1, 4, 2;
mesh.add_cells({fe::Family::Lagrange, fe::Shape::quadrangle, 1, {}}, quadrangle, {1});  // colour 1
mesh.add_cells({fe::Family::Lagrange, fe::Shape::triangle, 1, {}}, triangle, {2});      // colour 2

mesh.num_cells();      // 2
mesh.num_nodes();      // 5: every node, used or not
mesh.num_vertices();   // 5: the corners of the cells
mesh.num_entities(1);  // 6 edges (num_entities(d) for d = 0 to Dim)
mesh.cell_shape(1);    // fe::Shape::triangle; also cell_key(1), cell_orders(1)[0] = 1
mesh.cell_nodes(1);    // {1, 4, 2}
mesh.cell_element(1);  // the P1 triangle of module 1 (a light handle, shared by the cells of its kind)
mesh.bounding_box();   // (0, 0) to (2, 1)

mesh.nodes().col(4) << 2.0, 0.5;               // in place; the number of nodes cannot change
const fe::Mesh<double, 2> copy = mesh.clone();  // meshes are moved, or copied on purpose
```

`add_cells(key, cells, colors)` appends cells of one kind, given with one column per cell, and one colour per cell or none (`fe::no_color`). It throws `std::invalid_argument`, without changing the mesh, in the following cases: a family other than Lagrange or serendipity, a shape of another dimension, a wrong number of rows, a node out of range, two vertices on one node, or a wrong number of colours. For a node out of range, the message is `fe: Mesh::add_cells: node 9 of column 0 is not a node of the mesh (5 nodes)`.

High-order cells follow the DOF order of their element. For a triangle of order 2, the vertices come first, and then the middles of its edges (1, 2), (0, 2) and (0, 1):

```cpp
points << 0, 1, 0, 0.6, 0, 0.5,  // the middle of edge (1, 2) moved out to (0.6, 0.6)
    0, 0, 1, 0.6, 0.5, 0;
curved.add_cells({fe::Family::Lagrange, fe::Shape::triangle, 2, {}}, six);  // six = {0, 1, 2, 3, 4, 5}
curved.measure(0);  // 0.633333 (straight: 0.5)
```

`remove_unused_nodes()` removes the nodes that no cell uses, keeps the order and the colours of the other nodes, and returns the old number of each kept node.

## 16. Topology

The mesh numbers its vertices, edges and faces, and links them to the cells, the first time one of the functions below is called. Entities are numbered in order of first appearance, cell after cell, in local order; adding cells only appends new entities.

```cpp
mesh.cell_entities(0, 1);              // {0, 1, 2, 3}: the global numbers of the 4 edges of the square
mesh.cell_entity_orientations(0, 1);   // {0, 1, 0, 0}: their orientation indices (section 5)
mesh.cell_entities(1, 0);              // {1, 4, 2}: vertex numbers (dimension 0), not node numbers
mesh.vertex_node(4);                   // 4: the node of vertex 4
mesh.entity_vertices(1, 3);            // {1, 2}: node numbers, increasing (orientation 0)
mesh.entity_cells(1, 3);               // (0, 3) and (1, 1): the cells of edge 3 and its local number in them
for (const fe::CellEntity& other : mesh.neighbours(0, 3)) { /* cell 1, its facet 1 */ }
mesh.neighbours(0, 0).size();          // 0: facet 0 of cell 0 is on the boundary
mesh.conforming();                     // true
```

`cell_entity_orientations` gives, for each sub-entity of a cell, the index that `fe::orientation` (section 5) computes from the node numbers of its vertices. This index is what `dof_transformation` (section 9.5) needs.

`neighbours(cell, facet)` lists the cells on the other side of a facet. There is none on the boundary, one in a conforming mesh, and several where more than two cells meet, as at a junction of BEM panels. Across a hanging facet of a non-conforming mesh (section 23), it lists every fine cell from the coarse side, and the coarse cell from each fine side.

`hanging_map(cell, facet)`, called from a fine side of a hanging facet, gives an affine map (an `AffineMap<T, Dim, Dim - 1>`). This map goes from the reference coordinates of the facet, as `entity_map<Dim - 1>(facet)` of module 0 parametrizes it, to the reference coordinates of the coarse cell, which is the cell of `neighbours(cell, facet)`. A point of the fine facet and its image are the same physical point, also on curved cells. The function throws `std::invalid_argument` for a facet that is not a fine side, and for meshes of lines and points, where nothing hangs.

`conforming()` is false as long as a facet hangs. Only non-conforming refinement makes hanging facets, so a mesh built from cells or read from a file is conforming. A junction of three or more cells, such as BEM panels that share an edge, is conforming, because nothing hangs there.

## 17. Colours

Every cell, face, edge and node has a colour, which is an `int`: the physical group of a file, or `fe::no_color` (`-1`). The function `colors(d)` returns the colours of the entities of dimension `d`. For `d = Dim`, which is the default, it gives one colour per cell. For `0 < d < Dim`, it gives one colour per face or edge, numbered as in the topology. For `d = 0`, it gives one colour per node, for the vertices and the high-order nodes alike, so the colour of vertex v is `colors(0)[vertex_node(v)]`.

```cpp
const fe::Index right = mesh.cell_entities(0, 1)[3];  // the edge between the two cells (edge 3)
mesh.colors(1)[right] = 7;                            // writable views of fixed size
mesh.colors(0)[4] = 3;                                // colours of the nodes, by node number
mesh.color_names(1)[7] = "interface";                 // the names of the colours, per dimension
std::as_const(mesh).colors();                         // {1, 2}: the const version returns a std::vector
std::as_const(mesh).colors(0)[0];                     // -1: fe::no_color
```

Colours belong to the entities, not to their numbers. They follow the edges and faces when the cells change (through `add_cells`, `remove_unused_nodes` or `reverse_orientation`), but the numbering is then rebuilt, so ask for `colors(d)` again.

## 18. Geometry of cells

The geometry of a cell is evaluated at reference points of its shape (a `Dim x n` matrix), or at the points of a quadrature rule of module 0. For a rule, the mesh evaluates the basis once per kind of cell and keeps it, so later calls only multiply it by the coordinates of the nodes. Each function either writes into storage given by the caller, or returns its result.

```cpp
fe::PointMatrix<double, 2> xi(2, 2);
xi << 0.5, 0.25,
    0.5, 0.25;
mesh.map(1, xi);  // the points F(xi) of the triangle, 2 x 2: (1.5, 0.75) and (1.25, 0.375)
const std::vector<fe::Jacobian<double, 2, 2>> J = mesh.jacobians(1, xi);  // J[0] = [1 0; 0.5 1]
fe::determinants(J);       // det J at each point: 1 1
fe::inverse_transposes(J); // J^-T at each point, which maps the reference gradients: [1 -0.5; 0 1]

// At the points of a rule, into storage allocated once
const fe::QuadratureRule<double, 2>& rule = fe::quadrature<double, 2>(fe::Shape::quadrangle, 2);
fe::Matrix<double> x(2, rule.size());
std::vector<fe::Jacobian<double, 2, 2>> jacobians;
fe::Vector<double> det;
mesh.map(0, rule, x);
mesh.jacobians(0, rule, jacobians);   // resized to the number of points; no allocation once large enough
fe::determinants(jacobians, det);
rule.weights().dot(det);              // 1: the area of the square
```

`fe::Jacobian<T, SpaceDim, Dim>` is the `SpaceDim x Dim` matrix whose column a is the derivative dF/dxi_a. On a surface or a line, `determinants` gives the area or length element sqrt(det(J^T J)), and `inverse_transposes` gives J (J^T J)^-1, which maps the reference gradients to the tangential gradients.

`normals(cell, xi)` exists for lines in the plane and for surfaces in space, and returns the points and the unit normals. On a surface, the normal is (J_0 x J_1) / |J_0 x J_1|, where J_0 and J_1 are the columns of J; on a line, it is the normal to the right of the line. The boundary of section 22 is oriented outwards:

```cpp
const fe::DerivedMesh<double, 1, 2> skin = fe::boundary(mesh);
const auto [points, normals] = skin.mesh.normals(0, fe::PointMatrix<double, 1>::Constant(1, 1, 0.5));
// points (0.5, 0), normals (0, -1): the bottom of the square
```

`measure(cell)` integrates |det J|. The result is exact when `Dim = SpaceDim`, because det J is then a polynomial; here it gives 1 and 0.5. The functions `size(cell, kind)` and `quality(indicator)` describe the cells. The sizes (`fe::CellSize`) are the following:

- `diameter`, the default, is the largest distance between two nodes. It is 1.11803 for the triangle.
- `min_edge` is the length of the shortest edge between vertices. It is 1 for the triangle.
- `equivalent` is measure^(1/Dim).

The qualities (`fe::Quality`) are 1 for the ideal cell:

- `scaled_jacobian` is min det J / max |det J| over the nodes. It is negative or zero for an inverted cell.
- `mean_ratio` is the Liu-Joe mean ratio of the vertices. It is 1 and 0.989743 here. On quadrangles, hexahedra and prisms, it is the mean over the corner simplices, and the ideal prism is the right prism on an equilateral triangle, as high as its edges. It throws for pyramids.
- `edge_ratio` is the length of the shortest edge divided by the length of the longest edge. It is 1 and 0.894427 here.
- `radius_ratio` is Dim times the inradius divided by the circumradius. It exists for simplices only.

## 19. Projection onto a cell

`project(cell, x)` finds, for each point x_j, the reference point xi* that minimises |x_j - F(xi)|, and its image F(xi*). For a point of a cell with `Dim = SpaceDim`, this is the inverse map; on a surface, it is the closest point of the cell. The search starts from the closest node or from the centroid. It uses Newton steps near the solution, damped Gauss-Newton steps elsewhere, and a line search.

```cpp
fe::PointMatrix<double, 2> x(2, 2);
x << 1.2, 3.0,
    0.3, 0.5;
const fe::Projection<double> inside = mesh.project(1, x);
// inside.xi:     (0.2, 0.2) and (1, 0): the second point is outside, its closest point is vertex 1
// inside.points: (1.2, 0.3) and (2, 0.5); inside.failures: 0
fe::ProjectionOptions<double> anywhere;
anywhere.inside = false;          // the map of the cell extended beyond it
mesh.project(1, x, anywhere).xi;  // (0.2, 0.2) and (2, -0.5)
```

`ProjectionOptions` also sets the tolerance on the steps (100 machine epsilons by default) and the maximum number of iterations (50). The writing version, `project(cell, x, xi, points, options)`, returns the number of points that did not converge.

## 20. Orientation and transformations

```cpp
mesh.reverse_orientation(1);  // nodes {1, 2, 4}: vertices 1 and 2 swapped, the geometry unchanged
mesh.orient();                // 1: the triangle is turned back, nodes {1, 4, 2}
mesh.translate(Eigen::Vector2d(-1, 0));
mesh.scale(2.0);              // about the origin (or about a given centre)
mesh.transform(Eigen::Rotation2D<double>(EIGEN_PI / 2).toRotationMatrix());  // x <- A x + b
// node 4 is now at (-1, 2)
```

`reverse_orientation(cell)`, or `reverse_orientation()` for every cell, permutes the nodes, high-order nodes included, by a reflection of the reference element. On simplices, vertices 1 and 2 are swapped; on lines, quadrangles and hexahedra, x becomes 1 - x. On prisms, vertices 1 and 2 are swapped, and so are vertices 4 and 5. On pyramids, vertices 1 and 3 are swapped.

`orient()` returns the number of cells that it reverses. With `Dim = SpaceDim`, every cell gets a positive det J. On surfaces and lines, each connected part takes the orientation of its lowest-numbered cell, and a closed surface (or a closed line in the plane) is turned outwards. Open, non-orientable or non-manifold parts only give a warning (section 13).

A reflection, which is a `transform` with det A < 0, reverses the orientation of the cells.

## 21. Files

`read_mesh` and `write_mesh` (`fe/mesh/io.hpp`) choose the format from the extension of the file:

- Gmsh files (`.msh`) are read in the versions 2.2 and 4.1, in text and in binary, and they are written in the version 4.1. The colours are the physical tags, or the elementary tags if you ask for them.
- Medit files (`.mesh`) are read and written for the orders 1 to 4, with the `*Ordering` keywords. The colours are the references.
- Legacy VTK files (`.vtk`) are read in text and in binary, and they are written with the layout of the version 4.2. The colours are stored in an array, which is called `color` by default.
- VTU files (`.vtu`) are read in the text, base64 and appended forms, and they are written in text or in base64. The colours are stored in an array, as for VTK.

Every format stores prisms and pyramids. Gmsh stores them up to the order 9, Medit up to the order 4 (with the keywords `Prisms`, `Pyramids` and their high-order versions), and VTK and VTU store prisms of any order as Lagrange wedges. VTK 9.3 has no Lagrange pyramid, so VTK and VTU store the pyramids of order 1 only, and writing a pyramid of a higher order there throws. The incomplete cells of Gmsh and VTK (the prism of 15 nodes, the pyramid of 13 nodes and the quadratic wedge) throw when they are read, as the incomplete hexahedra do.

```cpp
mesh.colors(0)[4] = 3;
fe::write_mesh(mesh, "guide_mesh.msh");  // the colours become physical groups
const fe::Mesh<double, 2> back = fe::read_mesh<double, 2>("guide_mesh.msh");
// 2 cells, 5 nodes, colours {1, 2}, node 4 of colour 3
const fe::Mesh<double, 2, 3> flat = fe::read_mesh<double, 2, 3>("guide_mesh.msh");  // the same cells in space

// Data arrays, referenced without copy: one value per cell, or a column per node
const fe::Vector<double> quality = mesh.quality(fe::Quality::scaled_jacobian);
fe::Matrix<double> velocity = fe::Matrix<double>::Zero(2, mesh.num_nodes());
fe::write_mesh(mesh, "guide_mesh.vtu", {{"quality", quality, true}, {"velocity", velocity}});
fe::WriteOptions binary;
binary.binary = true;
fe::write_mesh(mesh, "guide_mesh.vtk", {}, binary);
```

**Reading.** The elements of dimension `Dim` become the cells. Those of lower dimension colour the faces, edges and nodes of the cells, and an element that is not an entity of the cells is ignored, with a warning. Only the nodes that the cells use are kept, in the order of the file. `ReadOptions` gives the name of the VTK and VTU array of colours, and lets the Gmsh elementary tags replace the physical tags.

**Writing.** Coloured faces and edges are written as elements of lower dimension, and coloured nodes as Gmsh points, Medit references or a point array. Data arrays go to the VTK, VTU and Gmsh files; Medit ignores them, with a warning. A cell that a format cannot store is written as the equispaced Lagrange element of its largest order, with a warning.

**What is not stored.** The hanging facets (section 23) and the marks of the tetrahedra are not written. A mesh read back is therefore conforming, and its tetrahedra are marked anew when they are refined.

**Node orders.** `fe::node_permutation(key, format)` gives the node order of a format, for your own readers, as `ours[i] = theirs[permutation[i]]`. For example, it is `{0, 1, 2, 3, 4, 6, 7, 5, 8}` for the Q2 quadrangle in Gmsh.

## 22. Meshes from meshes

The functions of `fe/mesh/operations.hpp` build a new mesh and, except `extrude`, a link to the source (`fe::DerivedMesh`). Its nodes are the source nodes its cells use, in increasing order (`link.node`). Every entity takes the colour of the source entity that it is, or that it is extruded from, and the names are kept.

```cpp
const fe::DerivedMesh<double, 1, 2> skin = fe::boundary(mesh);  // 5 lines, oriented outwards
skin.link.cell[0]; skin.link.entity[0];   // line 0 is facet 0 of cell 0
skin.link.node;                           // {0, 1, 2, 3, 4}: the source node of each node
fe::entities<1>(mesh);                    // the 6 edges as lines, in their reference orientation
fe::entities<0>(mesh);                    // the 5 vertices as points (all_nodes = true: every node)

const fe::DerivedMesh<double, 2, 2> square = fe::submesh_of_colors(mesh, {1});
const fe::DerivedMesh<double, 2, 2> triangle = fe::submesh(mesh, {1});  // nodes from {1, 2, 4}, cell from {1}

fe::Mesh<double, 2> above = square.mesh.clone();
above.translate(Eigen::Vector2d(0, 1));
const fe::DerivedMesh<double, 2, 2> both = fe::concatenate({&square.mesh, &above});
// 2 cells and 6 nodes: the 2 nodes the squares share are merged; both.link.mesh = {0, 1}

const fe::MeshIntersection<double, 1, 2> interface =
    fe::intersect(fe::boundary(square.mesh).mesh, fe::boundary(triangle.mesh).mesh);
// 1 line: the edge between the cells; interface.a and interface.b link it to each boundary

const fe::Mesh<double, 3> slab = fe::extrude<3>(square.mesh, Eigen::Vector3d(0, 0, 1), 2);
// 2 hexahedra in 2 layers, 12 nodes, volume 1
```

`boundary` (for `Dim >= 1`) gives the facets that have no neighbour, with the geometry of the trace of their cell, oriented outwards. Hanging facets are not boundary facets. In 3D, where a hanging face meets the boundary, the fine edges that lie on a coarse edge become hanging edges of the result, so the boundary of a non-conforming volume mesh is a closed non-conforming surface mesh.

`concatenate({&a, &b}, tolerance)` merges the nodes that are closer than `tolerance` times the diagonal of the bounding box. The tolerance is 1e-10 by default, and a negative value means that no node is merged. In this way, subdomains that touch become one conforming mesh. A merged node keeps the place and the colour of the first one, and different colours give a warning.

`intersect(a, b, tolerance)` keeps the cells of `a` whose vertices are those of a cell of `b`, whatever their orientation. The nodes, orders and colours come from `a`.

`extrude<NewSpaceDim>(mesh, direction, layers, order)` sweeps points into lines, lines into quadrangles, triangles into prisms, and quadrangles into hexahedra. A prism has a single order, so the triangles must have the order `order`. The new cell made from source cell c in layer l has the number `l * mesh.num_cells() + c`.

`submesh`, `intersect` and `concatenate` keep the hanging facets and the marks of the tetrahedra (section 23) where they still apply.

**Points in the source cell.** A cell made by `boundary` or `entities` lies on a cell of the source, with the same nodes there. `fe::source_points(source, derived, cell, eta, source_cell)` gives its reference points `eta` (an `EDim x n` matrix) in the reference coordinates of that cell (a `Dim x n` matrix), and `fe::source_map` gives the affine map itself (xi = origin + jacobian * eta). Both cells map these points to the same place, also for curved cells. The functions of the new cell and of the source cell can therefore be evaluated at the points of one rule: for example, surface functions and volume functions on a boundary face, or the functions of the two cells of an interior face. The source cell is `link.cell` by default, but any cell that contains the new cell can be given instead, such as the other side of an interior face, or the coarse cell across a hanging facet. Both functions read the current nodes of the two cells, so they still follow a new mesh that was reversed afterwards. For a part of the boundary made by `submesh`, go through its link first (`skin` and `part.link.cell[j]`).

```cpp
const fe::PointMatrix<double, 1> middle = fe::PointMatrix<double, 1>::Constant(1, 1, 0.5);
fe::source_points(mesh, skin, 0, middle);     // (0.5, 0): the middle of boundary line 0, in the square
fe::source_map(mesh, skin, 0);                // origin (0, 0), jacobian (1, 0)
const fe::DerivedMesh<double, 1, 2> edges = fe::entities<1>(mesh);
const fe::PointMatrix<double, 1> quarter = fe::PointMatrix<double, 1>::Constant(1, 1, 0.25);
for (const fe::CellEntity& side : mesh.entity_cells(1, 3))  // edge 3, between the cells, from both sides
  fe::source_points(mesh, edges, 3, quarter, side.cell);    // (1, 0.25) in the square, (0, 0.25) in the triangle
```

## 23. Refinement

`fe/mesh/refinement.hpp` refines meshes and returns a `fe::Refinement`. This structure holds the new `mesh` and, for each new cell, its `parent`, which is a cell of the source, and its `child`, which is the affine map of its reference element into that of its parent (xi_parent = origin + jacobian * xi_child). The nodes of the source keep their numbers and colours, and the new nodes follow them, placed by the map of their parent. The geometry of curved cells is therefore kept exactly. A hierarchy of several levels is the list of these objects.

```cpp
const fe::Refinement<double, 2, 2> fine = fe::refine(mesh);  // every cell
// 8 cells and 12 nodes; parents {0, 0, 0, 0, 1, 1, 1, 1}
fine.child[7];  // origin (0.5, 0.5), jacobian [-0.5 0; 0 -0.5]: the middle triangle of cell 1, turned
```

`refine(mesh)` splits every cell into 2^Dim children, which are the cells 2^Dim c to 2^Dim (c + 1) - 1 when the mesh has no pyramid. Lines, quadrangles and hexahedra are halved in each direction, and their children come in lexicographic order. Triangles give their 3 corners and their middle triangle. Tetrahedra give their 4 corners and the 4 tetrahedra of their inner octahedron, cut along its shortest diagonal. Prisms give the 4 children of their bottom triangle in their lower half, then the same 4 in their upper half. Pyramids give 10 children: the 4 pyramids at the corners of the base, the pyramid at the apex, the upside-down pyramid between them, and 4 tetrahedra, one under each triangular face. In every case, the children of a cell follow those of the cell before it.

`refine(mesh, cells, conformity, max_level_difference = 1)` refines the listed cells. Each source cell is replaced by its children, in order, and a cell that is not refined is kept; its parent is then itself, and its map is the identity.

With `fe::Conformity::non_conforming`, the listed cells get the 2^Dim children of `refine(mesh)`. The facets of their neighbours that the children cover in part become hanging facets, which the mesh records. Then `neighbours`, `conforming()` and `boundary` take them into account, the functions of section 22 keep them, and a later refinement of a coarse cell reuses the nodes that hang on its facets.

```cpp
const fe::Refinement<double, 2, 2> local = fe::refine(mesh, {0}, fe::Conformity::non_conforming);
local.mesh.conforming();               // false: 5 cells, the triangle is now cell 4
local.mesh.neighbours(4, 1).size();    // 2: two children of the square along its left side
fe::boundary(local.mesh).mesh.num_cells();  // 8 lines
```

The argument `max_level_difference` limits the number of levels between a hanging facet and the facets that cover it, and in 3D between an edge and the edges that lie on it; the other cells are refined as needed. The value 1 is the 2:1 rule of deal.II, which allows at most one hanging node per coarse edge. The value 0 refines every cell connected to a listed one, and a negative value sets no limit.

With `fe::Conformity::conforming`, the refinement keeps the mesh conforming. Each shape is treated as follows:

- Triangles use newest-vertex bisection. The edge opposite vertex 0 is split first, and each piece gets the new node as its vertex 0, so that a later call goes on correctly. A listed triangle is bisected twice, and then every triangle with a split edge is bisected too.
- A listed quadrangle gives its 4 children, and so does a quadrangle whose 4 edges are split. A quadrangle with 1 to 3 split edges is cut into triangles around a new node at its middle. These triangles interpolate the map of the quadrangle, exactly for parallelograms.
- Tetrahedra use the bisection of Arnold, Mukherjee and Pouly. Their marks (a refinement edge, an edge on each face, and a flag) are kept in the mesh between calls, and a mesh without marks is marked by its longest edges. A listed tetrahedron is bisected 3 times, which gives 8 tetrahedra, and then every tetrahedron with a split edge is bisected.
- Hexahedra cannot be refined in this mode, and they throw.

Local refinement, in both modes, throws for a mesh that has prisms or pyramids, even when only other cells are listed. Use `refine(mesh)` for these meshes.

```cpp
fe::refine(mesh, {1}, fe::Conformity::conforming);  // 9 triangles: 4 in the triangle, 5 that close the square
fe::refine(cube, {0}, fe::Conformity::conforming);  // cube: the unit cube as 6 tetrahedra around its diagonal
// 26 tetrahedra: the 6 share the diagonal, which the first bisection splits
```

`fe::label_longest_edges(mesh)` rotates the nodes of each triangle so that vertex 0 faces its longest edge; in case of a tie, it chooses the edge with the smaller node numbers. Call it once on the first mesh, and conforming refinement then spreads much less. Below, the triangle turns to start at node 2:

```cpp
fe::label_longest_edges(labelled);  // 1 triangle turned: nodes {2, 1, 4}
```

## 24. Using the pieces together

Module 3 (sections 25 to 33) does steps 3 to 9 below for you: function spaces number the DOFs, apply the orientations, and evaluate the mapped bases. This section shows what happens underneath, with modules 0 to 2 only. A finite element code uses these functions in this order:

1. Build or read the mesh (sections 15 and 21), and orient it (section 20). Refine it as needed (section 23).
2. Choose the elements, once per family, shape and order (section 8). Hold them, or create them when they are needed, since they share their tables.
3. Number the DOFs on the entities of the mesh. Each entity (`cell_entities`, section 16) gets `entity_dofs(d, i).size()` numbers from the element (section 9.2).
4. Get the orientation of each edge and face in each cell with `cell_entity_orientations` (section 16), which gives the index of section 5.
5. Evaluate the bases at quadrature points (sections 6, 10 and 11), and map them with the Jacobians of the cell (section 18, with the formulas of section 11.4).
6. Integrate on faces with a rule on the cells of `boundary` or `entities<Dim - 1>`, and evaluate the functions of the cells on either side at the points that `source_points` gives (section 22).
7. Recombine the functions of the edges and faces with `dof_transformation` (section 9.5) before assembling.
8. Interpolate the data with `interpolation_points` and `interpolation_matrix` (section 9.3), at points mapped by the cell.
9. Build the discrete derivative operators with `derivative_matrix` (section 12).

For example, the code below builds the mass matrix of the P1 functions of the mesh, with one DOF per vertex. P1 needs no orientation, and its basis is that of the geometry:

```cpp
fe::Matrix<double> M = fe::Matrix<double>::Zero(mesh.num_vertices(), mesh.num_vertices());
std::vector<fe::Jacobian<double, 2, 2>> J;
fe::Vector<double> det;
for (fe::Index c = 0; c < mesh.num_cells(); ++c) {
  const fe::ScalarElement<double, 2>& element = mesh.cell_element(c);
  const fe::QuadratureRule<double, 2>& rule = fe::quadrature<double, 2>(mesh.cell_shape(c), 2);
  const fe::Matrix<double> phi = element.bf(rule.points());  // basis functions x points
  mesh.jacobians(c, rule, J);
  fe::determinants(J, det);
  const fe::Matrix<double> local = phi * rule.weights().cwiseProduct(det).asDiagonal() * phi.transpose();
  const fe::Span<fe::Index> dofs = mesh.cell_entities(c, 0);  // its vertices, in the order of its DOFs
  for (fe::Index i = 0; i < dofs.size(); ++i)
    for (fe::Index j = 0; j < dofs.size(); ++j) M(dofs[i], dofs[j]) += local(i, j);
}
M.sum();  // 1.5: the area of the mesh, since the functions sum to 1
```

## 25. Function spaces

Module 3 (namespace `fe`, headers `fe/space/*.hpp`, CMake target `fe::space`, option `FE_ENABLE_SPACE`) puts the finite elements of module 1 on the meshes of module 2. It has three parts.

The first part is the class `fe::FunctionSpace<T, Dim, SpaceDim>`, declared in `fe/space/function_space.hpp`. A function space is one family of elements on a mesh, together with the global numbering of its degrees of freedom (DOFs). It finds the DOFs that the cells share, and it applies the orientations of the shared edges and faces. As a result, the global basis functions are continuous where the family requires it: their values are continuous for H1 families, their normal components for H(div) families, and their tangential components for H(curl) families.

The second part is the class `fe::CellValues<T, Dim, SpaceDim>`, declared in `fe/space/cell_values.hpp`. It gives the global basis functions on one cell, in physical coordinates. They can be read at the points of a quadrature rule, or at any points of the cell or of one of its facets. It gives their values, gradients, Hessians, Laplacians, divergences, curls and surface curls, together with the points, the integration weights, the Jacobians and the normals.

The third part is a set of free functions, declared in `fe/space/operations.hpp`. They interpolate a function into a space, and they give the values of a discrete function at the nodes of the mesh for visualisation. They also build the exact matrices of the derivatives and of the traces between two spaces.

The module does not assemble global matrices: that is left to you, and later to project 5. Module 4 (section 35) applies constraints, such as Dirichlet conditions, to the matrices you have assembled. A global matrix is a sum of local matrices, and the local matrix of a cell goes to the rows and columns `values.dofs()` of that cell. The examples below use the sparse matrices of Eigen.

A finite element program goes through the following steps:

1. The program reads or builds a mesh (sections 15 and 21), and refines it if needed (section 23).
2. It builds a space on that mesh, by choosing a family, an order and options (section 27).
3. It creates one `CellValues` per thread.
4. It loops over the cells. For each cell, it takes a quadrature rule for the shape of the cell, calls `reinit`, reads the values of the basis functions, builds the local matrix, and adds it to the global matrix at the rows `dofs()`.
5. It loops over the facets of the cells, for the boundary conditions and for the terms on facets (section 30).
6. It interpolates the data, solves the linear system, and looks at the solution (section 31).

**Lifetimes and copies.** A space keeps the address of its mesh. The mesh must therefore outlive the space, and its cells must not change while the space exists, although its nodes may move. A space built from a temporary mesh does not compile. In the same way, a `CellValues` keeps the address of its space, so the space must outlive it. Spaces and `CellValues` objects can be moved but not copied, and nothing in the module copies a mesh.

The views that a `CellValues` returns (the points, the weights, the values of the basis functions, and so on) point into its own buffers. They remain valid until its next `reinit`, so copy a view into a `fe::Matrix` if you need to keep it longer. Quadrature rules come from `fe::quadrature` (section 6) and live until the end of the program. A `CellValues` keeps their address, and the space keeps the values of the basis at their points, so the basis of an element is evaluated only once per rule.

**Types.** Every class and function exists for `float` and `double`, and for the pairs (Dim, SpaceDim) (1, 1), (1, 2), (2, 2), (1, 3), (2, 3) and (3, 3). These pairs cover lines, plane cells, surface cells and volumes.

**Threads.** The const functions of a space can be called from several threads at once. A `CellValues` is a work object, so use one per thread (section 33).

**Errors.** Invalid arguments throw `std::invalid_argument` with a message that starts with `fe:` and names the function, as in the other modules. Section 27 shows one.

The examples of sections 26 to 33 all use the same mesh. It is the unit square, read from a file, and it is made of three quadrangles of colour 10 ("steel") and two triangles of colour 11 ("copper"):

```
  (0,1) 7 ---------- 8 ---------- 9 (1,1)
        |            |          / |
        |            |         /  |
        |            | cell 4 /   |
        |   cell 2   | copper/    |
        |   steel    |      /     |
        |            |     /      |
        |            |    / cell 3|
        |            |   / copper |
        |            |  /         |
        |            | /          |
        4 ---------- 5 ---------- 6
        |            |            |
        |   cell 0   |   cell 1   |
        |   steel    |   steel    |
        |            |            |
  (0,0) 1 ---------- 2 ---------- 3 (1,0)
```

The node numbers in the drawing are those of the file, which start from 1; the mesh numbers its nodes from 0, in the same order. The sides of the square are coloured 1 (bottom), 2 (right), 3 (top) and 4 (left). Some sections also use a volume, made of the three steel quadrangles extruded along z (section 30).

## 26. A first program

This section solves the Poisson problem

```
  -laplacian(u) = f       in the unit square
  u = g                    on the bottom, top and left sides (colours 1, 3, 4)
  du/dn = h                on the right side (colour 2)
```

with continuous Lagrange functions. The exact solution is u(x, y) = sin(2x) cos(y), so f = 5 u, g = u, and h is the normal derivative of u. The program reads the mesh, builds a space, loops over the cells with a quadrature rule, adds the Neumann term on the right side with a loop over the edges of the cells, sets the Dirichlet values with `interpolate_boundary`, solves, and measures the error.

### 26.1 Reading the mesh

The file is in the text format 2.2 of Gmsh (section 21 lists the formats). Each line of `$Elements` gives a number, a type (1 = line, 2 = triangle, 3 = quadrangle), the number of tags, the physical tag (the colour), the elementary tag, and the nodes. The elements of dimension 2 become the cells. The lines colour the edges of the cells that they cover. The names of `$PhysicalNames` become the names of the colours.

```
$MeshFormat
2.2 0 8
$EndMeshFormat
$PhysicalNames
6
1 1 "bottom"
1 2 "right"
1 3 "top"
1 4 "left"
2 10 "steel"
2 11 "copper"
$EndPhysicalNames
$Nodes
9
1 0 0 0
2 0.5 0 0
3 1 0 0
4 0 0.5 0
5 0.5 0.5 0
6 1 0.5 0
7 0 1 0
8 0.5 1 0
9 1 1 0
$EndNodes
$Elements
13
1 1 2 1 1 1 2
2 1 2 1 1 2 3
3 1 2 2 2 3 6
4 1 2 2 2 6 9
5 1 2 3 3 9 8
6 1 2 3 3 8 7
7 1 2 4 4 7 4
8 1 2 4 4 4 1
9 3 2 10 5 1 2 5 4
10 3 2 10 5 2 3 6 5
11 3 2 10 5 4 5 8 7
12 2 2 11 6 5 6 9
13 2 2 11 6 5 9 8
$EndElements
```

```cpp
const fe::Mesh<double, 2> mesh = fe::read_mesh<double, 2>("guide_square.msh");
// 5 cells: the quadrangles 0, 1, 2 and the triangles 3, 4, in the order of the file; 9 nodes (numbered from 0)
mesh.colors();         // the colour of each cell: 10 10 10 11 11
mesh.color_names(1);   // the names of the edge colours: 1 = bottom, 2 = right, 3 = top, 4 = left
mesh.color_names(2);   // the names of the cell colours: 10 = steel, 11 = copper
mesh.colors(1);        // the colour of each edge, numbered as mesh.cell_entities(c, 1); -1 inside the square
```

The z coordinate of the file is dropped, because the mesh is a `Mesh<double, 2>`. Reading the same file as a `Mesh<double, 2, 3>` gives the same cells in space.

### 26.2 Solving

The function below is the whole solver. It accepts any mesh of the square, whether it is made of triangles, of quadrangles or of both, and whether its cells are curved or not. It also accepts meshes with hanging facets (section 32).

```cpp
#include <fe/fe.hpp>
#include <Eigen/SparseCholesky>

double exact(double x, double y) { return std::sin(2 * x) * std::cos(y); }
Eigen::Vector2d grad_exact(double x, double y) {
  return Eigen::Vector2d(2 * std::cos(2 * x) * std::cos(y), -std::sin(2 * x) * std::sin(y));
}
double source(double x, double y) { return 5 * exact(x, y); }  // -laplacian(exact)

struct PoissonResult {
  fe::Index dofs;  // number of unknowns
  double error;    // L2 norm of u_h - exact
};

PoissonResult solve_poisson(const fe::Mesh<double, 2>& mesh, int order) {
  // The space: Q_order on the quadrangles, P_order on the triangles, continuous across the edges. It numbers the DOFs
  // once, here; the mesh must outlive it.
  const fe::FunctionSpace<double, 2> space(mesh, fe::Family::Lagrange, order);
  const fe::Index n = space.num_dofs();

  // One work object for every cell: reinit moves it from cell to cell, and its buffers stop growing after a few cells.
  fe::CellValues<double, 2> values(space);
  std::vector<Eigen::Triplet<double>> entries;  // (row, column, value) of the global matrix, summed at the end
  fe::Vector<double> b = fe::Vector<double>::Zero(n);
  fe::Matrix<double> K;  // local stiffness matrix
  fe::Vector<double> F;  // local load vector

  // 1. Volume terms: the integrals of grad(u) . grad(v) and of f v, cell after cell
  for (fe::Index c = 0; c < mesh.num_cells(); ++c) {
    // A rule on the shape of the cell (triangle or quadrangle), exact for the polynomials of degree 2 * order. Rules
    // live as long as the program: the space keeps the basis at their points, so the next cell of the same shape
    // reuses it.
    const fe::QuadratureRule<double, 2>& rule = fe::quadrature<double, 2>(mesh.cell_shape(c), 2 * order);
    values.reinit(c, rule);
    const auto phi = values.bf();        // phi[q]: the values of the basis functions at point q, size() x 1
    const auto grad = values.grad_bf();  // grad[q]: their gradients in physical coordinates, size() x 2
    const auto x = values.points();      // the physical points, 2 x num_points()
    const auto w = values.weights();     // rule weight times |det J| at each point
    const int m = values.size();         // number of basis functions that are not zero on the cell
    K.setZero(m, m);
    F.setZero(m);
    for (int q = 0; q < values.num_points(); ++q) {
      K.noalias() += w(q) * grad[q] * grad[q].transpose();  // w grad(phi_i) . grad(phi_j)
      F.noalias() += w(q) * source(x(0, q), x(1, q)) * phi[q].col(0);
    }
    // Row i of the cell is the global basis function values.dofs()[i]. Eigen's sparse matrices have int indices.
    const fe::Span<fe::Index> dofs = values.dofs();
    for (int i = 0; i < m; ++i) {
      b(dofs[i]) += F(i);
      for (int j = 0; j < m; ++j) entries.emplace_back(static_cast<int>(dofs[i]), static_cast<int>(dofs[j]), K(i, j));
    }
  }

  // 2. Neumann condition on the side of colour 2: the integral of h v on the boundary edges of that colour
  const std::vector<int>& edge_colors = mesh.colors(1);  // one colour per edge, numbered as in cell_entities(c, 1)
  const fe::QuadratureRule<double, 1>& line = fe::quadrature<double, 1>(fe::Shape::line, 2 * order);
  for (fe::Index c = 0; c < mesh.num_cells(); ++c) {
    const fe::Span<fe::Index> edges = mesh.cell_entities(c, 1);  // the edges of the cell, in its local order
    for (int f = 0; f < static_cast<int>(edges.size()); ++f) {
      if (mesh.neighbours(c, f).size() != 0) continue;                     // a cell across: not on the boundary
      if (edge_colors[static_cast<std::size_t>(edges[f])] != 2) continue;  // another side
      values.reinit(c, f, line);  // the points of the rule on edge f of the cell
      const auto phi = values.bf();
      const auto x = values.points();
      const auto normal = values.normals();  // unit normals, out of the cell
      const auto w = values.weights();       // rule weight times the length element of the edge
      const fe::Span<fe::Index> dofs = values.dofs();
      for (int q = 0; q < values.num_points(); ++q) {
        const double h = grad_exact(x(0, q), x(1, q)).dot(normal.col(q));  // du/dn
        for (int i = 0; i < values.size(); ++i) b(dofs[i]) += w(q) * h * phi[q](i, 0);
      }
    }
  }

  // 3. Dirichlet condition on the sides of colours 1, 3 and 4: the DOFs of these sides take the values of the
  //    interpolant of the exact solution; interpolate_boundary writes them and leaves the other entries of u alone.
  const std::vector<int> dirichlet = {1, 3, 4};
  fe::Vector<double> u = fe::Vector<double>::Zero(n);
  fe::interpolate_boundary(
      space,
      [](fe::PointsIn<double, 2> p, fe::MatrixOut<double> g) {  // p: 2 x m physical points, g: 1 x m values
        for (Eigen::Index k = 0; k < p.cols(); ++k) g(0, k) = exact(p(0, k), p(1, k));
      },
      u, dirichlet);
  const std::vector<fe::Index> fixed = space.boundary_dofs(dirichlet);

  // 4. The linear system: move the known values to the right-hand side, keep the equations of the free DOFs, and put
  //    the identity on the fixed ones.
  Eigen::SparseMatrix<double> A(n, n);
  A.setFromTriplets(entries.begin(), entries.end());  // the entries of the same (row, column) are summed
  b -= A * u;
  std::vector<char> is_fixed(static_cast<std::size_t>(n), 0);
  for (const fe::Index j : fixed) is_fixed[static_cast<std::size_t>(j)] = 1;
  A.prune([&is_fixed](Eigen::Index i, Eigen::Index j, double) {
    return !is_fixed[static_cast<std::size_t>(i)] && !is_fixed[static_cast<std::size_t>(j)];
  });
  for (const fe::Index j : fixed) {
    A.coeffRef(j, j) = 1;
    b(j) = 0;
  }
  const Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver(A);
  u += solver.solve(b);  // zero on the fixed DOFs, which keep their values

  // 5. The L2 error, with a rule of higher degree
  double error2 = 0;
  fe::Vector<double> local;
  for (fe::Index c = 0; c < mesh.num_cells(); ++c) {
    values.reinit(c, fe::quadrature<double, 2>(mesh.cell_shape(c), 2 * order + 2));
    const fe::Span<fe::Index> dofs = values.dofs();
    local.resize(values.size());
    for (int i = 0; i < values.size(); ++i) local(i) = u(dofs[i]);  // the coefficients of u_h on the cell
    // u_h at every point at once: bf().matrix() is size() x num_points() for a scalar space
    const fe::Vector<double> uh = values.bf().matrix().transpose() * local;
    const auto x = values.points();
    const auto w = values.weights();
    for (int q = 0; q < values.num_points(); ++q) {
      const double e = uh(q) - exact(x(0, q), x(1, q));
      error2 += w(q) * e * e;
    }
  }
  return {n, std::sqrt(error2)};
}
```

Uniform refinement (section 23) gives each child the colour of its parent cell or edge, so the colours of the sides still hold on the finer meshes. The error of P2 falls by 8 (2 to the power 3) each time the cells are halved:

```cpp
fe::Mesh<double, 2> fine = fe::refine(mesh).mesh;
for (int level = 1; level <= 3; ++level) {
  fine = fe::refine(fine).mesh;
  const PoissonResult result = solve_poisson(fine, 2);
}
// level 1:   80 cells,  289 unknowns, L2 error 5.48346e-05
// level 2:  320 cells, 1089 unknowns, L2 error 6.86389e-06 (ratio 7.99)
// level 3: 1280 cells, 4225 unknowns, L2 error 8.58735e-07 (ratio 7.99)
```

A few remarks on the solver follow. The vector `values.dofs()` has `values.size()` entries, one per row of every quantity of the cell. Always use `size()` and `dofs()` to build the local matrices, and not the number of functions of the element, because the two can differ along a hanging facet (section 32).

The loop over the edges in step 2 is the general way to reach the boundary. The list `neighbours(c, f)` is empty when facet f of cell c is on the boundary, and `colors(Dim - 1)` gives the colour of the facet. Section 30 explains this loop in detail, in 2D and in 3D.

The function `boundary_dofs(colors)` lists every DOF whose basis function is not zero on the sides of the given colours. Here, these are the DOFs of the vertices and of the edges of the sides of colours 1, 3 and 4, including the corners that these sides share with the right side.

Finally, eliminating the fixed DOFs keeps the matrix symmetric, so a Cholesky factorization (`SimplicialLDLT`) can solve the system.

## 27. Creating a space

```cpp
FunctionSpace(const Mesh<T, Dim, SpaceDim>& mesh, Family family, Orders orders, const SpaceOptions& options = {});
```

The constructor builds one element of module 1 per shape of the mesh and numbers the DOFs. After that, the space does not change: every function is const.

**Families.** The family (`fe::Family`, section 8) chooses the kind of functions. The following families exist:

- `Lagrange` gives continuous functions (H1) defined by their values at points, for an order p >= 1 and on every shape. They are Q_p on quadrangles and hexahedra, and P_p on triangles and tetrahedra.
- `Serendipity` gives the serendipity elements (H1, order p >= 1) on quadrangles and hexahedra; for example, the quadrangle of order 2 has 8 functions. On the other shapes, it is the same as Lagrange.
- `DG` gives discontinuous functions (L2, order p >= 0) with an orthonormal basis. Its DOFs are therefore moments, and not values.
- `DG_points` gives the same discontinuous functions (L2, order p >= 0), but its DOFs are values at points.
- `RT` (from order k = 0) and `BDM` (from order k = 1) are H(div) families, whose normal components are continuous across the facets. Their DOFs are moments of the normal component on the facets, and moments inside the cells.
- `N1` (from order k = 0) and `N2` (from order k = 1) are H(curl) families, whose tangential components are continuous. Their DOFs are moments of the tangential components.
- `RT_points`, `BDM_points`, `N1_points` and `N2_points` are the same spaces as `RT`, `BDM`, `N1` and `N2`, but their DOFs are values at points: values of the normal or tangential components, or of the vector inside the cells.

**Orders.** The order (`fe::Orders`) is either an `int`, which gives the same order in every direction, or one order per direction, written `{p0, p1}` or `{p0, p1, p2}`, on quadrangles and hexahedra. With orders per direction, the cells that share an edge or a face must give it the same orders, which in practice means that their axes must be aligned.

```cpp
const fe::FunctionSpace<double, 2> p2(mesh, fe::Family::Lagrange, 2);      // H1: Q2 and P2
const fe::FunctionSpace<double, 2> s2(mesh, fe::Family::Serendipity, 2);   // H1: 8 nodes on the quadrangles
const fe::FunctionSpace<double, 2> dg1(mesh, fe::Family::DG, 1);           // L2: discontinuous Q1 and P1
const fe::FunctionSpace<double, 2> rt0(mesh, fe::Family::RT, 0);           // H(div): one flux per edge
const fe::FunctionSpace<double, 2> n1(mesh, fe::Family::N1, 0);            // H(curl): one circulation per edge
const fe::FunctionSpace<double, 2> bdm1(mesh, fe::Family::BDM, 1);         // H(div): two fluxes per edge
const fe::FunctionSpace p3(mesh, fe::Family::Lagrange, 3);                 // the types deduced from the mesh
// DOFs: P2 25, serendipity 2 22, DG1 18, RT0 13, N1 0 13, BDM1 26, P3 49
```

**What a space is.** The following functions describe a space:

```cpp
p2.mesh();                     // the mesh (a reference): p2.mesh().num_cells() = 5
p2.family();                   // fe::Family::Lagrange
p2.orders()[0];                // 2: the order in direction 0
p2.options();                  // the SpaceOptions given to the constructor
p2.map_type();                 // fe::MapType::identity
rt0.map_type();                // fe::MapType::contravariant_piola
p2.value_size();               // 1: a scalar family
rt0.value_size();              // 2 = SpaceDim: a vector family
p2.element(0).size();          // 9: the Q2 element of module 1, used by the quadrangles
p2.element(3).size();          // 6: the P2 element, used by the triangles
p2.num_dofs();                 // 25
```

`element(cell)` returns the element of module 1 that the cell uses (section 9), which every cell of its shape shares. `map_type()` says how the reference functions are mapped to the cells (section 29). The map is `identity` for the scalar families, `contravariant_piola` for the H(div) families, `covariant_piola` for the H(curl) families, and `l2_piola` when the option of the same name, described below, is set.

**Options.** The structure `fe::SpaceOptions` gathers the options of a space. Each of its fields has a default value, so you only set the ones you need.

The field `element` is an `fe::ElementOptions` (section 8.2), which is passed to the elements of module 1. Its member `element.nodes` chooses the points of Lagrange and of the `_points` families, among the values of `fe::NodeFamily`: `standard`, `equispaced`, `equispaced_open`, `gauss_lobatto`, `gauss` and `padua`. The points that are defined on tensor shapes (Gauss-Lobatto, Gauss and Padua) apply to the quadrangles and hexahedra, while the triangles and tetrahedra keep their standard points. Its member `element.space` chooses between `fe::PolynomialSpace::tensor` (Q_p) and `fe::PolynomialSpace::total_degree` (P_p) for DG and DG_points on quadrangles and hexahedra.

The field `conversion` is a `std::optional<fe::NodeFamily>`, which is empty by default. It is meant for meshes of triangles and quadrangles whose points differ on the shared edges. When it is set, it gives the points of the shared edges, and the cells whose own points differ are converted. In the default mode, called fixed mode, such meshes are refused.

The field `broken` is false by default. When it is true, every DOF belongs to its cell, and the DOFs are numbered cell after cell. This gives the discontinuous version of any family, for example a discontinuous RT space or broken Lagrange functions.

The field `l2_piola` is false by default, and it can only be set for DG and DG_points. When it is true, the functions are u = u_ref / det J instead of u = u_ref. This is the space of the divergences of an H(div) space (section 31).

```cpp
// Gauss-Lobatto points on the quadrangles: the triangles keep their equispaced points, so the edges they share with
// the quadrangles disagree. Fixed mode refuses the mesh:
fe::SpaceOptions lobatto;
lobatto.element.nodes = fe::NodeFamily::gauss_lobatto;
try {
  const fe::FunctionSpace<double, 2> refused(mesh, fe::Family::Lagrange, 4, lobatto);
} catch (const std::invalid_argument& error) {
  // error.what(): "fe: FunctionSpace: cells 1 and 3 give different traces (Lagrange on the line with other points or
  // orders: use the same points on every shape or SpaceOptions::conversion, and orders per direction that agree on the
  // shared entities) to their shared edge 5"
}
// Conversion mode accepts it: the shared edges carry Gauss-Lobatto points, and the triangles are converted
lobatto.conversion = fe::NodeFamily::gauss_lobatto;
const fe::FunctionSpace<double, 2> p4(mesh, fe::Family::Lagrange, 4, lobatto);  // 81 DOFs

// Broken: every DOF belongs to its cell
fe::SpaceOptions broken;
broken.broken = true;
const fe::FunctionSpace<double, 2> p2_broken(mesh, fe::Family::Lagrange, 2, broken);  // 39 DOFs = 3 x 9 + 2 x 6

// l2_piola: u = u_ref / det J
fe::SpaceOptions piola;
piola.l2_piola = true;
const fe::FunctionSpace<double, 2> dg0(mesh, fe::Family::DG, 0, piola);  // dg0.map_type() = fe::MapType::l2_piola

// Total degree for DG on the quadrangles: P1 (3 functions) instead of Q1 (4)
fe::SpaceOptions total;
total.element.space = fe::PolynomialSpace::total_degree;
const fe::FunctionSpace<double, 2> dg1_total(mesh, fe::Family::DG, 1, total);  // 15 DOFs = 5 x 3

// Orders per direction on the 3 steel quadrangles (submesh_of_colors, section 22): 2 along the first reference
// direction of each cell, 3 along the second. The submesh is a named object: the space keeps its address.
const fe::DerivedMesh<double, 2, 2> steel = fe::submesh_of_colors(mesh, {10});
const fe::FunctionSpace<double, 2> q23(steel.mesh, fe::Family::Lagrange, {2, 3});  // 29 DOFs, 12 functions per cell
```

**Errors.** The constructor throws `std::invalid_argument` in the following cases:

- The family does not exist on a shape of the mesh, or in the dimension of the mesh.
- Two cells give a shared edge or face different traces, because their points or their orders differ, as in the example above.
- An H(div) family meets a junction (a facet shared by three cells or more), or a surface whose cells are not consistently oriented. In the second case, call `mesh.orient()` first (section 20).
- The option `l2_piola` is set with a family other than DG and DG_points.
- Conversion mode is asked for a mesh that is not of dimension 2, for a family without points, or with a point family that the family does not have.
- On a mesh with hanging facets, a fine facet and its coarse facet give different traces (section 32).

## 28. Numbering

The global DOFs are numbered by dimension of the mesh entities: first the DOFs of the vertices, then those of the edges, of the faces, and of the cells (their interiors). Each mesh entity owns a contiguous range of numbers. Inside a range, the order is that of the trace element on the entity, in the reference orientation of the entity (increasing node numbers, section 5). A broken space numbers its DOFs cell after cell.

```cpp
const fe::FunctionSpace<double, 2> p2(mesh, fe::Family::Lagrange, 2);
p2.num_dofs();   // 25 = 9 vertices + 13 edges + 3 quadrangle interiors (P2 has no interior DOF on triangles)

// The global DOFs of the functions of a cell, in the order of its element: 4 vertices, 4 edges, the interior
const fe::Span<fe::Index> dofs = p2.cell_dofs(0);   // {0, 1, 2, 3, 9, 10, 11, 12, 22}

// The DOFs owned by each entity of cell 0: the entities from the topology of the mesh (section 16)
const fe::Span<fe::Index> vertices = mesh.cell_entities(0, 0);  // vertex numbers (not node numbers)
const fe::Span<fe::Index> edges = mesh.cell_entities(0, 1);     // edge numbers
for (int v = 0; v < static_cast<int>(vertices.size()); ++v) {
  const fe::DofRange range = p2.entity_dofs(0, vertices[v]);  // DOFs range.first to range.first + range.size - 1
  // vertex 0: DOF 0, vertex 1: DOF 1, vertex 2: DOF 2, vertex 3: DOF 3 (range.size = 1)
}
for (int e = 0; e < static_cast<int>(edges.size()); ++e) {
  const fe::DofRange range = p2.entity_dofs(1, edges[e]);
  // edge 0: DOF 9, edge 1: DOF 10, edge 2: DOF 11, edge 3: DOF 12 (range.size = 1)
}
p2.entity_dofs(2, 0);   // the interior of cell 0: first 22, size 1
p2.entity_dofs(2, 3);   // the interior of triangle 3: size 0

// Where the DOFs are: the point of each DOF, mapped by its cell (2 x num_dofs())
const fe::PointMatrix<double, 2> where = p2.dof_points();
// where.col(22) = (0.25, 0.25): the centre of cell 0

// The DOFs whose functions are not zero on the boundary, on some colours of facets
p2.boundary_dofs();         // the whole boundary: 16 DOFs
p2.boundary_dofs({2});      // the right side: {4, 5, 8, 15, 19}, all at x = 1
p2.boundary_dofs({1, 4});   // the bottom and left sides: 9 DOFs

// A broken space: the DOFs of the cells, one after the other; the vertices and edges own none
const fe::FunctionSpace<double, 2> p2_broken(mesh, fe::Family::Lagrange, 2, broken);
p2_broken.cell_dofs(1);            // {9, 10, ..., 17}
p2_broken.entity_dofs(1, 0).size;  // 0
```

The function `cell_dofs(cell)` lists the global DOFs of the basis functions that are not zero on the cell. On most cells, there is one DOF per function of the element, in the order of the element, with the orientations of the shared edges and faces already applied. As a result, two cells that share an edge give the same global functions on it, whatever their orientations. Along a hanging facet the list is different, as section 32 explains.

The function `entity_dofs(dim, e)` returns a `fe::DofRange`, whose members `first` and `size` describe the DOFs owned by entity e of dimension dim. When dim is equal to Dim, the entity is the interior of cell e. These DOFs are those of the trace element on the entity, in the reference orientation of the entity. A hanging vertex, edge or face owns no DOF.

The function `boundary_dofs(colors)` selects the facets of the given colours, whether they lie on the boundary or inside the mesh; when no colours are given, it selects every boundary facet. It returns the DOFs whose trace on these facets is not zero. For H1 families, these are the DOFs of the vertices, edges and faces of the facets. For H(div) families they are the normal DOFs, and for H(curl) families they are the tangential DOFs. The list is sorted and has no repeats. DG and DG_points have no trace, so they return an empty list, while a broken space returns the DOFs of every cell that touches the facets. On a mesh of lines (Dim = 1), the colours are those of the vertex nodes, given by `colors(0)`.

The function `dof_points()` places each DOF in physical space. A point DOF is placed at its point, and a moment is placed at the centroid of its edge, face or cell. The DOFs of a shared entity get the same point from every cell. The points are computed again at each call.

## 29. Values on cells

```cpp
explicit CellValues(const FunctionSpace<T, Dim, SpaceDim>& space);
```

A `CellValues` evaluates the global basis functions of a space on one cell at a time. `reinit` chooses the cell and the points; the accessors then compute what is asked, once, and keep it until the next `reinit`.

**Placing the points.** There are six `reinit` functions:

- `reinit(cell, rule)` uses the points of a quadrature rule on the shape of the cell. The basis at these points is computed once per element and rule, and the space keeps it.
- `reinit(cell, xi)` uses any reference points of the cell, given as a `Dim x n` matrix. The basis is then evaluated at each call, and the weights are the measure factors alone, as if every rule weight were 1.
- `reinit(cell, facet, rule)` uses the points of a rule on the facet `facet` of the cell, given by its local number (section 30). The points are taken in the reference orientation of the mesh facet, so the two cells of an interior facet get the same physical points in the same order.
- `reinit(cell, facet, eta)` uses any points of the reference element of the facet, given as a `(Dim - 1) x n` matrix.
- `reinit_across(cell, facet, rule)` and `reinit_across(cell, facet, eta)` evaluate the cell on the other side of the facet, at the points that `reinit(cell, facet, ...)` places (section 30).

**What reinit fixed.** The function `cell()` returns the current cell, or -1 before the first `reinit`. The function `size()` returns the number of rows of every quantity, and `num_points()` returns the number of points. The function `dofs()` returns the global DOFs of the rows, which are those of `cell_dofs(cell)`, and `space()` returns the space.

**Geometry at the points.** The function `points()` returns the physical points, as a `SpaceDim x n` matrix. The function `weights()` returns the integration weights. After a reinit on a cell, each weight is the rule weight times |det J|, or times sqrt(det(J^T J)) on surfaces and on lines in space. After a reinit on a facet, each weight is the rule weight times the length or area element of the facet. In both cases, the integral of a function f over the cell or the facet is approximately the sum over q of weights()(q) f(x_q). The function `jacobians()` returns the Jacobian of the map of the cell at each point, as a `std::vector` of `SpaceDim x Dim` matrices.

The function `normals()` returns unit normals, as a `SpaceDim x n` matrix. After a reinit on a facet, they point out of the cell. On surfaces, these normals lie in the tangent plane of the cell, so they are the conormals of the facet. After a reinit on a cell, `normals()` gives the normals of a surface in space or of a line in the plane, and the other cells have none.

**The basis functions.** Each of the functions below returns a `fe::PointValues`, which holds the values at all the points and gives them point by point. For each point q, `p[q]` is a matrix with one row per function and one column per component, and row i is the global function `dofs()[i]`. The matrix `p.matrix()` is the whole block, of size `size() x (columns x num_points())`, with the points one after the other. The following quantities are available:

- `bf()` gives the values of the functions. It has 1 column for scalar families, and SpaceDim columns for the H(div) and H(curl) families.
- `grad_bf()` gives the gradients of the functions of scalar families, with SpaceDim columns. On surfaces and on lines in space, these are the tangential gradients.
- `hessian_bf()` gives the Hessians, with SpaceDim x SpaceDim columns: the second derivative d2 phi / dx_a dx_b is in column SpaceDim a + b. It is available on plane and volume cells only.
- `laplacian_bf()` gives the Laplacians, in 1 column, under the same conditions as the Hessians.
- `div_bf()` gives the divergences of the functions of H(div) families. On surfaces, these are the surface divergences.
- `curl_bf()` gives the curls of the functions of H(curl) families. The curl is a scalar in 2D, and also on surfaces, where it is n . curl; it is a vector in 3D.
- `curlS_bf()` gives the surface curls grad(phi) x n of the functions of scalar families, after a reinit on a cell. It has 3 columns on surfaces in space, and 1 column on lines in the plane, where it is -d phi / ds.

**Maps.** Let J be the Jacobian of the cell, and let g be det J, or sqrt(det(J^T J)) on surfaces and on lines in space. The functions are mapped from the reference cell as follows:

- The identity map is used by Lagrange, Serendipity, DG and DG_points. It gives u = u_ref and grad u = J^-T grad_ref u_ref.
- The contravariant Piola map is used by the H(div) families. It gives u = J u_ref / g and div u = div_ref u_ref / g.
- The covariant Piola map is used by the H(curl) families. It gives u = J^-T u_ref. In 3D the curl is curl u = J curl_ref u_ref / g, and in 2D the scalar curl is curl_ref u_ref / g.
- The l2_piola map gives u = u_ref / g, and no derivative is defined for it.

On surfaces and on lines in space, J^-T stands for J (J^T J)^-1, which gives tangential vectors.

### 29.1 Integrals on a cell

```cpp
const fe::FunctionSpace<double, 2> p2(mesh, fe::Family::Lagrange, 2);
fe::CellValues<double, 2> values(p2);  // keeps the address of p2: p2 must outlive it

// The points of a rule on cell 0, the quadrangle [0, 0.5] x [0, 0.5]
const fe::QuadratureRule<double, 2>& rule = fe::quadrature<double, 2>(mesh.cell_shape(0), 4);
values.reinit(0, rule);
values.cell();          // 0
values.size();          // 9 functions
values.num_points();    // 9 points (Gauss rule of order 4 on the quadrangle: 3 x 3)
values.dofs();          // {0, 1, 2, 3, 9, 10, 11, 12, 22}
values.points();        // 2 x 9: the first point is (0.0563508, 0.0563508)
values.weights().sum(); // 0.25: the area of the cell
values.jacobians()[0];  // [0.5, 0; 0, 0.5]

// The values, point by point: phi[q] has one row per function and one column (a scalar family)
const fe::PointValues<double, Eigen::Dynamic> phi = values.bf();
phi.size();             // 9 points
phi.cols();             // 1 column
phi[0];                 // 9 x 1: the values of the 9 functions at point 0
double worst = 0;
for (const auto p : phi) worst = std::max(worst, std::abs(p.sum() - 1));  // range-for over the points
// worst = 0: the Lagrange functions sum to 1 at every point

// A local mass matrix, point by point
const auto w = values.weights();
fe::Matrix<double> mass = fe::Matrix<double>::Zero(values.size(), values.size());
for (int q = 0; q < values.num_points(); ++q) mass.noalias() += w(q) * phi[q] * phi[q].transpose();
// The same with every point at once: B is size() x num_points(), so mass = B W B^T
const fe::MatrixView<double> B = phi.matrix();
const fe::Matrix<double> fast = B * w.asDiagonal() * B.transpose();   // equal to mass; mass.sum() = 0.25

// A local stiffness matrix, point by point: grad[q] is size() x 2
const auto grad = values.grad_bf();
fe::Matrix<double> stiffness = fe::Matrix<double>::Zero(values.size(), values.size());
for (int q = 0; q < values.num_points(); ++q) stiffness.noalias() += w(q) * grad[q] * grad[q].transpose();
// The same with every point at once: grad_bf().matrix() is size() x (2 num_points()), point q in columns 2q and
// 2q + 1, so each weight is repeated twice
const fe::Vector<double> w2 = w.transpose().replicate(2, 1).reshaped();  // w0, w0, w1, w1, ...
const fe::MatrixView<double> G = grad.matrix();
const fe::Matrix<double> fast_stiffness = G * w2.asDiagonal() * G.transpose();  // equal to stiffness
```

The products over every point at once (`matrix()`) are the fastest way to build local matrices. The loops over `p[q]` are simpler to write, and fit terms with coefficients that change from point to point.

### 29.2 Discrete functions

A discrete function is a vector u of `num_dofs()` coefficients. On a cell, its coefficients are `u(dofs()[i])`, and its value at point q is the sum over i of `u(dofs()[i]) * phi[q](i, 0)`.

```cpp
// u = x^2 + y^2 is in P2 (interpolate: section 31); its Laplacian is 4 and its Hessian (2, 0, 0, 2)
const fe::Vector<double> u = fe::interpolate(p2, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> f) {
  f.row(0) = x.colwise().squaredNorm();
});
fe::Vector<double> local(values.size());
for (int i = 0; i < values.size(); ++i) local(i) = u(values.dofs()[i]);  // the coefficients on the cell
const fe::Vector<double> laplacian = values.laplacian_bf().matrix().transpose() * local;  // one value per point: 4
const fe::Matrix<double> hessian = values.hessian_bf()[0].transpose() * local;           // at point 0: (2, 0, 0, 2)

// The value of u at a physical point: the cell that holds it, its reference point (projection, section 19), then
// the basis there
fe::PointMatrix<double, 2> target(2, 1);
target << 0.8, 0.9;
for (fe::Index c = 0; c < mesh.num_cells(); ++c) {
  const fe::Projection<double> found = mesh.project(c, target);  // the closest point of the cell
  if ((found.points - target).norm() > 1e-12) continue;           // the point is not in this cell
  values.reinit(c, found.xi);                                     // arbitrary reference points: Dim x n
  local.resize(values.size());
  for (int i = 0; i < values.size(); ++i) local(i) = u(values.dofs()[i]);
  const double value = values.bf()[0].col(0).dot(local);          // 1.45, in cell 4
  break;
}
```

### 29.3 Vector families

The values of H(div) and H(curl) functions have SpaceDim columns: `bf()[q]` is `size() x 2` in 2D.

```cpp
// v = (x^2, x y) is in RT1, and its divergence is 3x
const fe::FunctionSpace<double, 2> rt1(mesh, fe::Family::RT, 1);
const fe::Vector<double> v = fe::interpolate(rt1, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> f) {
  f.row(0) = x.row(0).cwiseProduct(x.row(0));   // first component
  f.row(1) = x.row(0).cwiseProduct(x.row(1));   // second component
});
fe::CellValues<double, 2> flux(rt1);
flux.reinit(3, fe::quadrature<double, 2>(mesh.cell_shape(3), 2));  // cell 3: a triangle
local.resize(flux.size());
for (int i = 0; i < flux.size(); ++i) local(i) = v(flux.dofs()[i]);
const Eigen::Vector2d at0 = flux.bf()[0].transpose() * local;  // the vector v at point 0
const double div0 = flux.div_bf()[0].col(0).dot(local);        // its divergence
// at point 0 = (0.916667, 0.833333): v = (0.840278, 0.763889) and div v = 2.75 = 3x

// w = (-y, x) is in N1 0, and its curl (a scalar in 2D) is 2
const fe::FunctionSpace<double, 2> n1(mesh, fe::Family::N1, 0);
const fe::Vector<double> rotation = fe::interpolate(n1, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> f) {
  f.row(0) = -x.row(1);
  f.row(1) = x.row(0);
});
fe::CellValues<double, 2> circulation(n1);
circulation.reinit(0, rule);
local.resize(circulation.size());
for (int i = 0; i < circulation.size(); ++i) local(i) = rotation(circulation.dofs()[i]);
const fe::Vector<double> curl = circulation.curl_bf().matrix().transpose() * local;  // 2 at every point
```

### 29.4 Surfaces

On a surface in space (`Mesh<T, 2, 3>`) or a line in the plane (`Mesh<T, 1, 2>`), the gradients are tangential, and `normals()` after a cell reinit gives the normal of the cell. `curlS_bf()` gives grad(phi) x n, the surface curl of boundary element methods. Here the surface is the closed boundary of the L-shaped volume of section 30. The integral of the surface curl of a continuous function over a closed surface is zero:

```cpp
const fe::DerivedMesh<double, 2, 3> skin = fe::boundary(volume);   // 22 quadrangles in space, oriented outwards
const fe::FunctionSpace<double, 2, 3> surface_p1(skin.mesh, fe::Family::Lagrange, 1);
fe::CellValues<double, 2, 3> on_surface(surface_p1);
const fe::Vector<double> s = fe::interpolate(surface_p1, [](fe::PointsIn<double, 3> x, fe::MatrixOut<double> f) {
  f.row(0) = x.row(0).cwiseProduct(x.row(1)) + x.row(2);     // s = x y + z
});
Eigen::Vector3d integral = Eigen::Vector3d::Zero();
double area = 0;
for (fe::Index c = 0; c < skin.mesh.num_cells(); ++c) {
  on_surface.reinit(c, fe::quadrature<double, 2>(skin.mesh.cell_shape(c), 2));
  local.resize(on_surface.size());
  for (int i = 0; i < on_surface.size(); ++i) local(i) = s(on_surface.dofs()[i]);
  const auto curls = on_surface.curlS_bf();  // curls[q]: size() x 3
  for (int q = 0; q < on_surface.num_points(); ++q) integral += on_surface.weights()(q) * curls[q].transpose() * local;
  area += on_surface.weights().sum();
}
// area = 5.5, integral = 0; on cell 0, on_surface.normals().col(0) = (-1, 0, 0): the outward normal of the face x = 0
```

## 30. Facets and edges of a cell

This section shows how to visit the facets of a cell (its edges in 2D, its faces in 3D), tell the boundary from the interior, read the colours, and integrate on them. It also covers the edges of 3D cells, and the facets seen from both sides.

**Colours.** Every cell, face, edge and node has a colour (section 17). The colours of the cells are given by `mesh.colors()`, those of the facets by `mesh.colors(Dim - 1)`, those of the edges by `mesh.colors(1)`, and those of the nodes by `mesh.colors(0)`, indexed by node number. On a const mesh, each of them is a `std::vector<int>`; on a mutable mesh, it is a writable view. The colour of a cell often stands for a material, and it is read inside the assembly loop:

```cpp
// The colour of a cell as a material coefficient: k = 1 in steel (colour 10), 2 in copper (colour 11)
double integral_k = 0;
for (fe::Index cell = 0; cell < mesh.num_cells(); ++cell) {
  const double k = mesh.colors()[static_cast<std::size_t>(cell)] == 11 ? 2.0 : 1.0;
  values.reinit(cell, fe::quadrature<double, 2>(mesh.cell_shape(cell), 1));
  integral_k += k * values.weights().sum();
}
// integral_k = 1.25 = 0.75 x 1 + 0.25 x 2
```

**Local and global numbers.** The facets of a cell have local numbers f = 0, 1, ..., in the order of the reference element of module 0 (section 4). The mesh gives everything else about them.

The global number of facet f of cell c is `mesh.cell_entities(c, Dim - 1)[f]`. It is an edge number in 2D, and a face number in 3D.

The cells across the facet are given by `mesh.neighbours(c, f)`, as a list of `fe::CellEntity`. The member `cell` of each entry is a cell across, and its member `entity` is the local number of the facet in that cell. The list is empty on the boundary. A conforming interior facet has one cell across, and a junction (a facet shared by three cells or more) has several. Across a hanging facet (section 32), the coarse side sees all the fine cells, and each fine side sees the coarse cell.

The colour of the facet is `mesh.colors(Dim - 1)[global]`, where `global` is its global number. It is `fe::no_color` (-1) if the facet has no colour. The map `mesh.color_names(Dim - 1)` gives the names of the colours.

Finally, `fe::reference_element<T, Dim>(mesh.cell_shape(c))` returns the reference element of the cell. Its function `entity_shape(Dim - 1, f)` gives the shape of facet f, which is a line in 2D, and a triangle or a quadrangle in 3D; this shape is needed to choose the quadrature rule. Its function `entity_map<Dim - 1>(f)` places the reference element of the facet in the reference cell, and its function `num_entities(Dim - 1)` returns the number of facets.

After `values.reinit(c, f, rule)`, the points `points()` lie on the facet, and the weights `weights()` include the length or area element of the facet. The normals `normals()` point out of cell c, and the basis functions are those of cell c, restricted to the facet.

### 30.1 The edges of a 2D cell

```cpp
const fe::FunctionSpace<double, 2> p2(mesh, fe::Family::Lagrange, 2);
fe::CellValues<double, 2> values(p2);
const std::vector<int>& edge_colors = mesh.colors(1);            // one colour per edge of the mesh
const std::map<int, std::string>& names = mesh.color_names(1);   // the names of the edge colours
const fe::QuadratureRule<double, 1>& line = fe::quadrature<double, 1>(fe::Shape::line, 4);

// The edges of cell 1 (the quadrangle [0.5, 1] x [0, 0.5]), one by one
const fe::Index c = 1;
const fe::Span<fe::Index> edges = mesh.cell_entities(c, 1);  // global numbers of its edges, in local order
for (int f = 0; f < static_cast<int>(edges.size()); ++f) {
  const fe::Span<fe::CellEntity> across = mesh.neighbours(c, f);  // the cells on the other side
  const int colour = edge_colors[static_cast<std::size_t>(edges[f])];
  values.reinit(c, f, line);  // the points of the rule on edge f
  const bool on_boundary = across.size() == 0;
  const double length = values.weights().sum();
  const auto normal = values.normals().col(0);  // the outward normal at the first point
}
// edge 0 (number 4): boundary, colour 1 (bottom), length 0.5, outward normal (0, -1)
// edge 1 (number 5): interior, cell 3 across (its edge 2), length 0.5, outward normal (0, 1)
// edge 2 (number 3): interior, cell 0 across (its edge 3), length 0.5, outward normal (-1, 0)
// edge 3 (number 6): boundary, colour 2 (right), length 0.5, outward normal (1, 0)

// Arbitrary points of a facet: here the middle of edge 0 of cell 1, eta = 0.5 in the reference coordinate of the
// edge (reinit_across(c, f, eta) takes the same points)
values.reinit(1, 0, fe::PointMatrix<double, 1>::Constant(1, 1, 0.5));
values.points();   // (0.75, 0): the middle of the bottom edge of cell 1
```

The same loop over every cell sums the length of each coloured side, and the flux of v = (x^2, y) out of the square. By the divergence theorem, this flux is the integral of div v = 2x + 1, which is 2:

```cpp
std::map<int, double> lengths;
double flux = 0;
for (fe::Index cell = 0; cell < mesh.num_cells(); ++cell) {
  const fe::Span<fe::Index> sides = mesh.cell_entities(cell, 1);
  for (int f = 0; f < static_cast<int>(sides.size()); ++f) {
    if (mesh.neighbours(cell, f).size() != 0) continue;  // only the boundary
    values.reinit(cell, f, line);
    const auto x = values.points();
    const auto n = values.normals();
    const auto w = values.weights();
    lengths[edge_colors[static_cast<std::size_t>(sides[f])]] += w.sum();
    for (int q = 0; q < values.num_points(); ++q) flux += w(q) * (x(0, q) * x(0, q) * n(0, q) + x(1, q) * n(1, q));
  }
}
// lengths: bottom 1, right 1, top 1, left 1; flux 2
```

To integrate a basis function or a discrete function on the facet, use `values.bf()` and `values.dofs()` as on a cell: the Neumann term of section 26 is an example.

### 30.2 The faces of a 3D cell

The volume of these examples is the L-shaped part of the square made of the three steel quadrangles, extruded along z in two layers of 0.5 (6 hexahedra, section 22). The extrusion gives the side faces the colours of the edges they come from (1 to 4). The faces at z = 0 and z = 1, and the faces along the triangles that were left out, have no colour. The function below colours them by the height of their centre: it shows how to write colours, and how to find a point of a face.

```cpp
fe::Mesh<double, 3> l_shaped_volume(const fe::Mesh<double, 2>& square) {
  const fe::DerivedMesh<double, 2, 2> steel = fe::submesh_of_colors(square, {10});        // the 3 quadrangles
  fe::Mesh<double, 3> volume = fe::extrude<3>(steel.mesh, Eigen::Vector3d(0, 0, 1), 2);  // 6 hexahedra
  for (fe::Index c = 0; c < volume.num_cells(); ++c) {
    const fe::ReferenceElement<double, 3>& reference = fe::reference_element<double, 3>(volume.cell_shape(c));
    const fe::Span<fe::Index> faces = volume.cell_entities(c, 2);
    for (int f = 0; f < static_cast<int>(faces.size()); ++f) {
      if (volume.neighbours(c, f).size() != 0) continue;         // an interior face
      if (volume.colors(2)[faces[f]] != fe::no_color) continue;  // a side, already coloured
      // The centre of the face: the centroid of its reference element, placed on face f of the reference cell, then
      // mapped by the cell
      const fe::AffineMap<double, 3, 2>& on_cell = reference.entity_map<2>(f);
      const fe::ReferenceElement<double, 2>& face = fe::reference_element<double, 2>(reference.entity_shape(2, f));
      const Eigen::Vector3d xi = on_cell.origin + on_cell.jacobian * face.centroid();
      const double z = volume.map(c, xi)(2, 0);
      volume.colors(2)[faces[f]] = z < 1e-12 ? 5 : z > 1 - 1e-12 ? 6 : 7;  // writable view of the face colours
    }
  }
  volume.color_names(2)[5] = "floor";
  volume.color_names(2)[6] = "ceiling";
  volume.color_names(2)[7] = "interface";
  return volume;
}
```

The loop over the faces is the loop over the edges in 2D, with a rule on the shape of each face:

```cpp
const fe::FunctionSpace<double, 3> q1(volume, fe::Family::Lagrange, 1);
fe::CellValues<double, 3> values3(q1);
const std::vector<int>& face_colors = volume.colors(2);
std::map<int, double> areas;
double volume_flux = 0;  // the flux of (x, y, z) out of the volume: 3 times the volume
for (fe::Index cell = 0; cell < volume.num_cells(); ++cell) {
  const fe::ReferenceElement<double, 3>& reference = fe::reference_element<double, 3>(volume.cell_shape(cell));
  const fe::Span<fe::Index> faces = volume.cell_entities(cell, 2);
  for (int f = 0; f < reference.num_entities(2); ++f) {
    if (volume.neighbours(cell, f).size() != 0) continue;  // an interior face
    const fe::QuadratureRule<double, 2>& rule = fe::quadrature<double, 2>(reference.entity_shape(2, f), 2);
    values3.reinit(cell, f, rule);
    const auto x = values3.points();
    const auto n = values3.normals();
    const auto w = values3.weights();  // rule weight times the area element of the face
    areas[face_colors[static_cast<std::size_t>(faces[f])]] += w.sum();
    for (int q = 0; q < values3.num_points(); ++q) volume_flux += w(q) * x.col(q).dot(n.col(q));
  }
}
// areas: bottom 1, right 0.5, top 0.5, left 1, floor 0.75, ceiling 0.75, interface 1; flux 2.25
```

### 30.3 The edges of a 3D cell

The edges of a 3D cell are not facets: `neighbours` does not apply to them, and `reinit` has no edge version. The mesh gives their numbers (`cell_entities(c, 1)`), their colours (`colors(1)`), their vertices (`entity_vertices(1, e)`, node numbers) and the cells around them (`entity_cells(1, e)`). An edge is on the boundary when one of the cells around it has a boundary face that contains it:

```cpp
bool edge_on_boundary(const fe::Mesh<double, 3>& mesh, fe::Index edge) {
  const fe::Span<fe::Index> ends = mesh.entity_vertices(1, edge);  // node numbers of its two vertices
  for (const fe::CellEntity& around : mesh.entity_cells(1, edge)) {
    const fe::Span<fe::Index> faces = mesh.cell_entities(around.cell, 2);
    for (int f = 0; f < static_cast<int>(faces.size()); ++f) {
      if (mesh.neighbours(around.cell, f).size() != 0) continue;  // an interior face
      const fe::Span<fe::Index> corners = mesh.entity_vertices(2, faces[f]);
      int found = 0;
      for (const fe::Index corner : corners) found += corner == ends[0] || corner == ends[1];
      if (found == 2) return true;
    }
  }
  return false;
}
```

To integrate along an edge, place the points of a line rule on the edge of the reference cell (`entity_map<1>`), and use `reinit(cell, xi)` with these points. The length element is |J t|, where t is the tangent of the edge in the reference cell (the column of the map) and J the Jacobian of the cell:

```cpp
const fe::Span<fe::Index> cell_edges = volume.cell_entities(0, 1);   // the 12 edges of hexahedron 0
const fe::ReferenceElement<double, 3>& hexahedron = fe::reference_element<double, 3>(volume.cell_shape(0));
int boundary_edges = 0;
double total_length = 0;
for (int e = 0; e < static_cast<int>(cell_edges.size()); ++e) {
  boundary_edges += edge_on_boundary(volume, cell_edges[e]);
  const fe::AffineMap<double, 3, 1>& edge = hexahedron.entity_map<1>(e);  // xi = origin + jacobian * s
  const fe::PointMatrix<double, 3> xi = (edge.jacobian * line.points()).colwise() + edge.origin;
  values3.reinit(0, xi);   // weights() are not used: they are |det J|, the volume factor
  for (int q = 0; q < values3.num_points(); ++q)
    total_length += line.weights()(q) * (values3.jacobians()[static_cast<std::size_t>(q)] * edge.jacobian).norm();
}
// 12 edges, 10 on the boundary (the 2 others are inside the volume), total length 6 = 12 x 0.5;
// volume.colors(1)[cell_edges[0]] = -1: the extrusion gave the edges no colour
```

The values of the basis functions at these points (`values3.bf()`) are those of the cell on the edge.

### 30.4 Both sides of a facet

Terms on interior facets (jumps, averages, interior penalty and discontinuous Galerkin methods) need the functions of the two cells at the same points. `reinit_across(c, f, rule)` evaluates the cell on the other side of facet f of cell c, at the points that `reinit(c, f, rule)` places, in the same order. The weights are those of the facet of c, and the normals point out of the cell across. It requires exactly one cell across. It therefore throws on the boundary, at a junction, and from the coarse side of a hanging facet, where the fine sides must be used instead.

To visit each interior facet once, take a conforming facet from its cell of smaller number, and a hanging facet from each of its fine sides. The example builds the matrix of the jumps of discontinuous P1, the integral of [u] [v] over the interior edges, where [u] = u on this side - u across:

```cpp
// DG_points has nodal DOFs, so a vector of ones is the constant 1 (DG has an orthonormal basis, whose DOFs are not
// values)
const fe::FunctionSpace<double, 2> dg1(mesh, fe::Family::DG_points, 1);
fe::CellValues<double, 2> here(dg1), there(dg1);
std::vector<Eigen::Triplet<double>> entries;
std::vector<fe::Index> both;  // the DOFs of the two cells
fe::Vector<double> jump;      // the jumps of their functions at one point
for (fe::Index cell = 0; cell < mesh.num_cells(); ++cell) {
  const fe::Span<fe::Index> sides = mesh.cell_entities(cell, 1);
  for (int f = 0; f < static_cast<int>(sides.size()); ++f) {
    const fe::Span<fe::CellEntity> across = mesh.neighbours(cell, f);
    if (across.size() != 1) continue;  // boundary (no cell), or the coarse side of a hanging edge (several)
    const fe::CellEntity other = across[0];
    const bool hanging = sides[f] != mesh.cell_entities(other.cell, 1)[other.entity];
    if (!hanging && other.cell < cell) continue;  // a conforming edge: from the cell of smaller number only
    here.reinit(cell, f, line);
    there.reinit_across(cell, f, line);  // the cell across, at the same physical points, in the same order
    both.assign(here.dofs().begin(), here.dofs().end());
    both.insert(both.end(), there.dofs().begin(), there.dofs().end());
    jump.resize(here.size() + there.size());
    for (int q = 0; q < here.num_points(); ++q) {
      jump << here.bf()[q].col(0), -there.bf()[q].col(0);
      const fe::Matrix<double> local = here.weights()(q) * jump * jump.transpose();
      for (std::size_t i = 0; i < both.size(); ++i)
        for (std::size_t j = 0; j < both.size(); ++j)
          entries.emplace_back(static_cast<int>(both[i]), static_cast<int>(both[j]),
                               local(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)));
    }
  }
}
Eigen::SparseMatrix<double> J(dg1.num_dofs(), dg1.num_dofs());
J.setFromTriplets(entries.begin(), entries.end());
// 5 interior edges. J times the constant 1 is 0; for u = x + 2y (continuous) u.J.u = 0; for the indicator of the
// copper cells, u.J.u = 1, the length of the interface between steel and copper
```

## 31. Interpolation, visualisation, derivative and trace matrices

### 31.1 Interpolation

```cpp
template <class T, int Dim, int SpaceDim, class F>
Vector<T> interpolate(const FunctionSpace<T, Dim, SpaceDim>& space, F&& f);
void interpolate(const FunctionSpace<T, Dim, SpaceDim>& space, F&& f, Eigen::Ref<Vector<T>> u);
void interpolate_boundary(const FunctionSpace<T, Dim, SpaceDim>& space, F&& f, Eigen::Ref<Vector<T>> u,
                          const std::vector<int>& colors = {});
```

The vectors are `Eigen::Ref`, so a `fe::Vector<T>` or a contiguous part of one can be passed. `interpolate` computes the DOFs of a function f, so entry j of the result is DOF j applied to f. For a point DOF, this is the value of f at its point; for the other DOFs, it is a moment of f, of its normal component or of its tangential components. The result reproduces every function of the space exactly. A DOF that several cells share reads the same values of f in each of them.

The function f is any callable `f(x, values)`. `x` (a `fe::PointsIn<T, SpaceDim>`) holds physical points, one per column. `values` (a `fe::MatrixOut<T>`, `value_size() x m`) receives the value of f at each point, one column per point, and every entry must be written. f is called once per cell, with all the points the cell needs, so it can work on whole rows at once.

```cpp
const fe::FunctionSpace<double, 2> p2(mesh, fe::Family::Lagrange, 2);
const auto quadratic = [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> f) {
  f.row(0) = x.row(0).cwiseProduct(x.row(0)) + 3 * x.row(0).cwiseProduct(x.row(1)) - x.row(1);  // x^2 + 3xy - y
};
const fe::Vector<double> u = fe::interpolate(p2, quadratic);   // allocating version: 25 entries
fe::Vector<double> blocks(p2.num_dofs() + 10);                  // writing version: into a part of a larger vector,
fe::interpolate(p2, quadratic, blocks.head(p2.num_dofs()));     // for example one block of a coupled problem

// Only the DOFs of the right side (colour 2); the other entries of g keep their values. f is evaluated only at
// points of these facets, so it may be defined there only (boundary data).
fe::Vector<double> g = fe::Vector<double>::Zero(p2.num_dofs());
fe::interpolate_boundary(p2, quadratic, g, {2});   // 5 DOFs set: those of p2.boundary_dofs({2})
```

For a vector family, `values` has SpaceDim rows: `f.row(0)` and `f.row(1)` are the two components (section 29.3). For H(div) spaces on a surface that folds at an edge, the two cells of the edge measure the flux of f through different conormals; the DOF of the edge is their mean.

### 31.2 Visualisation

`node_values(space, u)` gives the values of the discrete function at the nodes of the mesh, which are its vertices and its high-order nodes, numbered as in the mesh. The result is a matrix of size `value_size() x num_nodes()`, which can be passed directly to `write_mesh` (section 21). At a node shared by several cells, the value is the mean of the values of the cells. This mean is exact for continuous functions, and it averages the jumps of discontinuous ones.

```cpp
const fe::Matrix<double> at_nodes = fe::node_values(p2, u);   // 1 x 9; at node 8, the corner (1, 1): 3
fe::write_mesh(mesh, "guide_solution.vtu", {{"u", at_nodes}}); // open it in ParaView: the array "u" on the nodes
```

### 31.3 Derivative matrices

`derivative_matrix(from, to)` gives the matrix D (`to.num_dofs() x from.num_dofs()`) such that the derivative of the function with coefficients a in `from` is the function with coefficients D a in `to`. The derivative is chosen from the families of the two spaces:

- From H1 to H(curl), in dimensions 2 and 3, the derivative is the gradient. On surfaces, it is the tangential gradient.
- From H1 to H(div), in dimension 2, the derivative is the rotated gradient (du/dy, -du/dx). On surfaces, it is grad u x n.
- From H(curl) to L2 with `l2_piola`, in dimension 2, the derivative is the scalar curl.
- From H(curl) to H(div), in dimension 3, the derivative is the curl.
- From H(div) to L2 with `l2_piola`, in dimensions 2 and 3, the derivative is the divergence.

The matrix D is exact, also on curved cells, because it is built from the reference elements, without quadrature. The derivative of the functions of `from` must lie in `to`, which constrains the orders of the two spaces. Otherwise, `derivative_matrix` throws `std::invalid_argument` with the message of module 1. Both spaces must be built on the same mesh object.

```cpp
// The gradient of P2 lies in N1 1
const fe::FunctionSpace<double, 2> n1(mesh, fe::Family::N1, 1);
const Eigen::SparseMatrix<double> gradient = fe::derivative_matrix(p2, n1);   // 42 x 25, 171 entries
const fe::Vector<double> exact_gradient = fe::interpolate(n1, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> f) {
  f.row(0) = 2 * x.row(0) + 3 * x.row(1);                            // d/dx of x^2 + 3xy - y
  f.row(1) = 3 * x.row(0) - fe::Matrix<double>::Ones(1, x.cols());   // d/dy
});
// gradient * u equals exact_gradient (to rounding)

// The divergence of RT1 lies in DG1 with l2_piola
const fe::FunctionSpace<double, 2> rt1(mesh, fe::Family::RT, 1);
fe::SpaceOptions piola;
piola.l2_piola = true;
const fe::FunctionSpace<double, 2> dg1(mesh, fe::Family::DG, 1, piola);
const Eigen::SparseMatrix<double> divergence = fe::derivative_matrix(rt1, dg1);
// for v = (x^2, x y) in RT1: divergence * v = interpolate(dg1, 3x)
```

### 31.4 Trace matrices

`trace_matrix(space, trace, derived)` gives the matrix R (`trace.num_dofs() x space.num_dofs()`) such that the trace of the function with coefficients a is the function with coefficients R a in `trace`. Here `derived` is the boundary or the entities of the mesh (`fe::boundary`, `fe::entities`, section 22), and `trace` is a space on `derived.mesh`. Each cell of `derived` takes the trace from its source cell, `link.cell`. The trace is chosen from the families of the two spaces:

- When both spaces are H1 spaces or L2 spaces without `l2_piola`, the trace is made of the values, on entities of any dimension.
- From H(div) into L2 with `l2_piola`, on facets, the trace is the normal component, with the normal that points out of the source cell.
- From H(curl) into H(curl), from volumes onto faces, the trace is made of the tangential components.
- From H(curl) into L2 with `l2_piola`, onto edges, the trace is the tangential component.

```cpp
const fe::DerivedMesh<double, 1, 2> skin = fe::boundary(mesh);                       // 8 lines, oriented outwards
const fe::FunctionSpace<double, 1, 2> p2_skin(skin.mesh, fe::Family::Lagrange, 2);   // P2 on the boundary
const Eigen::SparseMatrix<double> trace = fe::trace_matrix(p2, p2_skin, skin);       // 16 x 25
// trace * u equals interpolate(p2_skin, quadratic)

// The normal trace of RT1 into DG1 with l2_piola on the boundary: its integral is the flux of v, the integral of
// div v = 3x over the square, 1.5
const fe::FunctionSpace<double, 1, 2> dg1_skin(skin.mesh, fe::Family::DG, 1, piola);
const fe::Vector<double> normal_trace = fe::trace_matrix(rt1, dg1_skin, skin) * v;
fe::CellValues<double, 1, 2> on_line(dg1_skin);
double flux = 0;
for (fe::Index c = 0; c < skin.mesh.num_cells(); ++c) {
  on_line.reinit(c, fe::quadrature<double, 1>(fe::Shape::line, 2));
  for (int i = 0; i < on_line.size(); ++i)
    flux += normal_trace(on_line.dofs()[i]) * on_line.bf().matrix().row(i).dot(on_line.weights());
}
// flux = 1.5
```

## 32. Non-conforming meshes

Non-conforming refinement (section 23) splits some cells and leaves their neighbours as they are. A facet of a neighbour that the children cover in part becomes a hanging facet: its coarse side is the facet of the neighbour, and its fine sides are the facets of the children. The vertices, edges and faces of the fine sides that lie inside a coarse facet (or a coarse edge, in 3D) are hanging entities. Spaces handle this for you. The hanging entities own no DOF. On a cell that touches a hanging entity, the rows of `cell_dofs` and of `CellValues` are the global functions as they are on that cell. The cell's own DOFs come first, in the order of its element, without the functions of the hanging entities. Then come the DOFs of the coarse functions that reach the cell through the hanging entities, in increasing order. As a result, the global functions are continuous (or have continuous normal or tangential components), and the assembly loop does not change.

Every conforming family works, with every order, in 2D, on surfaces and in 3D, and with any `max_level_difference`.

### 32.1 Refining and checking the colours

```cpp
// Refine cell 0 and the first triangle into 4 children each, then the child of cell 0 in the corner (0, 0)
fe::Index triangle = 0;
while (mesh.cell_shape(triangle) != fe::Shape::triangle) ++triangle;   // 3
const fe::Refinement<double, 2, 2> first = fe::refine(mesh, {0, triangle}, fe::Conformity::non_conforming);
const fe::Refinement<double, 2, 2> second = fe::refine(first.mesh, {0}, fe::Conformity::non_conforming);
const fe::Mesh<double, 2>& fine = second.mesh;
fine.num_cells();    // 14
fine.conforming();   // false: hanging edges
```

The refinement keeps the colours. Each child takes the colour of its parent cell. The pieces of a coloured edge keep its colour, and the new edges inside a cell get none. The names are kept. `parent` links each new cell to the cell it comes from, so the chain of `parent` vectors leads back to the mesh that was read:

```cpp
for (fe::Index c = 0; c < fine.num_cells(); ++c) {
  const fe::Index original = first.parent[static_cast<std::size_t>(second.parent[static_cast<std::size_t>(c)])];
  // fine.colors()[c] == mesh.colors()[original]: true for the 14 cells
}

// The colours of the boundary edges: boundary() makes a mesh of lines whose cells carry the colours of the edges
const fe::DerivedMesh<double, 1, 2> skin = fe::boundary(fine);
std::map<int, int> pieces;
std::map<int, double> lengths;
for (fe::Index c = 0; c < skin.mesh.num_cells(); ++c) {
  ++pieces[skin.mesh.colors()[static_cast<std::size_t>(c)]];
  lengths[skin.mesh.colors()[static_cast<std::size_t>(c)]] += skin.mesh.measure(c);
}
// bottom: 4 edges, length 1; right: 3 edges, length 1; top: 2 edges, length 1; left: 4 edges, length 1
// fine.colors(1): 41 edges, 28 without colour (the edges inside the square)
```

The loop over the facets of section 30.1 gives the same lengths on the refined mesh: it is the other way to check the colours of the facets.

### 32.2 Finding the hanging facets

From a fine side, `neighbours(c, f)` holds one cell, which does not share the facet (its facet has another global number). From the coarse side, it holds all the fine cells. `hanging_map(c, f)`, from a fine side, maps the reference coordinates of the facet (as `entity_map<Dim - 1>(f)` parametrizes it) into the reference coordinates of the coarse cell:

```cpp
int fine_sides = 0, coarse_sides = 0;
for (fe::Index c = 0; c < fine.num_cells(); ++c) {
  const fe::Span<fe::Index> sides = fine.cell_entities(c, 1);
  for (int f = 0; f < static_cast<int>(sides.size()); ++f) {
    const fe::Span<fe::CellEntity> across = fine.neighbours(c, f);
    if (across.size() > 1) ++coarse_sides;
    if (across.size() != 1 || sides[f] == fine.cell_entities(across[0].cell, 1)[across[0].entity]) continue;
    ++fine_sides;
    // The middle of the fine edge, seen from both cells, is the same physical point
    const fe::AffineMap<double, 2, 1> to_coarse = fine.hanging_map(c, f);
    const fe::AffineMap<double, 2, 1>& on_cell = fe::reference_element<double, 2>(fine.cell_shape(c)).entity_map<1>(f);
    const Eigen::Vector2d xi_fine = on_cell.origin + 0.5 * on_cell.jacobian.col(0);
    const Eigen::Vector2d xi_coarse = to_coarse.origin + 0.5 * to_coarse.jacobian.col(0);
    const fe::Matrix<double> x_fine = fine.map(c, xi_fine), x_coarse = fine.map(across[0].cell, xi_coarse);
    // x_fine == x_coarse; the first one: edge 3 of cell 1, coarse cell 4, at (0.25, 0.0625)
  }
}
// 12 fine sides of hanging edges, 6 coarse sides
```

### 32.3 A space and a mass matrix

```cpp
const fe::FunctionSpace<double, 2> p2(fine, fe::Family::Lagrange, 2);   // 54 DOFs
p2.cell_dofs(1);   // {1, 4, 2, 20, 21, 19, 46, 6, 26}: 7 own DOFs, then the coarse DOFs 6 and 26
```

Cell 1 lies along a hanging edge. Its hanging vertex and fine edge own no DOF. Instead, two coarse functions reach it: the function of the far vertex of the coarse edge (DOF 6) and the function of the coarse edge (DOF 26). The function of the near vertex is already one of its own. Here the cell keeps 9 rows, as many as its element has functions. In general the numbers differ, so always use `values.size()` and `values.dofs()`. In this mesh, 10 cells have coarse rows. They are found by comparing `cell_dofs(c)` with the `entity_dofs` of the cell's own vertices, edges and interior.

The mass matrix is assembled by the same loop as on any mesh:

```cpp
template <int Dim, int SpaceDim>
Eigen::SparseMatrix<double> mass_matrix(const fe::FunctionSpace<double, Dim, SpaceDim>& space) {
  const fe::Mesh<double, Dim, SpaceDim>& mesh = space.mesh();
  fe::CellValues<double, Dim, SpaceDim> values(space);
  std::vector<Eigen::Triplet<double>> entries;
  for (fe::Index c = 0; c < mesh.num_cells(); ++c) {
    values.reinit(c, fe::quadrature<double, Dim>(mesh.cell_shape(c), 2 * space.orders()[0]));
    const fe::MatrixView<double> B = values.bf().matrix();  // size() x num_points()
    const fe::Matrix<double> local = B * values.weights().asDiagonal() * B.transpose();
    const fe::Span<fe::Index> dofs = values.dofs();  // as many as rows of B, also along hanging facets
    for (int i = 0; i < values.size(); ++i)
      for (int j = 0; j < values.size(); ++j)
        entries.emplace_back(static_cast<int>(dofs[i]), static_cast<int>(dofs[j]), local(i, j));
  }
  Eigen::SparseMatrix<double> M(space.num_dofs(), space.num_dofs());
  M.setFromTriplets(entries.begin(), entries.end());
  return M;
}

const Eigen::SparseMatrix<double> M = mass_matrix(p2);   // 686 entries, symmetric
const fe::Vector<double> ones = fe::Vector<double>::Ones(p2.num_dofs());
const fe::Vector<double> u = fe::interpolate(p2, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> f) {
  f.row(0) = x.row(0) + x.row(1);
});
ones.dot(M * ones);   // 1: the area (the Lagrange functions sum to 1, also along the hanging edges)
u.dot(M * u);         // 1.16667 = 7/6, the integral of (x + y)^2
```

### 32.4 Continuity and the Poisson problem

The functions are continuous across the hanging edges. `reinit_across` from the fine sides shows it: a discrete function has the same values on both sides of every interior edge.

```cpp
const fe::Vector<double> smooth = fe::interpolate(p2, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> f) {
  f.row(0) = (3 * x.row(0)).array().sin() * x.row(1).array().exp();
});
fe::CellValues<double, 2> here(p2), there(p2);
const fe::QuadratureRule<double, 1>& line = fe::quadrature<double, 1>(fe::Shape::line, 5);
double largest = 0;
for (fe::Index c = 0; c < fine.num_cells(); ++c)
  for (int f = 0; f < static_cast<int>(fine.cell_entities(c, 1).size()); ++f) {
    if (fine.neighbours(c, f).size() != 1) continue;   // boundary, or the coarse side of a hanging edge
    here.reinit(c, f, line);
    there.reinit_across(c, f, line);
    for (int q = 0; q < here.num_points(); ++q) {
      double a = 0, b = 0;
      for (int i = 0; i < here.size(); ++i) a += smooth(here.dofs()[i]) * here.bf()[q](i, 0);
      for (int i = 0; i < there.size(); ++i) b += smooth(there.dofs()[i]) * there.bf()[q](i, 0);
      largest = std::max(largest, std::abs(a - b));
    }
  }
// largest = 0 (to rounding)
```

The solver of section 26 runs unchanged on the refined mesh: `solve_poisson(fine, 2)`. The error falls from 0.00340883 with 25 unknowns on the mesh that was read, to 0.00249407 with 54 unknowns.

### 32.5 In 3D

```cpp
// One hexahedron of the L-shaped volume refined into 8: its faces on the other hexahedra hang
const fe::Refinement<double, 3, 3> refined = fe::refine(volume, {0}, fe::Conformity::non_conforming);
const fe::Mesh<double, 3>& fine3 = refined.mesh;                            // 13 hexahedra
const fe::FunctionSpace<double, 3> q2(fine3, fe::Family::Lagrange, 2);      // 161 DOFs
const Eigen::SparseMatrix<double> M3 = mass_matrix(q2);                     // 1.M.1 = 0.75, the volume

// Its boundary is a closed surface with hanging edges: where a hanging face meets the boundary, the fine edges on the
// coarse edge hang. Its cells carry the colours of the faces.
const fe::DerivedMesh<double, 2, 3> surface = fe::boundary(fine3);    // 31 quadrangles
surface.mesh.conforming();                                            // false
// the cells of colour 5 (floor) still have a total area of 0.75

// The trace of Q2 on that surface is exact for a quadratic function
const fe::FunctionSpace<double, 2, 3> q2_surface(surface.mesh, fe::Family::Lagrange, 2);
const auto f3 = [](fe::PointsIn<double, 3> x, fe::MatrixOut<double> f) {
  f.row(0) = x.row(0).cwiseProduct(x.row(2)) + x.row(1).cwiseProduct(x.row(1));
};
const fe::Vector<double> traced = fe::trace_matrix(q2, q2_surface, surface) * fe::interpolate(q2, f3);
// traced equals fe::interpolate(q2_surface, f3)
```

**Limits.** The constructor throws for a hanging facet whose fine and coarse traces differ (orders per direction that the facets exchange), and for a hanging facet at a junction of surface cells. DG, DG_points and broken spaces need no special treatment, because their DOFs are not shared.

## 33. Threads and performance

**Threads.** A space is read-only after construction, so several threads can share it. Each thread needs its own `CellValues`, because a `CellValues` keeps buffers and the state of its last `reinit`. A parallel assembly splits the cells among the threads, and each thread collects its own entries:

```cpp
const fe::FunctionSpace<double, 2> p2(fine, fe::Family::Lagrange, 2);
constexpr int num_threads = 4;
std::vector<std::vector<Eigen::Triplet<double>>> parts(num_threads);  // the entries of each thread
std::vector<std::thread> threads;
for (int t = 0; t < num_threads; ++t)
  threads.emplace_back([&p2, &parts, t] {
    fe::CellValues<double, 2> values(p2);  // one work object per thread; the space is shared
    const fe::Mesh<double, 2>& cells = p2.mesh();
    for (fe::Index c = t; c < cells.num_cells(); c += num_threads) {  // every num_threads-th cell
      values.reinit(c, fe::quadrature<double, 2>(cells.cell_shape(c), 4));
      const fe::MatrixView<double> B = values.bf().matrix();
      const fe::Matrix<double> local = B * values.weights().asDiagonal() * B.transpose();
      for (int i = 0; i < values.size(); ++i)
        for (int j = 0; j < values.size(); ++j)
          parts[static_cast<std::size_t>(t)].emplace_back(static_cast<int>(values.dofs()[i]),
                                                          static_cast<int>(values.dofs()[j]), local(i, j));
    }
  });
for (std::thread& thread : threads) thread.join();
std::vector<Eigen::Triplet<double>> entries;
for (const auto& part : parts) entries.insert(entries.end(), part.begin(), part.end());
// the same matrix as one thread
```

The first `reinit` with a new rule on a shape computes the basis at its points and stores it in the space. The store is protected by a lock, so threads can do this at the same time.

**Performance.** The following points make the assembly fast:

- Use the rules of `fe::quadrature` with `reinit(cell, rule)`. The basis at their points is computed once per element and rule, and every later cell only multiplies it by its Jacobians. By contrast, `reinit(cell, xi)` and `reinit(cell, facet, eta)` evaluate the basis at each call.
- A `CellValues` computes a quantity the first time it is asked after a `reinit`, and only then. For example, a mass matrix never computes gradients.
- Reuse one `CellValues` for all the cells. Its buffers grow to the size of the largest cell, and then they stay.
- Build the local matrices with products of `p.matrix()` rather than with loops over the points. The products are 1.4 to 1.8 times faster in double, and up to 4 times faster in float.
- Most cells of Lagrange spaces have no sign change, no dense transform and no hanging facet. On such a cell, the rows are the functions of the element as they are, and nothing is copied or recombined.

## 34. Prisms and pyramids

Prisms and pyramids join tetrahedra and hexahedra in 3D meshes. A pyramid fits between the square face of a hexahedron and the triangular faces of tetrahedra, and a prism fits between a triangular face and a square one, so a mesh can go from hexahedra to tetrahedra without a hanging face. Every function of modules 0 to 3 accepts the two shapes, and this section gathers what is particular to them. Lagrange, DG and DG_points exist on both shapes. The vector families (RT, BDM, N1 and N2) do not exist there yet, and they throw.

### 34.1 Reference elements, quadrature and polynomials

The reference prism is the reference triangle times [0, 1], and the reference pyramid stands on the reference quadrangle, with its apex at (0,0,1). Section 4 gives their vertices and the numbering of their edges and faces. Their faces are triangles and quadrangles, so the orientations of section 5 apply to them without change.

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

A rule on the prism is the product of a rule on the triangle and of a Gauss rule along z. A rule on the pyramid is the collapsed product of two Gauss-Legendre rules on the base and of a Gauss-Jacobi rule along z, so it has no point at the apex. Both take one order only, and they are not symmetric.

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

### 34.2 Finite elements

The Lagrange prism of order p is P_p of the triangle times P_p of the line. Its triangle faces carry P_p and its quadrangle faces carry Q_p, with the equispaced points of the tetrahedra and of the hexahedra, so it is conforming with both.

The Lagrange pyramid of order p uses the space of Bergot, Cohen and Durufle (2010). This space contains P_p, it gives Q_p on the base and P_p on the triangles, and it has (p+1)(p+2)(2p+3)/6 functions. Its functions are rational: at order 1, the function of vertex 0 is (1 - x - z)(1 - y - z) / (1 - z), and that of the apex is z. At the apex, a function has a value but no derivative, so the derivatives there return their limit along the axis of the pyramid. The quadrature points never lie at the apex.

DG and DG_points use the space of Lagrange by default, and P_p with `PolynomialSpace::total_degree`. On both shapes, the points are the closed equispaced lattices (`standard` or `equispaced`, and also `equispaced_open` for DG_points), and there is one order only. The conversion mode is not available. The members of section 9 work as on the other shapes.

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

### 34.3 Meshes and files

A mesh takes prisms and pyramids with `add_cells`, like the other cells. Their nodes follow the vertices of section 4: the bottom triangle of a prism, then its top triangle, and the base of a pyramid, then its apex. The cells of higher orders have their other nodes in the order of the DOFs of their Lagrange element. The example below builds a small mesh with one cell of each shape. It is the unit cube, a prism against its face x = 1, a pyramid on its top face, and a tetrahedron on the top of the prism. Each pair of neighbours shares a whole face, so the mesh is conforming.

```cpp
fe::Mesh<double, 3> hybrid_mesh() {
  fe::PointMatrix<double, 3> nodes(3, 12);
  nodes << 0, 1, 1, 0, 0, 1, 1, 0, 2, 2, 0.5, 1.2,  // x
      0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0.5, 0.2,       // y
      0, 0, 0, 0, 1, 1, 1, 1, 0, 1, 1.5, 1.5;       // z
  fe::Mesh<double, 3> mesh(std::move(nodes));
  fe::IndexMatrix hexahedron(8, 1), prism(6, 1), pyramid(5, 1), tetrahedron(4, 1);
  hexahedron << 0, 1, 2, 3, 4, 5, 6, 7;
  prism << 1, 8, 2, 5, 9, 6;  // the bottom triangle, then the top one
  pyramid << 4, 5, 6, 7, 10;  // the base, then the apex
  tetrahedron << 5, 9, 6, 11;
  mesh.add_cells({fe::Family::Lagrange, fe::Shape::hexahedron, 1, {}}, hexahedron);
  mesh.add_cells({fe::Family::Lagrange, fe::Shape::prism, 1, {}}, prism);
  mesh.add_cells({fe::Family::Lagrange, fe::Shape::pyramid, 1, {}}, pyramid);
  mesh.add_cells({fe::Family::Lagrange, fe::Shape::tetrahedron, 1, {}}, tetrahedron);
  return mesh;
}
```

The functions of module 2 then work on such meshes, with the following particular cases:

- The topology reads the shape of each face from module 0, so the faces of a mixed mesh are triangles and quadrangles. The hybrid mesh has 24 edges and 17 faces, 14 of them on the boundary.
- `measure(cell)` is exact on prisms and on affine pyramids. The hybrid mesh has the volume 1.75, which is 1 for the cube, 0.5 for the prism, 1/6 for the pyramid and 1/12 for the tetrahedron.
- `quality(Quality::mean_ratio)` is the mean over the corner tetrahedra of a prism, and it throws for a pyramid (section 18).
- `extrude` turns triangles into prisms (section 22).
- `refine(mesh)` splits a prism into 8 prisms, and a pyramid into 6 pyramids and 4 tetrahedra (section 23). Local refinement throws for a mesh that has prisms or pyramids, so these meshes never have hanging facets.
- The files of section 21 store both shapes, except the pyramids of order 2 or more in VTK and VTU.

```cpp
const fe::Mesh<double, 3> hybrid = hybrid_mesh();   // 4 cells, 24 edges, 17 faces, volume 1.75
const fe::Mesh<double, 3> slab = fe::extrude<3>(square, Eigen::Vector3d(0, 0, 1), 2);
// the mesh of section 26 in 2 layers: 6 hexahedra and 4 prisms, volume 1
const fe::Mesh<double, 3> fine = fe::refine(hybrid).mesh;  // 8 + 8 + 10 + 8 = 34 cells, volume 1.75
fe::write_mesh(hybrid, "guide_hybrid.msh");               // Gmsh types 5, 6, 7 and 4
const fe::Mesh<double, 3> back = fe::read_mesh<double, 3>("guide_hybrid.msh");  // 4 cells again
```

### 34.4 Function spaces

A `FunctionSpace` on a mesh with prisms and pyramids works as on any other 3D mesh, for the families that exist on these shapes. A Lagrange space is continuous across every face that two cells share, whatever their shapes, because the elements of the four shapes have the same traces on their triangles and on their quadrangles. The serendipity family is Lagrange on tetrahedra, prisms and pyramids. From the order 2, the faces of a serendipity hexahedron have fewer DOFs than those of its Lagrange neighbours, and the space throws. A vector family throws as soon as the mesh has a prism or a pyramid.

The loops of section 29 do not change, because they take a rule on the shape of each cell. The loops over faces of section 30.2 do not change either, because they take a rule on the shape of each face: a triangle for the bottom and top faces of a prism and for the sides of a pyramid, and a quadrangle for the other faces. The example below assembles the mass matrix of Lagrange 2 with the function of section 32.3, computes the flux of (x, y, z) out of the hybrid mesh, which is 3 times its volume, and looks at a function of Lagrange 3 from both sides of each interior face.

```cpp
const fe::FunctionSpace<double, 3> p2(hybrid, fe::Family::Lagrange, 2);
p2.num_dofs();  // 45: 12 vertices, 24 edges, 8 quadrangle faces and the inside of the cube
const Eigen::SparseMatrix<double> M = mass_matrix(p2);
M.sum();        // 1.75: the volume

fe::CellValues<double, 3> values(p2);
double area = 0, flux = 0;
for (fe::Index cell = 0; cell < hybrid.num_cells(); ++cell) {
  const fe::ReferenceElement<double, 3>& reference = fe::reference_element<double, 3>(hybrid.cell_shape(cell));
  for (int f = 0; f < reference.num_entities(2); ++f) {
    if (hybrid.neighbours(cell, f).size() != 0) continue;  // an interior face
    values.reinit(cell, f, fe::quadrature<double, 2>(reference.entity_shape(2, f), 2));  // a triangle or quadrangle rule
    const auto w = values.weights();
    area += w.sum();
    for (int k = 0; k < values.num_points(); ++k) flux += w(k) * values.points().col(k).dot(values.normals().col(k));
  }
}
// area 9.33062, flux 5.25

const fe::FunctionSpace<double, 3> p3(hybrid, fe::Family::Lagrange, 3);
const fe::Vector<double> u = fe::interpolate(p3, [](fe::PointsIn<double, 3> y, fe::MatrixOut<double> f) {
  f.row(0) = (y.row(0) + 2 * y.row(1)).array().sin().matrix() + y.row(2).cwiseProduct(y.row(2));  // sin(x + 2y) + z^2
});
fe::CellValues<double, 3> here(p3), there(p3);
const auto trace = [&u](const fe::CellValues<double, 3>& side) {  // the values of u at the points of a side
  fe::Vector<double> local(side.size());
  for (int i = 0; i < side.size(); ++i) local(i) = u(side.dofs()[i]);
  return fe::Vector<double>(side.bf().matrix().transpose() * local);
};
double jump = 0;
for (fe::Index cell = 0; cell < hybrid.num_cells(); ++cell) {
  const fe::ReferenceElement<double, 3>& reference = fe::reference_element<double, 3>(hybrid.cell_shape(cell));
  for (int f = 0; f < reference.num_entities(2); ++f) {
    const fe::Span<fe::CellEntity> across = hybrid.neighbours(cell, f);
    if (across.size() != 1 || across[0].cell < cell) continue;  // each interior face once
    const fe::QuadratureRule<double, 2>& rule = fe::quadrature<double, 2>(reference.entity_shape(2, f), 4);
    here.reinit(cell, f, rule);
    there.reinit_across(cell, f, rule);  // the cell across, at the same points
    jump = std::max(jump, (trace(here) - trace(there)).cwiseAbs().maxCoeff());
  }
}
// 3 interior faces (cube and prism, cube and pyramid, prism and tetrahedron), largest jump 0

// fe::FunctionSpace<double, 3>(hybrid, fe::Family::RT, 0) throws:
// "fe: FunctionSpace: RT on the prism: vector families are not available on prisms and pyramids"
```

**Limits.** The vector families, the Gauss-Lobatto and Gauss points, the orders per direction and the conversion mode are not available on prisms and pyramids. A Lagrange space with Gauss-Lobatto points uses them on the hexahedra only, so it agrees with the equispaced points of the other cells up to the order 2 and throws beyond. Local refinement throws for these meshes, so they have no hanging facets.

## 35. Affine constraints

Module 4 (namespace `fe`, headers `fe/constraints/*.hpp`, CMake target `fe::constraints`, option `FE_ENABLE_CONSTRAINTS`) applies constraints to a linear system A X = B that you have assembled. The matrix A is square and need not be symmetric, and the columns of B are one or several right sides. Sections 35.1 to 35.6 use dense matrices (`fe::Matrix`), section 35.7 applies the same functions to sparse matrices, and sections 35.8 and 35.9 build the constraints of Dirichlet and periodic conditions from a function space. Section 35.10 shows complex matrices and constraints, for time-harmonic problems and Floquet-Bloch conditions. Section 35.11 applies the conditions to the fields of a product space (section 36), and adds the no-penetration condition and the periodic conditions that turn a vector field. The functions accept a `fe::Vector` wherever they accept a dense matrix, a vector being a matrix of one column.

### 35.1 What a constraint is

A constraint fixes one unknown x_i as a combination of other unknowns plus a value: x_i = sum_k c_ik x_k + g_i. The unknowns x_k on the right are the masters of x_i. A Dirichlet condition is a constraint without masters (x_i = g_i). A periodic condition ties an unknown to its partner on the other side (x_i = x_k). Any linear relation between unknowns, such as x_i = (x_j + x_k) / 2, also takes this form.

Once the constraints are complete, every master is a free unknown, that is an unknown without constraint. Writing x_r for the free unknowns in increasing order, the constraints read x = C x_r + g. The matrix C is the identity on the rows of the free unknowns and holds the coefficients c_ik on the rows of the constrained ones, and g is zero on the free rows. Both methods of sections 35.3 and 35.4 are built on this relation, so they give the same solution.

Hanging nodes need no constraint here: the spaces of module 3 are already conforming on meshes with hanging facets (section 32). Neumann and Robin conditions are not constraints either, but terms of the right side and of the matrix (section 26).

### 35.2 Building the constraints

The class `fe::AffineConstraints<T>`, declared in `fe/constraints/affine_constraints.hpp`, holds the constraints of a system with a given number of unknowns. You add constraints with `constrain`, in any order, and then you call `close` before using them.

```cpp
fe::AffineConstraints<double> constraints(6);  // a system of 6 unknowns, x_0 to x_5, all free
constraints.constrain(5, 2.0);                 // x_5 = 2
constraints.constrain(1, {{3, 1.0}}, 0.5);     // x_1 = x_3 + 0.5
constraints.constrain(3, {{4, 2.0}});          // x_3 = 2 x_4, so x_1 depends on x_4 through x_3
constraints.constrain(5, -1.0);                // replaces x_5 = 2: the last constraint on an unknown wins
constraints.close();                           // x_1 = 2 x_4 + 0.5; the free unknowns are numbered

constraints.num_dofs();         // 6
constraints.num_constrained();  // 3: x_1, x_3 and x_5
constraints.is_constrained(3);  // true
constraints.free_dofs();        // {0, 2, 4}: unknown r of a reduced system is free_dofs()[r]

// Every unknown from the free ones, x = C x_r + g, here with x_r = (1, 1, 1)
const fe::Vector<double> x = fe::expand(constraints, fe::Vector<double>::Ones(3));  // 1, 2.5, 1, 2, 1, -1
// The other way, a full vector restricted to the free unknowns with Eigen's indexing
const fe::Vector<double> xr = x(constraints.free_dofs());                           // 1, 1, 1
```

The first version of `constrain(dof, value)` sets x_dof = value, the value being 0 by default. The second version, `constrain(dof, terms, value)`, sets x_dof = sum of c * x_k over the terms (k, c), plus the value. A master may appear several times in the terms, in which case its coefficients are summed, and it may itself be constrained. When the same unknown is constrained twice, the last constraint replaces the first. This is how you decide which condition applies at a corner shared by two sides with different conditions: the condition you add last wins. Use `is_constrained` to find out whether an earlier call has already reached an unknown.

The function `close` makes the constraints usable. It replaces each master that is itself constrained by its own constraint, recursively: above, x_1 = x_3 + 0.5 becomes x_1 = 2 x_4 + 0.5. It also merges the repeated masters, drops the coefficients that become zero, and numbers the free unknowns, which `free_dofs` then returns in increasing order. Its cost grows with the number of unknowns and with the number of terms of the resolved constraints, which is close to the number of terms you gave unless long chains of constraints with several masters each multiply them. The functions that apply constraints to a system throw if the constraints are not closed.

Adding a constraint after `close` reopens the object, and `close` must be called again. The constraints are kept as you gave them, so a later change of one of them reaches every constraint that depends on it:

```cpp
constraints.constrain(3, 4.0);  // x_3 = 4 now
constraints.closed();           // false
constraints.close();            // x_1 = x_3 + 0.5 = 4.5
```

Constraints that depend on each other in a cycle cannot be resolved, so `close` throws and leaves the object open:

```cpp
fe::AffineConstraints<double> cycle(3);
cycle.constrain(0, {{1, 1.0}});
cycle.constrain(1, {{0, 1.0}});
cycle.close();
// throws "fe: AffineConstraints::close: the constraints of the unknowns 0 -> 1 -> 0 depend on each other in a cycle"
```

The class throws `std::invalid_argument` for a negative number of unknowns, for an unknown or a master out of range, and for an unknown that is one of its own masters. It knows nothing about meshes or spaces: a constraint is a relation between numbered unknowns. An `AffineConstraints` object can be moved but not copied, and once it is closed its const functions can be called from several threads at once.

### 35.3 Solving by reduction

The functions of `fe/constraints/linear_system.hpp` apply closed constraints to a system. The first method, the reduction, builds the system of the free unknowns. It has three functions:

- `reduce(constraints, A)` returns C^T A C, the matrix of the free unknowns.
- `reduce_rhs(constraints, A, B)` returns C^T (B - A g), the right sides of the free unknowns. The term A g moves the known values to the right side. The matrix A is the original one, and it is read only when some value g_i is not zero.
- `expand(constraints, Xr)` returns C Xr + g, every unknown from the free ones. This is the full solution, which you can write to a file or pass to the functions of module 3.

The matrix A and the right sides B are left unchanged. Multiplying by C^T on the left adds the equation of each constrained unknown to the equations of its masters, which is what the variational form requires, whether A is symmetric or not. For a Dirichlet condition, which has no master, it simply drops the equation of the constrained unknown. With complex scalars, C^T becomes the conjugate transpose C^H in this section and the following ones, as section 35.10 explains. For real scalars the two are the same.

The example solves -u'' = f on [0, 1] by finite differences on 5 nodes, with u(0) = 1 and u(1) = 3, for two right sides at once:

```cpp
const double h = 0.25;
fe::Matrix<double> A = fe::Matrix<double>::Zero(5, 5);  // every row is (-1, 2, -1) / h^2, the end rows included
for (int i = 0; i < 5; ++i) {
  A(i, i) = 2 / (h * h);
  if (i > 0) A(i, i - 1) = -1 / (h * h);
  if (i < 4) A(i, i + 1) = -1 / (h * h);
}
fe::Matrix<double> B(5, 2);  // two right sides: f = 0 and f = 1
B.col(0).setZero();
B.col(1).setOnes();
fe::AffineConstraints<double> ends(5);
ends.constrain(0, 1.0);  // u(0) = 1
ends.constrain(4, 3.0);  // u(1) = 3
ends.close();

const fe::Matrix<double> Ar = fe::reduce(ends, A);        // 3 x 3, the unknowns x_1, x_2 and x_3
const fe::Matrix<double> Br = fe::reduce_rhs(ends, A, B);  // 3 x 2
const fe::Matrix<double> X = fe::expand(ends, Ar.partialPivLu().solve(Br));  // 5 x 2, every unknown
// Ar.row(1) = (-16, 32, -16)
// Br.col(0) = (16, 0, 48) and Br.col(1) = (17, 1, 49): the values of u(0) and u(1) moved to the right side
// X.col(0) = (1, 1.5, 2, 2.5, 3): the straight line through the two values
// X.col(1) = (1, 1.59375, 2.125, 2.59375, 3): f = 1 adds x (1 - x) / 2
```

`reduce_rhs` and `expand` also have versions that write into storage you provide, `reduce_rhs(constraints, A, B, Br)` and `expand(constraints, Xr, X)`. The output must have the right size (num_free x k and num_dofs x k), and it must not overlap the input. A block of a larger matrix is accepted.

The reduced system is smaller, and no artificial value enters it, so its conditioning and its eigenvalues are those of the problem. When A is symmetric, C^T A C is symmetric too, and it is positive definite when A is positive definite. Its rows and columns are numbered like the free unknowns, so `free_dofs` gives the unknown behind each of them.

### 35.4 Solving by elimination

The second method keeps the size and the numbering of the system, and modifies A and B in place:

- `eliminate(constraints, A, B)` changes A and B as follows. On the rows and columns of the free unknowns, A becomes C^T A C and B becomes C^T (B - A g), as in the reduction. The row and the column of each constrained unknown i become zero, except the diagonal entry, which keeps its value d_i = A_ii, and B_i becomes d_i g_i. Where A_ii is zero, d_i is the mean of the absolute values of the non-zero diagonal entries of A, or 1 if there are none. B may have any number of columns, none included.
- `distribute(constraints, X)` sets x_i = sum_k c_ik x_k + g_i for every constrained unknown, in each column of X. After the solve of an eliminated system, each constrained unknown holds its value g_i, and `distribute` adds the contribution of its masters. It changes nothing for constraints without masters, such as Dirichlet conditions, but calling it always is harmless.

```cpp
fe::Matrix<double> A2 = A, B2 = B;  // copies here, to compare with the reduction; eliminate works in place
fe::eliminate(ends, A2, B2);
// A2.row(0) = (32, 0, 0, 0, 0) and A2.col(0) = (32, 0, 0, 0, 0): the diagonal entry A_00 = 32 is kept
// A2.row(1) = (0, 32, -16, 0, 0)
// B2.col(0) = (32, 16, 0, 48, 96): d_i g_i on the constrained rows, B - A g on the free ones
fe::Matrix<double> Y = A2.partialPivLu().solve(B2);
fe::distribute(ends, Y);  // nothing to add for these constraints, which have no master
// Y.col(1) = (1, 1.59375, 2.125, 2.59375, 3), as with the reduction
```

The rows and the columns of the constrained unknowns are both cleared, even when A is not symmetric. The known values therefore move to the right side, and the free unknowns do not depend on the value d_i put on the diagonal. When A is symmetric, the eliminated matrix is symmetric too, and it is positive definite when A is positive definite.

### 35.5 Choosing a method

Both methods give the same solution, so the choice depends on what you need around the solve:

- The reduction gives a smaller system without any artificial diagonal value. It is the method to use for eigenvalue problems: with the elimination, each constrained unknown would add a spurious eigenvalue d_i(A) / d_i(M) to the problem A x = lambda M x. It leaves A unchanged, so new right sides can be reduced later with `reduce_rhs`, for example at each step of a time loop with a fixed matrix. It costs a new matrix and a change of numbering, which `expand` undoes.
- The elimination keeps the numbering of the unknowns, so the solution needs no expansion and the preallocated storage of the system is reused. It does not allocate a second matrix. The right sides must be given in the same call as the matrix, because the original columns of A are needed to move the known values to the right side.

The example below has a constraint with a master and a matrix that is not symmetric. It solves -u'' + 4 u' + u = cos(2 pi x) on [0, 1] with a periodic condition, by P1 elements of size 0.25 with a lumped mass:

```cpp
// A and b assembled element by element on the nodes 0 to 4 (see the example program); the convection term makes A
// non-symmetric. The periodic condition ties x_4 to x_0.
fe::AffineConstraints<double> periodic(5);
periodic.constrain(4, {{0, 1.0}});  // x_4 = x_0
periodic.close();

// By reduction: 4 unknowns, x_0 to x_3; the equation of x_4 is added to that of x_0.
const fe::Vector<double> x =
    fe::expand(periodic, fe::reduce(periodic, A).partialPivLu().solve(fe::reduce_rhs(periodic, A, b)));
// By elimination: after the solve, y_4 is still 0, its value g; distribute sets it to y_0.
fe::eliminate(periodic, A, b);
fe::Vector<double> y = A.partialPivLu().solve(b);
fe::distribute(periodic, y);
// x = (0.0245353, 0.0118959, -0.0245353, -0.0118959, 0.0245353), and y is the same up to rounding
```

The solution has the form (a, b, -a, -b, a), and the equations of the nodes 0 and 1 give 8.25 a + 4 b = 0.25 and 8.25 b = 4 a, which the program checks. Without the convection term, b would be zero: the term 4 u' moves the peak of the solution towards increasing x, the direction of the flow.

### 35.6 A Poisson problem

The last example combines the constraints with a function space of module 3. It solves -laplacian(u) = 0 on the unit square, cut into 2 x 2 quadrangles, with Q2 elements and u = x^2 - y^2 + 1 on the boundary. The exact solution is in the space, so the discrete solution is exact. The stiffness matrix is assembled densely, as in section 26, and the Dirichlet condition is built from `interpolate_boundary` and `boundary_dofs` (section 31):

```cpp
const fe::FunctionSpace<double, 2> space(mesh, fe::Family::Lagrange, 2);  // mesh: the 2 x 2 quadrangles
const fe::Index n = space.num_dofs();                                     // 25
const auto exact = [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> u) {
  u.row(0) = (x.row(0).array().square() - x.row(1).array().square() + 1).matrix();
};
fe::Matrix<double> A = assemble_stiffness(space);  // n x n, dense: the cell loop of section 26
const fe::Vector<double> b = fe::Vector<double>::Zero(n);

// The boundary DOFs take the values of the interpolant of u.
fe::Vector<double> g = fe::Vector<double>::Zero(n);
fe::interpolate_boundary(space, exact, g);  // writes the boundary entries of g only
fe::AffineConstraints<double> dirichlet(n);
for (const fe::Index dof : space.boundary_dofs()) dirichlet.constrain(dof, g(dof));
dirichlet.close();  // 16 constrained DOFs, 9 free

// The reduced matrix is symmetric positive definite, so a Cholesky factorization solves the system.
const fe::Matrix<double> Ar = fe::reduce(dirichlet, A);
const fe::Vector<double> u = fe::expand(dirichlet, Ar.llt().solve(fe::reduce_rhs(dirichlet, A, b)));
// u equals fe::interpolate(space, exact) up to rounding (largest difference below 1e-12)
```

The loop over `boundary_dofs` works for every family: for H(div) and H(curl) spaces, `interpolate_boundary` gives the normal and tangential DOFs of the boundary, and the same loop constrains them. Section 35.8 replaces the loop with one call of `constrain_trace`, which also takes the flux of an H(div) space as a scalar.

### 35.7 Sparse matrices

The functions of sections 35.3 and 35.4 also accept a sparse matrix A, in three formats, while the right sides and the solutions stay dense:

- An `Eigen::SparseMatrix`, in either storage order: column-major (Eigen's default) or row-major.
- An `Eigen::Map` of a `SparseMatrix` over arrays that you hold yourself, in the CSR format (row-major) or the CSC format (column-major), such as the arrays of another solver library.
- A `std::vector` of `Eigen::Triplet`, the form in which an assembly collects its entries before building the matrix.

`reduce` returns C^T A C in the format it receives. For a `SparseMatrix` or a map, the result is a `SparseMatrix` with the same storage order and index type, whose `outerIndexPtr()`, `innerIndexPtr()` and `valuePtr()` are CSR or CSC arrays again. For triplets, the result is a vector of triplets in the numbering of the free unknowns. `reduce_rhs` accepts A in any of the formats. `expand` and `distribute` only work on the dense solutions, so they are the same as before.

`eliminate` changes A in place, in a way that depends on the format:

- For a `SparseMatrix`, the pattern is kept, and the cleared entries stay in it as explicit zeros. A constraint with masters moves the entries of its row and of its column to the rows and columns of its masters, and the pattern may lack some of these positions. Every constrained unknown also needs its diagonal entry. The function inserts the entries that the pattern lacks, as zeros, before it moves the values, and then compresses the matrix.
- For a map, only the values change, because the arrays belong to you. If the pattern lacks an entry that the constraints need, the function throws `std::invalid_argument`, naming the entry, before it changes A or B. Dirichlet conditions only need the diagonal entries, which the matrices of finite elements always have.
- For triplets, the triplets of the constrained rows and columns are removed. The values moved to the masters are appended, followed by one diagonal triplet per constrained unknown. The triplets of the free rows and columns keep their values and their order.

Every format accepts repeated entries at the same position, and the entry is their sum, as with Eigen's `setFromTriplets`. In a map, the inner indices of a row (CSR) or of a column (CSC) may also come in any order, so you never have to merge the entries before applying constraints. If a solver needs merged entries, `fe::merge_duplicates(entries)` sorts a vector of triplets by row and column and merges the triplets of the same position. `fe::merge_duplicates(map)` does the same on compressed arrays, sorting the inner indices of each row or column, and returns the new number of entries, which a map built afterwards must use. Both sum the repeated entries by default, and both accept an operator op(earlier, later) to merge them differently.

The example solves -laplacian(u) = 2 on the unit square cut into 4 x 4 quadrangles, with Q2 elements, u = 0 on the sides y = 0 and y = 1, and u periodic in x. The exact solution y (1 - y) is in the space and satisfies both conditions, so the discrete solution is exact. The constraints come from the points of the DOFs (`dof_points`, section 31):

```cpp
// entries: the cell stiffness matrices as triplets, as in section 26; b: the integrals of 2 v.
const fe::PointMatrix<double, 2> points = space.dof_points();
const auto near = [](double a, double b) { return std::abs(a - b) < 1e-12; };
fe::AffineConstraints<double> constraints(n);  // n = 81 DOFs
for (fe::Index j = 0; j < n; ++j) {            // x_j = x_k for j on the side x = 1, k on x = 0 at the same height
  if (!near(points(0, j), 1)) continue;
  for (fe::Index k = 0; k < n; ++k)
    if (near(points(0, k), 0) && near(points(1, k), points(1, j))) constraints.constrain(j, {{k, 1.0}});
}
for (fe::Index j = 0; j < n; ++j)  // u = 0 on y = 0 and y = 1, added last so that it wins at the corners
  if (near(points(1, j), 0) || near(points(1, j), 1)) constraints.constrain(j, 0.0);
constraints.close();  // 25 constrained: 7 periodic lines (the corners went to the walls) and 18 Dirichlet lines

// 1. Reduction of an Eigen::SparseMatrix, solved by a sparse Cholesky factorization.
Eigen::SparseMatrix<double> A(n, n);
A.setFromTriplets(entries.begin(), entries.end());                  // 1296 triplets summed into 1089 entries
const Eigen::SparseMatrix<double> Ar = fe::reduce(constraints, A);  // 56 x 56, 736 entries
const Eigen::SimplicialLLT<Eigen::SparseMatrix<double>> llt(Ar);
const fe::Vector<double> u = fe::expand(constraints, llt.solve(fe::reduce_rhs(constraints, A, b)));

// 2. Elimination of the triplets, before the matrix is built.
std::vector<Eigen::Triplet<double>> eliminated = entries;
fe::Vector<double> b2 = b;
fe::eliminate(constraints, eliminated, b2);  // 961 triplets, the last 25 on the diagonal
Eigen::SparseMatrix<double> A2(n, n);
A2.setFromTriplets(eliminated.begin(), eliminated.end());
fe::Vector<double> u2 = Eigen::SimplicialLLT<Eigen::SparseMatrix<double>>(A2).solve(b2);
fe::distribute(constraints, u2);

// 3. CSR arrays held by another library (outer, inner, stored), seen through an Eigen::Map.
Eigen::Map<Eigen::SparseMatrix<double, Eigen::RowMajor>> map(n, n, nnz, outer.data(), inner.data(), stored.data());
fe::eliminate(constraints, map, b3);
// throws "fe: eliminate: the pattern of A has no entry (3, 7), to which the constraint of unknown 9 moves a value;
//         use an Eigen::SparseMatrix, whose pattern can grow, or the reduction", and changes neither map nor b3
fe::eliminate(walls, map, b3);  // walls: the condition on y = 0 and y = 1 alone, which needs only the diagonal

// 4. The elimination of the SparseMatrix inserts the entries that its pattern lacks.
fe::eliminate(constraints, A, b4);  // 1089 entries before, 1181 after
// u, u2 and the solution of step 4 are y (1 - y) at the DOFs, up to rounding (largest error below 1e-12)

// Repeated entries merged, for a solver that needs it.
std::vector<Eigen::Triplet<double>> merged = entries;
fe::merge_duplicates(merged);  // 1089 triplets, one per entry of A, sorted by row and column
```

The periodic lines move the entries of the DOFs of the side x = 1 to their partners on the side x = 0. These partners then get couplings with the neighbours of the DOFs of x = 1, which lie on the other side of the square, and the matrix of the mesh has no such entries. The map cannot hold them, so it throws, while the reduction and the `SparseMatrix` version handle them. When the pattern of your arrays cannot grow and the constraints have masters, use the reduction, or build the eliminated system from triplets as in step 2. Section 35.9 builds the same constraints with two calls, `constrain_periodic` and `constrain_trace`, instead of the loops over the points.

### 35.8 Constraints from a function space

The header `fe/constraints/space_constraints.hpp` builds the constraints of a Dirichlet condition from a function space of module 3. The call `fe::constrain_trace(constraints, space, f, colors, first)` constrains the DOFs of the trace of a function on the facets of the given colours, which are the DOFs of `space.boundary_dofs(colors)` (section 31), and gives each of them its value for the function f. Without colours, it takes every boundary facet. With colours, it takes every facet of these colours, on the boundary or inside the mesh, so a condition on an interior wall is the same call. The trace depends on the family of the space:

- For the H1 families (Lagrange and Serendipity), the trace is the value of the function. The callable f is the batch callable of `interpolate` (section 31.1): it receives SpaceDim x m physical points and writes value_size() x m values. The constraints then hold the DOFs that `interpolate_boundary` gives.
- For the H(curl) families, the trace is the tangential component. The callable writes the vector field, SpaceDim x m values, and the DOFs read its tangential components.
- For the H(div) families, the trace is the normal flux, and the callable writes the scalar flux g = sigma . n, one value per point (1 x m), as the essential condition sigma . n = g of a mixed formulation states it. The normal n is the unit normal pointing out of the domain, and on a surface it is the conormal pointing out of the surface, in the tangent plane of the cell. The DOFs of the selected facets then hold g: moments of g on the facets for RT and BDM, and values of g at points for RT_points and BDM_points. The normals are those of the cells of the mesh, so on a curved mesh g is the flux through the facets of the mesh, without the error that a vector field given with the exact normals would make on the normals of the mesh.

The DG families have no trace, because their boundary conditions are weak terms of the forms, so `constrain_trace` throws `std::invalid_argument` for DG and DG_points. The homogeneous version, `fe::constrain_trace(constraints, space, colors, first)`, sets the same DOFs to zero. On an interior facet, the direction of the normal of a flux is not defined, because the mesh does not record which side of an interior facet is its front. A flux function on an interior facet of an H(div) space therefore throws `std::invalid_argument`, before anything is constrained, while the homogeneous version is accepted there, since a zero flux has no direction.

The argument `first`, zero by default, places the space in a system of several blocks: DOF j of the space is unknown first + j. The function throws if the block does not fit in the unknowns of the constraints. It warns through `fe::warn` (section 13) for a colour that no facet has, which is usually a typing error, and it constrains the facets of the other colours. Several conditions are several calls. A DOF reached by two calls, such as a corner shared by two sides, takes the value of the last call, as with `constrain`. The callable receives points only, not their facets, so a flux that depends on the side, such as the normal component of a given field, needs one call per side.

The Poisson problem of section 35.6 needs a single call:

```cpp
fe::AffineConstraints<double> dirichlet(space.num_dofs());
fe::constrain_trace(dirichlet, space, exact);  // every boundary facet: the 16 DOFs of section 35.6, with the same values
dirichlet.close();
```

The second example solves a mixed Poisson problem, sigma = -grad u and div sigma = f, on the unit square cut into k x k quadrangles. The exact solution is u = exp(x + y / 2), so sigma = -(u, u / 2) and f = -1.25 u. The sides have the colours 1 (y = 0), 2 (x = 1), 3 (y = 1) and 4 (x = 0), as a mesh file would give them. In the mixed form, the value of u is a natural condition, which adds -<u, tau . n> to the right side on the sides 2 and 4, while the flux sigma . n is an essential condition, which constrains the DOFs of sigma on the sides 1 and 3. The system [M -B^T; B 0] is not symmetric, so a sparse LU factorization solves it:

```cpp
const fe::FunctionSpace<double, 2> rt(mesh, fe::Family::RT, 1);  // sigma
fe::SpaceOptions piola;
piola.l2_piola = true;
const fe::FunctionSpace<double, 2> dg(mesh, fe::Family::DG, 1, piola);  // u: the divergence space of RT_1
const fe::Index n_rt = rt.num_dofs(), n = n_rt + dg.num_dofs();      // sigma from unknown 0, u from n_rt
const auto exact = [](double x, double y) { return std::exp(x + y / 2); };
// A: [M -B^T; B 0] as an Eigen::SparseMatrix, and b, assembled by the cell and edge loops of section 26.

fe::AffineConstraints<double> constraints(n);
// The flux of sigma = -(u, u / 2) out of y = 0, where n = (0, -1), is u / 2; out of y = 1 it is -u / 2.
fe::constrain_trace(
    constraints, rt,
    [&](fe::PointsIn<double, 2> x, fe::MatrixOut<double> g) {  // x: 2 x m points, g: 1 x m fluxes
      for (fe::Index q = 0; q < x.cols(); ++q) g(0, q) = exact(x(0, q), x(1, q)) / 2;
    },
    {1});
fe::constrain_trace(
    constraints, rt,
    [&](fe::PointsIn<double, 2> x, fe::MatrixOut<double> g) {
      for (fe::Index q = 0; q < x.cols(); ++q) g(0, q) = -exact(x(0, q), x(1, q)) / 2;
    },
    {3});
constraints.close();  // k = 8: 800 DOFs, 32 constrained (two per edge of the sides 1 and 3)

const Eigen::SparseMatrix<double> Ar = fe::reduce(constraints, A);  // not symmetric
Eigen::SparseLU<Eigen::SparseMatrix<double>> lu(Ar);
const fe::Vector<double> free = lu.solve(fe::reduce_rhs(constraints, A, b));
const fe::Vector<double> solution = fe::expand(constraints, free);  // sigma_h: head(n_rt), u_h: tail(n - n_rt)
```

The errors in L2 decrease at order 2, the order of RT_1 x DG_1. With k = 8, the error of sigma is 7.62e-4 and the error of u is 1.40e-3. With k = 16, they are 1.91e-4 and 3.51e-4.

The third example is the RWG basis of an integral equation on an open plate, cut into 18 triangles. No current leaves the plate, so the normal component of the current vanishes on its free edges, and the homogeneous version constrains them:

```cpp
// plate: an open surface (fe::Mesh<double, 2, 3>), 16 nodes and 18 triangles, consistently oriented
const fe::FunctionSpace<double, 2, 3> rwg(plate, fe::Family::RT, 0);  // one DOF per edge: 33, free edges included
fe::AffineConstraints<double> no_leak(rwg.num_dofs());
fe::constrain_trace(no_leak, rwg);  // homogeneous, on every boundary edge: the 12 free edges
no_leak.close();
const fe::Matrix<double> Zr = fe::reduce(no_leak, Z);  // 21 x 21: the classical RWG matrix, interior edges only
```

The last example shows the error of a flux on interior facets and the warning of an unknown colour, on the unit square cut into 2 x 2 quadrangles with the colours above and RT_0. The interior edges have no colour, so the colour `fe::no_color` selects them:

```cpp
const auto flux = [](fe::PointsIn<double, 2>, fe::MatrixOut<double> g) { g.setConstant(1); };
fe::constrain_trace(constraints, rt, flux, {fe::no_color});
// throws "fe: constrain_trace: the facet 1 (colour -1) is inside the mesh, where the direction of the normal of a
//         flux is not defined", and constrains nothing
fe::constrain_trace(constraints, rt, {fe::no_color});  // a zero flux has no direction: the 4 interior edges
fe::constrain_trace(constraints, rt, flux, {2, 7});
// warns "constrain_trace: no facet has the colour 7" and constrains the 2 edges of the side x = 1
```

### 35.9 Periodic conditions

The call `fe::constrain_periodic(constraints, space, colors, target_colors, transform, factor, first)` ties each DOF of the facets of `colors` to its partner on the facets of `target_colors`. For each DOF j of `space.boundary_dofs(colors)`, the partner k is the DOF of `space.boundary_dofs(target_colors)` whose point (`dof_points`, section 31) is the image of the point of j by the transform, and the function sets x_{first + j} = factor x_{first + k}. The DOFs of the colours are therefore the constrained ones, and their partners stay free. The transform is a batch callable, like the functions of `interpolate` (section 31.1): `transform(x, y)` receives SpaceDim x m physical points in x and writes their images into y, which has the same size. A translation, a rotation or any other map of one side onto the other can be used, and the factor -1, which is 1 by default, gives an antiperiodic condition. The argument `first` places the space in a system of several blocks, as for `constrain_trace`.

The partners are found from the points of the DOFs, so the function accepts the scalar point families only, Lagrange and Serendipity, whose DOFs are values at points. It throws `std::invalid_argument` for the other families. Two points match when their distance is below sqrt(epsilon) times the diagonal of the bounding box of the mesh, which is about 1.5e-8 times the size of the mesh in double precision and 3.5e-4 times its size in float.

The pairing must be one to one. The function throws `std::invalid_argument`, before it constrains anything, in four cases. The first case is a DOF without a partner, and the message gives the distance to the nearest DOF of the target colours. The second case is a DOF with several partners, which happens with a broken space, whose cells have their own DOFs at the same point. The third case is two DOFs with the same partner. The last case is a difference between the numbers of DOFs of the colours and of the target colours. The last two cases arise when the two sides are meshed differently, for example when hanging facets lie on one side only. The function also warns through `fe::warn` for a colour that no facet has, and it then ties the DOFs of the other colours.

A DOF that is its own image, such as the centre of a rotation when it lies on the boundary, gives the line x_j = factor x_j. With the factor 1, this line says nothing, so the DOF stays free. With any other factor, it means x_j = 0, so the DOF is set to zero.

Several conditions are several calls, and a DOF reached by two calls takes the line of the last one, as with `constrain`. A doubly periodic condition is therefore two calls, and `close` (section 35.2) ties the corners together through the chains of constraints. A Dirichlet condition on other sides is added after the periodic condition, so that it wins at the corners that they share.

The first example builds the constraints of section 35.7 in two calls. The sides of the unit square have the colours of section 35.8, 1 (y = 0), 2 (x = 1), 3 (y = 1) and 4 (x = 0), and the transform takes the side x = 1 onto the side x = 0:

```cpp
void shift_x(fe::PointsIn<double, 2> x, fe::MatrixOut<double> y) {  // (x, y) -> (x - 1, y)
  y = x;
  y.row(0).array() -= 1;
}

fe::AffineConstraints<double> constraints(space.num_dofs());   // Q2 on 4 x 4 quadrangles: 81 DOFs
fe::constrain_periodic(constraints, space, {2}, {4}, shift_x);  // each DOF of x = 1 tied to its partner on x = 0
fe::constrain_trace(constraints, space, {1, 3});                // u = 0 on y = 0 and y = 1, last to win at the corners
constraints.close();  // 25 constrained: the same constraints as the loop of section 35.7
```

The second example solves -laplacian(u) + u = f on the unit square, with Q2 elements and u periodic in x and in y. The exact solution is u = cos(2 pi (x + y)), so f = (8 pi^2 + 1) u. The matrix and the load are assembled as triplets, as in section 35.7, and the reduced matrix is symmetric positive definite:

```cpp
void shift_y(fe::PointsIn<double, 2> x, fe::MatrixOut<double> y) {  // (x, y) -> (x, y - 1)
  y = x;
  y.row(1).array() -= 1;
}

fe::AffineConstraints<double> periodic(space.num_dofs());
fe::constrain_periodic(periodic, space, {2}, {4}, shift_x);  // x = 1 onto x = 0
fe::constrain_periodic(periodic, space, {3}, {1}, shift_y);  // y = 1 onto y = 0
periodic.close();  // k = 8: 289 DOFs, 33 constrained, and the 256 free DOFs are those of a torus
const Eigen::SparseMatrix<double> Ar = fe::reduce(periodic, A);
const Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt(Ar);
const fe::Vector<double> u = fe::expand(periodic, ldlt.solve(fe::reduce_rhs(periodic, A, b)));
```

The corner (1, 1) is a DOF of the colours in both calls, so the line of the second call, which ties it to (1, 0), replaces that of the first. The first call ties (1, 0) to (0, 0), and the second call ties (0, 1) to (0, 0). After `close`, the four corners therefore depend on the corner (0, 0), which is free. The error in L2 decreases at order 3, the order of Q2. With k = 8, the space has 289 DOFs, 33 of them constrained, and the error is 2.73e-3. With k = 16, the space has 1089 DOFs, 65 of them constrained, and the error is 3.47e-4.

The third example is the sector of a domain with a fourfold symmetry, such as the cross-section of a motor. The unit square stands for the quarter x >= 0, y >= 0 of the square [-1, 1] x [-1, 1], and the quarter turn about the origin takes its side y = 0 onto its side x = 0. The corner (0, 0) is the centre of the turn, so its DOF is its own image:

```cpp
const auto quarter_turn = [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> y) {  // (x, y) -> (-y, x)
  y.row(0) = -x.row(1);
  y.row(1) = x.row(0);
};
fe::constrain_periodic(sector, space, {1}, {4}, quarter_turn);      // Q2 on 2 x 2 quadrangles: 5 DOFs on each side
// 4 constrained: the DOF of the centre stays free
fe::constrain_periodic(anti, space, {1}, {4}, quarter_turn, -1.0);  // antiperiodic
// 5 constrained: the DOF of the centre is set to zero
```

The last example shows two errors. A transform given the wrong way, from the target colours to the colours, finds no partner, and a space of another family is refused:

```cpp
const auto wrong_way = [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> y) {  // (x, y) -> (x + 1, y)
  y = x;
  y.row(0).array() += 1;
};
fe::constrain_periodic(constraints, space, {2}, {4}, wrong_way);
// throws "fe: constrain_periodic: DOF 4 at (1, 0) has no partner: no DOF of the target colours lies at its image
//         (2, 0); the nearest is at distance 2", and constrains nothing
fe::constrain_periodic(constraints, rt, {2}, {4}, shift_x);  // rt: RT_0 on the same mesh
// throws "fe: constrain_periodic: RT is not a scalar point family (Lagrange or Serendipity)"
```

### 35.10 Complex scalars

The class `AffineConstraints` and every function of `fe/constraints/linear_system.hpp` also accept the complex scalars `std::complex<float>` and `std::complex<double>`, which are precompiled like `float` and `double`. Complex matrices arise in time-harmonic problems, such as the Helmholtz equation, eddy currents and impedance conditions, and with Floquet-Bloch conditions, where a wave crosses a periodic cell with a change of phase. The spaces of module 3 stay real: their basis functions, their geometry and `CellValues` are real, and only the matrices, the right sides and the coefficients and values of the constraints are complex. A `fe::AffineConstraints<std::complex<double>>` therefore goes with a `fe::FunctionSpace<double, Dim, SpaceDim>`. The macro `FE_FOR_EACH_COMPLEX` of `fe/reference/config.hpp` lists the two complex types, as `FE_FOR_EACH_SCALAR` lists the real ones, for code that instantiates templates for each of them.

The matrices and right sides passed to the functions have the scalar of the constraints. A real matrix assembled for a complex problem is therefore stored as complex, or converted with `A.cast<std::complex<double>>()`.

With complex coefficients, the reduction builds C^H A C and C^H (B - A g), where C^H is the conjugate transpose of C, and the elimination adds the row of a constrained unknown to the rows of its masters times the conjugates of the coefficients. For real scalars, C^H is C^T, so sections 35.3 to 35.7 hold as they are written. The conjugate comes from the variational form. The test functions of the constrained space are combined like the solution, and the Hermitian product of complex problems conjugates them. A sesquilinear form and the bilinear form give the same matrix with real basis functions, so the rule does not depend on which one you assembled. Take the chain of n P1 elements on [0, 1] with x_n = exp(i theta) x_0. The reduction adds the equation of x_n to that of x_0 times exp(-i theta), so the equation of x_0 couples x_{n-1} through exp(-i theta). This is the value x_{-1} = exp(-i theta) x_{n-1} of a quasi-periodic function, and the reduced problem has the Bloch waves of the discrete chain. With C^T, the equation would couple exp(i theta) x_{n-1} instead, which describes no quasi-periodic function.

A Hermitian A gives a Hermitian reduced matrix, which is positive definite when A is positive definite on the constrained space, so a Cholesky or LDLT factorization applies. The eliminated matrix is Hermitian as well. A symmetric A stays symmetric with real coefficients but not with complex ones: in the first example below, the stiffness matrix is real and symmetric, and the entries (0, 11) and (11, 0) of the reduced matrix are conjugate, not equal. Where A_ii is zero, the elimination puts on the diagonal the mean of the moduli of the non-zero diagonal entries, a real number.

The space functions of sections 35.8 and 35.9 take complex constraints with a real space. The function f of `constrain_trace` writes complex values: `f(x, values)` receives the real points x, `fe::PointsIn<double, SpaceDim>`, and writes into values, a `fe::MatrixOut<std::complex<double>>`. Its real part and its imaginary part are interpolated separately by the real interpolation of module 3, so f is called twice at each set of points, and the result is the same as two real calls, one per part. This holds for every family, the scalar flux of an H(div) space included. The factor of `constrain_periodic` may be complex. When the colours lie at x + L, the target colours at x and the transform subtracts L, the factor exp(i k . L) gives the Floquet-Bloch condition u(x + L) = exp(i k . L) u(x). The transform stays real. A DOF that is its own image is set to zero unless the factor is exactly 1, since x_j = factor x_j then has no other solution.

The first example computes the Bloch waves of the chain of 12 P1 elements on [0, 1] with x_12 = exp(0.7 i) x_0. The reduced stiffness and mass matrices are Hermitian, so a generalized self-adjoint eigensolver applies:

```cpp
using Complex = std::complex<double>;
const int n = 12;
const double h = 1.0 / n, theta = 0.7;
fe::Matrix<Complex> K = fe::Matrix<Complex>::Zero(n + 1, n + 1), M = fe::Matrix<Complex>::Zero(n + 1, n + 1);
for (int e = 0; e < n; ++e) {  // the element matrices of P1, real, added as complex
  const Eigen::Matrix2d stiffness = (Eigen::Matrix2d() << 1, -1, -1, 1).finished() / h;
  const Eigen::Matrix2d mass = (Eigen::Matrix2d() << 2, 1, 1, 2).finished() * (h / 6);
  K.block(e, e, 2, 2) += stiffness.cast<Complex>();
  M.block(e, e, 2, 2) += mass.cast<Complex>();
}
fe::AffineConstraints<Complex> bloch(n + 1);
bloch.constrain(n, {{0, std::polar(1.0, theta)}});  // x_12 = exp(i theta) x_0
bloch.close();
const fe::Matrix<Complex> Kr = fe::reduce(bloch, K), Mr = fe::reduce(bloch, M);  // 12 x 12, Hermitian
// Kr(0, 11) = -12 exp(-0.7 i) = (-9.17811, 7.73061): x_11 enters the equation of x_0 as x_-1
const Eigen::GeneralizedSelfAdjointEigenSolver<fe::Matrix<Complex>> waves(Kr, Mr);
// the two lowest eigenvalues: 0.490139 and 31.7382
```

The discrete Bloch waves x_j = exp(i phi j) satisfy exp(i phi n) = exp(i theta), so phi = (theta + 2 pi m) / n for m = 0, ..., n - 1, and their eigenvalues are (6 / h^2) (1 - cos phi) / (2 + cos phi). The eigensolver gives these values to rounding. The two lowest, for m = 0 and m = -1, approach the eigenvalues theta^2 = 0.49 and (theta - 2 pi)^2 = 31.17 of the continuous problem -u'' = lambda u.

The second example solves -laplacian(u) + u = f on the unit square with Q2 elements, for the exact solution u = exp(i (2 x - 1.3 y)), so f = (2^2 + 1.3^2 + 1) u = 6.69 u. The solution is quasi-periodic in x, u(1, y) = exp(2 i) u(0, y), and its values are given on y = 0 and y = 1. The sides have the colours of section 35.8, and the matrix A of -laplacian(u) + u, real, is assembled as complex triplets, as in section 35.9, with a complex load b:

```cpp
const double kx = 2.0, ky = -1.3;
const auto exact = [kx, ky](double x, double y) { return std::polar(1.0, kx * x + ky * y); };
const auto wave = [exact](fe::PointsIn<double, 2> x, fe::MatrixOut<Complex> u) {  // complex values
  for (Eigen::Index q = 0; q < x.cols(); ++q) u(0, q) = exact(x(0, q), x(1, q));
};
fe::AffineConstraints<Complex> constraints(space.num_dofs());
fe::constrain_periodic(constraints, space, {2}, {4}, shift_x, std::polar(1.0, kx));  // u(1, y) = exp(i kx) u(0, y)
fe::constrain_trace(constraints, space, wave, {1, 3});  // u on y = 0 and y = 1, last to win at the corners
constraints.close();
const Eigen::SparseMatrix<Complex> Ar = fe::reduce(constraints, A);  // Hermitian positive definite
const Eigen::SimplicialLDLT<Eigen::SparseMatrix<Complex>> ldlt(Ar);
const fe::Vector<Complex> u = fe::expand(constraints, ldlt.solve(fe::reduce_rhs(constraints, A, b)));
```

`SimplicialLDLT` factorizes Hermitian matrices, conjugating where needed. The elimination solves the same problem with `fe::eliminate(constraints, A, b)`, a sparse LU factorization and `fe::distribute(constraints, u)`, and its solution agrees with that of the reduction to rounding. The error in L2 decreases at order 3, the order of Q2. With k = 8, the space has 289 DOFs, 49 of them constrained, and the error is 9.30e-5. With k = 16, the space has 1089 DOFs, 97 of them constrained, and the error is 1.16e-5. The reduced matrix is Hermitian to rounding (2.2e-16), and the two methods agree within 7e-15.

### 35.11 Constraints on the fields of a product

A product space (section 36) numbers several fields as one system of unknowns, a vector Lagrange field being a scalar space with one copy per component. The functions of sections 35.8 and 35.9 have versions that take a product, a field and a copy. Two more functions couple the copies of a vector field: the no-penetration condition u . n = g, and the periodic condition that turns a vector field with the points. All of them are declared in `fe/constraints/space_constraints.hpp`, and all of them take real or complex constraints, as section 35.10 describes. The examples of this section are in `examples/user_guide_product_examples.cpp`, with the helpers of section 36, and their sides have the colours of section 35.8.

**One field of a product.** The three functions on a space become functions on one field of a product:

```cpp
fe::constrain_trace(constraints, product, field, copy, f, colors, first);   // u = f on the facets of the colours
fe::constrain_trace(constraints, product, field, copy, colors, first);      // u = 0
fe::constrain_periodic(constraints, product, field, copy, colors, target_colors, transform, factor, first);
```

The argument `copy` is a copy of the field, from 0 to `copies(field) - 1`, or `fe::all_copies` for every copy. With one copy, f writes the rows of that copy, as for a space: one row for a scalar space, SpaceDim rows for an H(curl) space, and the scalar flux g . n for an H(div) space. With `fe::all_copies`, f writes these rows for each copy, copy after copy, as for the interpolation of a product (section 36.3), so a vector Lagrange field gets its SpaceDim components at once. The function f is then called once per copy, or twice with complex constraints (section 35.10). The periodic condition ties copy c of each DOF to copy c of its partner, and its partners are those of the version on a space. The product gives the position of each DOF, so both numberings work, and `first` places the product in a larger system, 0 being the default. In the numbering by component, these calls give the same constraints as the functions on the space with the first DOF `first + product.dof(field, c, 0)` of each copy (section 36.4). The functions throw `std::invalid_argument` for a field or a copy out of range and for a product that does not fit in the constraints from `first`, besides the errors of sections 35.8 and 35.9, and they constrain nothing then.

The example is a channel periodic in x between a fixed wall at y = 0 and a wall that moves at u = (1, 0) at y = 1. Its velocity is a Q2 field with 2 copies, numbered by node, on the unit square cut into 4 x 4 quadrangles:

```cpp
const fe::FunctionSpace<double, 2> q2(mesh, fe::Family::Lagrange, 2);                // 81 DOFs
const fe::ProductSpace<double, 2> velocity({{&q2, 2}}, fe::Numbering::by_node);  // 162 DOFs
fe::AffineConstraints<double> constraints(velocity.num_dofs());
fe::constrain_periodic(constraints, velocity, 0, fe::all_copies, {2}, {4}, shift_x);  // u(1, y) = u(0, y)
fe::constrain_trace(constraints, velocity, 0, fe::all_copies, {1});                    // u = 0 on y = 0
fe::constrain_trace(constraints, velocity, 0, fe::all_copies, [](fe::PointsIn<double, 2>, fe::MatrixOut<double> u) {
  u.row(0).setOnes();  // u_x = 1 on y = 1
  u.row(1).setZero();  // u_y = 0
}, {3});
constraints.close();  // 50 constrained: 25 per copy
```

The same calls copy by copy, on the space q2 with the first DOF of each copy in the numbering by component, give the same 50 constraints. The vector Laplace problem -laplacian(u) = 0 under these constraints has the Couette flow u = (y, 0) as its solution, which lies in the space, and the largest error at the DOFs is 1.1e-15. A copy out of range throws "fe: constrain_trace: copy 2 of field 0 out of range (2 copies; all_copies for every copy)", and a periodic condition on an RT field throws "fe: constrain_periodic: RT is not a scalar point family (Lagrange or Serendipity)".

**No-penetration.** The no-penetration condition, or slip condition, prescribes the normal component of a vector field and leaves its tangential components free. A fluid along a wall that it does not cross, a solid on a roller support and a given flux through an inflow side are examples:

```cpp
fe::constrain_normal_component(constraints, product, field, g, colors, first, corner_angle);  // u . n = g
fe::constrain_normal_component(constraints, product, field, colors, first, corner_angle);     // u . n = 0
```

The field must be a vector field, a Lagrange or Serendipity space with SpaceDim copies, on cells of the dimension of the space. The function g is a batch callable `g(x, values)` that writes the scalar g at the SpaceDim x m points x into values (`fe::MatrixOut<Scalar>`, 1 x m). It is called once, at the points of the DOFs of the facets, and n is the unit normal pointing out of the domain. Without colours, the condition applies on every boundary facet. The default corner angle is pi / 4, 45 degrees.

The normal at a DOF is not that of one facet. A DOF on a vertex or an edge is shared by facets with different normals, and on a curved mesh the cells around a vertex do not even share their normal there. The function uses the consistent normal of Engelman, Sani and Gresho: N_j is the integral of phi_j n over the selected facets around DOF j, on the cells of the mesh as they are, and the condition is u_j . N_j / |N_j| = g(x_j). This integral is exact, because n times the length or area element is a polynomial on the cells of module 2. The discrete flux through the facets, the integral of u_h . n, equals the sum over the DOFs of u_j . N_j. With g = 0, it is therefore zero to rounding, as the incompressibility of a discrete flow requires, while the normal of the geometry at each DOF would leave a small flux through a curved wall. Some functions have a consistent normal near zero: the vertex functions of P2 on a flat triangular face have a zero mean there, and so add nothing to the flux. When |N_j| is below a tenth of the integral of |phi_j|, or when N_j turns away from the normal near the DOF by the corner angle or more, the function takes that normal near the DOF instead, the integral of phi_j^2 n normalised.

The facets around a DOF form groups of close normals, two facets being in the same group when their normals differ by less than the corner angle. Each group gives one condition, so the result depends on the place of the DOF:

- on a smooth or slightly faceted wall, one group gives one condition, and the tangential components stay free;
- at a corner in 2D, or on the edge between two walls in 3D, two groups give two conditions, which fix u in 2D and leave it free along the edge in 3D;
- at a corner of a box in 3D, three groups fix u.

The conditions of a DOF are solved by Gaussian elimination with complete pivoting: each one constrains the copy of its largest pivot, and the copies that no condition constrains are its masters, so `close` and both solution methods handle them like any other constraint. A corner angle of pi puts every facet of a DOF in one group, which gives one condition along the mean normal at the corners.

The homogeneous version also accepts interior facets, for a baffle inside the domain: the normal of an interior facet is taken out of its first cell, and the grouping ignores its sign, so the two sides of the baffle form one group. The version with g throws for an interior facet, where the direction of n, and so the sign of g, is not defined. As for every constraint, the last call that reaches an unknown wins. A DOF that a slip wall shares with a side where u is given should therefore get the condition of that side last. The function throws `std::invalid_argument` for another kind of field, for cells of a lower dimension than the space, for a corner angle outside (0, pi], and when the product does not fit in the constraints from `first`. It constrains nothing then. It warns through `fe::warn` for a colour that no facet has.

The first example is a Stokes flow in a bend with curved slip walls. The quarter of the annulus 1 < r < 2 is cut into n x n quadrangles of order 2, whose nodes lie on the circles (`bend(n)` in the examples program), with the colours 1 on r = 1, 2 on r = 2, 3 on y = 0 and 4 on x = 0. The flow u = (-y, x) (1 + 1 / r^2), a rigid rotation plus a free vortex, with p = 0, solves the Stokes equations and is tangent to both circles. It is the flow between two concentric cylinders. The Stokes matrix is that of section 36.4 with Q2 x Q1, and the right side holds the traction of the exact flow on the walls, the integral of ((grad u) n) . v on the arcs, since a slip wall leaves the tangential traction to the weak form:

```cpp
const fe::ProductSpace<double, 2> flow({{&q2, 2}, {&q1, 1}});
fe::AffineConstraints<double> constraints(flow.num_dofs());
fe::constrain_normal_component(constraints, flow, velocity, {1, 2});  // slip: u . n = 0 on both arcs
fe::constrain_trace(constraints, flow, velocity, fe::all_copies, [](fe::PointsIn<double, 2> x,
                                                                    fe::MatrixOut<double> u) {
  for (Eigen::Index q = 0; q < x.cols(); ++q) u.col(q) = vortex(x(0, q), x(1, q));
}, {3, 4});                                              // the inflow and the outflow, last to win at the corners
constraints.constrain(flow.dof(pressure, 0, 0), 0.0);  // p is defined up to a constant
constraints.close();
```

The L2 error of the velocity is 2.66e-4 for n = 4 and 3.39e-5 for n = 8, so it decreases at the rate 2.97, close to 3, the order of Q2 in L2, on the curved cells. The discrete flux through the walls is 2.3e-16 for n = 4 and 1.5e-15 for n = 8, zero to rounding.

The second example is a baffle, the interior facets on x = 1/2 of the unit square, with the colour 7:

```cpp
fe::constrain_normal_component(constraints, velocity, 0, {7});  // nothing crosses the baffle
// 9 constrained: u_x = 0 at each DOF of the baffle, its two ends included, and u_y free
fe::constrain_normal_component(constraints, velocity, 0, g, {7});
// throws "fe: constrain_normal_component: the facet 6 (colour 7) is inside the mesh, where the direction
//         of the normal is not defined; the version without g accepts it, for an impermeable wall"
```

The third example is an elastic block on rollers, in a channel whose bottom and sides it cannot cross but along which it slides. The unit square, cut into 4 x 4 quadrangles with Q2 elements, carries its own weight, with lambda = 2 and mu = 1, and the whole problem is turned by 30 degrees, so that no wall is along an axis. In the frame of the block, the solution is u = (0, -(y - y^2 / 2) / (lambda + 2 mu)), which lies in the space. The matrix is that of section 36.6, and the load is the weight, (0, -1) turned with the block:

```cpp
fe::AffineConstraints<double> support(u.num_dofs());
fe::constrain_normal_component(support, u, 0, {1, 2, 4});  // rollers on the bottom and on both sides
support.close();  // 27 constrained: one copy at each DOF, both at the two bottom corners
```

The bottom corners touch two walls, whose normals differ by 90 degrees, so both copies are constrained there and u = 0. The reduced matrix is symmetric positive definite, since the rollers leave no rigid motion. The largest error at the DOFs is 3.3e-16.

**Periodic conditions that turn a vector field.** A sector of a rotating machine or of a symmetric structure repeats by rotation, and a vector field then satisfies u(R x) = R u(x): its components turn with the points. The version of `constrain_periodic` above pairs copy c with copy c, which is wrong as soon as R is not the identity. The overload that takes the matrix R pairs them through R:

```cpp
fe::constrain_periodic(constraints, product, field, colors, target_colors, transform, rotation, factor, first);
```

It differs from the version on one field by its fourth argument, a list of colours here and a copy there. Each DOF j of the colours is paired with the DOF k of the target colours whose point is the image of its point by `transform`, x_k = R x_j + t, as in section 35.9. The constraints are u_j = factor R^T u_k, so u(R x + t) = R u(x) for the factor 1. Copy c of DOF j gets the line u_{j,c} = factor times the sum over d of R_dc u_{k,d}, whose masters are the copies of k with a non-zero coefficient. The matrix `rotation` is the SpaceDim x SpaceDim matrix R of the linear part of the transform, a rotation or a reflection, orthogonal within sqrt(epsilon). The field must be a vector field. The factor -1 gives an antiperiodic condition, and a complex factor a Floquet-Bloch condition between sectors. With R the identity, the constraints are those of the version on one field with `fe::all_copies`, so a translation needs neither the matrix nor this overload. A screw symmetry, a rotation followed by a translation along its axis, is one call, since `transform` includes the translation.

A DOF that is its own image, on the axis of the rotation or on the line or plane of a reflection, satisfies (I - factor R^T) u_j = 0. The components that this system leaves free stay free, and the others are constrained in terms of them by the elimination of the no-penetration condition. A rotation of the plane sets u = 0 at its centre when the factor is 1. A rotation of space about an axis sets the components across the axis to zero and leaves the component along it free. A reflection across the side y = 0 onto itself, with R = diag(1, -1), sets u_y = 0 there, a symmetry condition, and the factor -1 sets u_x = 0, an antisymmetry condition. The function throws `std::invalid_argument` as the version on a space does, for another kind of field, for a matrix that is not SpaceDim x SpaceDim or not orthogonal, and when the product does not fit in the constraints from `first`.

The example is the square [-1, 1]^2, which a quarter turn R maps onto itself, and its quarter [0, 1]^2, whose side y = 0 (colour 1) the quarter turn takes onto its side x = 0 (colour 4). The vector Laplace problem -laplacian(u) = f with u = 0 on the boundary is solved on the whole square, cut into 8 x 8 quadrangles, and on the quarter, cut into 4 x 4, with Q2 elements. The load f = z + i z + conj(z)^3, where z = x + i y and the complex number f stands for the vector (Re f, Im f), turns with the quarter turn: f(R x) = R f(x).

```cpp
fe::Matrix<double> R(2, 2);
R << 0, -1, 1, 0;  // the quarter turn, (x, y) -> (-y, x)
const auto turn = [&R](fe::PointsIn<double, 2> x, fe::MatrixOut<double> y) { y = R * x; };
fe::AffineConstraints<double> symmetric(w.num_dofs());          // w: the vector Q2 field on the quarter, 162 DOFs
fe::constrain_periodic(symmetric, w, 0, {1}, {4}, turn, R);    // u_j = R^T u_k: u(R x) = R u(x)
fe::constrain_trace(symmetric, w, 0, fe::all_copies, {2, 3});  // u = 0 on the outer sides
symmetric.close();  // 50 constrained, the centre (0, 0) included: u = 0 there
```

The DOF at the centre is its own image, and I - R^T is invertible, so u = 0 there. The solution on the quarter and that on the whole square agree at the DOFs of the quarter within 8.3e-17, since the discrete problem on the whole square is invariant under the quarter turn.

A load with f(R x) = exp(-i m pi / 2) R f(x) gives the mode m of the four quarters, and the factor exp(i m pi / 2) constrains the quarter to it. For m = 1, the factor is i, and I - i R^T is singular, since R has the eigenvalue i with the eigenvector (1, -i). One combination of the copies stays free at the centre, where the mode can be non-zero:

```cpp
fe::AffineConstraints<std::complex<double>> mode(w.num_dofs());
fe::constrain_periodic(mode, w, 0, {1}, {4}, turn, R, std::complex<double>(0, 1));  // the factor i: m = 1
fe::constrain_trace(mode, w, 0, fe::all_copies, {2, 3});
mode.close();  // 49 constrained: one copy only at the centre
```

With the load f = conj(z) ((x, y) + (-y, x)), complex, the solution on the quarter agrees with that on the whole square within 1.7e-16.

## 36. Product spaces

A product space numbers several fields on one mesh as one system of unknowns. Each field is a space of module 3 with a number of copies. A vector Lagrange field is a scalar space with one copy per component, Taylor-Hood is a P2 velocity with 2 copies and a P1 pressure, and a mixed formulation such as RT x DG has one copy of each space, the functions of an H(div) or H(curl) space being vectors already. The class `fe::ProductSpace`, declared in `fe/space/product_space.hpp`, numbers the fields, and `fe::ProductValues` gives the values of every field on a cell. The interpolation and the visualisation of section 31 apply to one field at a time. The examples of this section assemble their matrices by hand, as section 26 does for one space, and they solve with the constraints of section 35. Their meshes come from `square(k, shape)`, a helper of the examples program that cuts the unit square into k x k squares, kept as quadrangles or each cut into two triangles along a diagonal, and `scatter(K, dofs, entries)` adds a cell matrix K to a list of triplets at the rows and columns `dofs`.

### 36.1 Fields and numberings

A product is built from a list of fields, each a `fe::Field` that holds the address of a space and its number of copies (1 by default). The fields are numbered one after the other, field 0 first, and the numbering of the copies inside a field is chosen at construction. Take the two triangles of the unit square, the P1 space with its 4 DOFs, and the P0 space with its 2 DOFs. The velocity has 2 copies of P1 and the pressure 1 copy of P0:

```cpp
const fe::Mesh<double, 2> mesh = square(1, fe::Shape::triangle);       // 4 vertices, 2 triangles
const fe::FunctionSpace<double, 2> p1(mesh, fe::Family::Lagrange, 1);  // 4 DOFs
const fe::FunctionSpace<double, 2> p0(mesh, fe::Family::DG, 0);        // 2 DOFs
const fe::ProductSpace<double, 2> by_component({{&p1, 2}, {&p0, 1}});  // the velocity (2 copies), the pressure
const fe::ProductSpace<double, 2> by_node({{&p1, 2}, {&p0, 1}}, fe::Numbering::by_node);

by_component.num_dofs();  // 10
by_component.offset(1);   // 8: the pressure starts after the 2 x 4 DOFs of the velocity
by_component.size(0);     // 8
by_component.size(1);     // 2

// product.dof(field, copy, j): the DOF of the product that is copy `copy` of DOF j of the space of the field
// by component: u_x 0 1 2 3, u_y 4 5 6 7, p 8 9
// by node:      u_x 0 2 4 6, u_y 1 3 5 7, p 8 9
by_component.dof(0, 1, 2);  // 6: u_y of DOF 2
by_node.dof(0, 1, 2);       // 5
```

With the numbering `fe::Numbering::by_component`, the default, copy c of DOF j of a field lies at offset + c n + j, n being the number of DOFs of its space: all the x components come first, then all the y components. With `fe::Numbering::by_node`, it lies at offset + k j + c for k copies, so the k components of a DOF are side by side. The numbering only changes the order inside a field with several copies. A field with one copy, such as the pressure, has the same DOFs in both, and the fields are always one after the other.

The numbering by component keeps each component in a contiguous range of DOFs, which is the range of a scalar space. The functions of module 4 that take a first DOF apply to it directly (section 36.4), and a matrix splits into the blocks of the scalar space. The numbering by node keeps the unknowns of a node together. It is the layout that a block size k describes in PETSc, and it gives a matrix made of dense k x k blocks, which some solvers and preconditioners prefer. The local rows of a cell do not depend on the numbering (section 36.2), so the same assembly code serves both (section 36.6).

The function `space(f)` returns the space of a field, `copies(f)` its number of copies, `num_fields()` the number of fields, `mesh()` the mesh of the spaces and `numbering()` the numbering. The constructor throws `std::invalid_argument` for an empty list, a null space, a number of copies below 1, and spaces on different mesh objects. Every function that takes a field, a copy or a DOF throws `std::invalid_argument` when it is out of range, with a message that names the function:

```cpp
by_component.dof(0, 2, 0);
// throws "fe: ProductSpace::dof: copy 2 of field 0 out of range (2 copies)"
```

A product refers to the spaces of its fields and copies nothing, so the spaces, and their mesh, must outlive it. A product can be moved but not copied. Its functions are const, so it can be shared by several threads.

### 36.2 Values of every field on a cell

A `fe::ProductValues` gives the values of every field of a product on one cell at a time, as a `CellValues` does for one space (section 29). It holds one `CellValues` per distinct space of the product. The copies of a field share it, and so do two fields with the same space. Its `reinit` functions are those of `CellValues`, on a cell, on a facet and across a facet, at the points of a rule or at any points, and they place the same points for every space.

The local rows of a cell are always in the same order, whatever the numbering: field after field, copy after copy, and inside a copy the rows of `field(f)`, which is the `CellValues` of the space of field f. The block of copy c of field f starts at row `row(f, c)` and has `field(f).size()` rows, and `size()` is the total number of rows. Only `dofs()`, the DOFs of the product of the local rows, depends on the numbering: row `row(f, c) + i` is the DOF `product.dof(f, c, field(f).dofs()[i])`. Here is cell 1 of the example, by node:

```cpp
fe::ProductValues<double, 2> values(by_node);
values.reinit(1, fe::quadrature<double, 2>(fe::Shape::triangle, 2));
p1.cell_dofs(1);  // {0, 2, 3}
p0.cell_dofs(1);  // {1}
values.size();    // 7: 3 rows of u_x, 3 rows of u_y, 1 row of p
values.row(0, 1); // 3: the rows of u_y start after the 3 rows of u_x
values.row(1);    // 6: the row of the pressure
values.dofs();    // {0, 4, 6, 1, 5, 7, 9}: 2 j for u_x, 2 j + 1 for u_y, 8 + j for p
```

A kernel thus addresses the block of copy c of field f with `row(f, c)` and `field(f).size()`. This holds on every cell, the cells along hanging facets included, where the size of a field can change from cell to cell (section 32). The function `field(f)` returns the same object for every copy of field f, and its basis functions are those of one copy. For a vector Lagrange field, copy c of function i is function i of the scalar space times the unit vector of direction c, so a kernel reads the derivatives of component c from the columns of the gradients, as the examples below do. The function `cell()` returns the current cell, which after `reinit_across` is the cell across, and `product()` returns the product.

A `ProductValues` is a work object, like `CellValues`: use one per thread. It keeps the address of the product, so the product must outlive it and must not move, and a temporary product is refused at compile time.

### 36.3 A vector Lagrange field

A vector Lagrange field is a scalar Lagrange space with one copy per component. The function `fe::interpolate(product, field, f, u)` interpolates a function into one field of a vector u of `num_dofs()` entries and leaves the other entries of u unchanged. The function f receives the physical points, as for the interpolation of a space (section 31), and writes copies(f) times value_size rows, value_size being 1 for a scalar space and SpaceDim for an H(div) or H(curl) space. Rows c value_size to (c + 1) value_size - 1 are those of copy c. Each copy is interpolated by the interpolation of module 3, so f is called once per copy at each set of points. The function `fe::interpolate_boundary(product, field, f, u, colors)` does the same on the boundary DOFs of the field only, those of `space(field).boundary_dofs(colors)` in each copy.

The example interpolates u = (x^2, x y) on the unit square cut into 4 x 4 quadrangles, with Q2 elements, and computes both sides of the divergence theorem with `ProductValues`. The derivative along direction a of copy a is column a of the gradients of the space, and the rows of copy a start at `row(0, a)`:

```cpp
const fe::Mesh<double, 2> mesh = square(4, fe::Shape::quadrangle);
const fe::FunctionSpace<double, 2> q2(mesh, fe::Family::Lagrange, 2);  // 81 DOFs
const fe::ProductSpace<double, 2> product({{&q2, 2}});                // u = (u_x, u_y): 162 DOFs

fe::Vector<double> u(product.num_dofs());
fe::interpolate(product, 0, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> values) {
  values.row(0) = x.row(0).cwiseProduct(x.row(0));  // u_x = x^2
  values.row(1) = x.row(0).cwiseProduct(x.row(1));  // u_y = x y
}, u);

// The integral of div(u) over the square, and the flux of u through its boundary
fe::ProductValues<double, 2> values(product);
double divergence = 0, flux = 0;
for (fe::Index c = 0; c < mesh.num_cells(); ++c) {
  values.reinit(c, fe::quadrature<double, 2>(fe::Shape::quadrangle, 2));
  const fe::CellValues<double, 2>& v = values.field(0);  // the values of q2, shared by both copies
  const auto G = v.grad_bf();
  for (int q = 0; q < v.num_points(); ++q)
    for (int a = 0; a < 2; ++a)           // copy a: the component u_a
      for (int i = 0; i < v.size(); ++i)  // its rows are values.row(0, a) + i
        divergence += v.weights()(q) * G[q](i, a) * u(values.dofs()[values.row(0, a) + i]);
  for (int f = 0; f < 4; ++f) {
    if (mesh.neighbours(c, f).size() != 0) continue;  // the boundary facets only
    values.reinit(c, f, fe::quadrature<double, 1>(fe::Shape::line, 2));
    const auto B = v.bf();
    for (int q = 0; q < v.num_points(); ++q)
      for (int a = 0; a < 2; ++a)
        for (int i = 0; i < v.size(); ++i)
          flux += v.weights()(q) * v.normals()(a, q) * B[q](i, 0) * u(values.dofs()[values.row(0, a) + i]);
  }
}
// divergence = flux = 1.5, the integral of div(u) = 3 x
```

The reference `v` stays valid across the `reinit` calls, since `field(0)` is always the same object. Both sums give 1.5 to rounding, as u lies in the space and the rules are exact.

The function `fe::node_values(product, field, u)` gives the values of a field at the nodes of the mesh, copy after copy: a matrix of copies(f) times value_size rows and one column per node. For a vector Lagrange field, this is a vector field that `write_mesh` writes as such, and ParaView shows it as arrows:

```cpp
const fe::Matrix<double> at_nodes = fe::node_values(product, 0, u);  // 2 x 25: the vector u at each node
fe::write_mesh(mesh, "guide_vector.vtu", {{"u", at_nodes}});          // at node 24, the corner (1, 1): (1, 1)
```

Module 3 is real. A complex solution of module 4 (section 35.10) is written as two fields, from its real part `u.real()` and its imaginary part `u.imag()`.

### 36.4 Taylor-Hood

The Stokes problem -laplacian(u) + grad(p) = f, div(u) = 0 is solved with P2 for the velocity and P1 for the pressure on the unit square cut into 32 triangles. The exact solution u = (y^2, x^2), p = x + y lies in P2 x P1, with f = (-1, -1), so the discrete solution is exact. The weak form is the integral of grad(u_a) . grad(v_a) - p div(v) - q div(u) = f . v, summed over the components a. For the test functions of copy a of the velocity and the trial functions of the pressure, div(v) is column a of the gradients, which gives the blocks of the cell matrix:

```cpp
const fe::Mesh<double, 2> mesh = square(4, fe::Shape::triangle);       // 32 triangles
const fe::FunctionSpace<double, 2> p2(mesh, fe::Family::Lagrange, 2);  // 81 DOFs
const fe::FunctionSpace<double, 2> p1(mesh, fe::Family::Lagrange, 1);  // 25 DOFs
const fe::ProductSpace<double, 2> product({{&p2, 2}, {&p1, 1}});      // 187 DOFs: u_x, u_y, p
const int velocity = 0, pressure = 1;

std::vector<Eigen::Triplet<double>> entries;
fe::Vector<double> b = fe::Vector<double>::Zero(product.num_dofs());
fe::ProductValues<double, 2> values(product);
fe::Matrix<double> K;
fe::Vector<double> F;
for (fe::Index c = 0; c < mesh.num_cells(); ++c) {
  values.reinit(c, fe::quadrature<double, 2>(fe::Shape::triangle, 4));
  const fe::CellValues<double, 2>& v = values.field(velocity);
  const fe::CellValues<double, 2>& p = values.field(pressure);
  const int n = v.size(), m = p.size(), rp = values.row(pressure);
  const auto G = v.grad_bf();
  const auto B = v.bf();
  const auto P = p.bf();
  K.setZero(values.size(), values.size());
  F.setZero(values.size());
  for (int q = 0; q < v.num_points(); ++q) {
    const double w = v.weights()(q);
    for (int a = 0; a < 2; ++a) {
      const int ra = values.row(velocity, a);
      K.block(ra, ra, n, n) += w * G[q] * G[q].transpose();          // grad(u_a) . grad(v_a)
      K.block(ra, rp, n, m) -= w * G[q].col(a) * P[q].transpose();   // -p div(v)
      K.block(rp, ra, m, n) -= w * P[q] * G[q].col(a).transpose();   // -q div(u)
      F.segment(ra, n) -= w * B[q].col(0);                           // f_a = -1
    }
  }
  scatter(K, values.dofs(), entries);
  for (int i = 0; i < values.size(); ++i) b(values.dofs()[i]) += F(i);
}
Eigen::SparseMatrix<double> A(product.num_dofs(), product.num_dofs());
A.setFromTriplets(entries.begin(), entries.end());
```

By component, copy c of the velocity occupies the DOFs from `product.dof(velocity, c, 0)` to that DOF plus the number of DOFs of P2, minus 1, in the order of P2. The functions of section 35.8 take this first DOF as their last argument, so they set the Dirichlet conditions of each component. The pressure is defined up to a constant, which the value at the DOF at (0, 0) fixes:

```cpp
fe::AffineConstraints<double> constraints(product.num_dofs());
fe::constrain_trace(constraints, p2, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> g) {
  g = x.row(1).cwiseProduct(x.row(1));  // u_x = y^2
}, {}, product.dof(velocity, 0, 0));
fe::constrain_trace(constraints, p2, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> g) {
  g = x.row(0).cwiseProduct(x.row(0));  // u_y = x^2
}, {}, product.dof(velocity, 1, 0));
const fe::PointMatrix<double, 2> points = p1.dof_points();
for (fe::Index j = 0; j < p1.num_dofs(); ++j)
  if (points.col(j).norm() == 0) constraints.constrain(product.dof(pressure, 0, j), 0.0);  // p(0, 0) = 0
constraints.close();  // 65 constrained DOFs: 32 per component, and the pressure

const Eigen::SparseMatrix<double> Ar = fe::reduce(constraints, A);  // symmetric, indefinite
const Eigen::SparseLU<Eigen::SparseMatrix<double>> lu(Ar);
const fe::Vector<double> x = fe::expand(constraints, lu.solve(fe::reduce_rhs(constraints, A, b)));
```

The largest difference with the exact solution interpolated into the product is 9.9e-15 on the velocity and 1.6e-12 on the pressure, which the indefinite system determines less accurately. Both are rounding errors.

This shortcut needs the numbering by component, where a copy is a contiguous range. The versions of section 35.11 take the field and the copy instead, and work in any numbering: `fe::constrain_trace(constraints, product, velocity, fe::all_copies, f)`, with f writing u_x and u_y, replaces the two calls. Section 36.6 also sets the conditions of a product in any numbering, through `dof`.

### 36.5 The mixed Poisson problem

The mixed form of -laplacian(u) = f, with u = 0 on the boundary, seeks sigma = -grad(u) in an H(div) space and u in an L2 space: the integral of sigma . tau - u div(tau) is 0 for every tau, and the integral of -div(sigma) v is that of -f v for every v. The boundary condition u = 0 is natural here: it would enter the first equation as the integral of -u tau . n over the boundary, which vanishes. The pair RT_1 x DG_1 on triangles converges at order 2 for u in L2. The fields have one copy each, so the numbering does not matter, and `div_bf()` gives the divergence of the RT functions:

```cpp
const fe::FunctionSpace<double, 2> rt(mesh, fe::Family::RT, 1);
const fe::FunctionSpace<double, 2> dg(mesh, fe::Family::DG, 1);
const fe::ProductSpace<double, 2> product({{&rt, 1}, {&dg, 1}});  // sigma, then u
const int sigma = 0, u = 1;
// ... for each cell, after values.reinit(c, fe::quadrature<double, 2>(fe::Shape::triangle, 6)):
const fe::CellValues<double, 2>& s = values.field(sigma);
const fe::CellValues<double, 2>& v = values.field(u);
const int n = s.size(), m = v.size(), ru = values.row(u);
const auto S = s.bf();      // n x 2 at each point: the vector functions
const auto D = s.div_bf();  // n x 1: their divergence
const auto V = v.bf();      // m x 1
K.setZero(values.size(), values.size());
for (int q = 0; q < s.num_points(); ++q) {
  const double w = s.weights()(q);
  const double f = 2 * pi * pi * exact(s.points()(0, q), s.points()(1, q));
  K.topLeftCorner(n, n) += w * S[q] * S[q].transpose();  // sigma . tau
  K.block(0, ru, n, m) -= w * D[q] * V[q].transpose();    // -u div(tau)
  K.block(ru, 0, m, n) -= w * V[q] * D[q].transpose();    // -v div(sigma)
  for (int i = 0; i < m; ++i) b(values.dofs()[ru + i]) -= w * f * V[q](i, 0);
}
scatter(K, values.dofs(), entries);
```

With the exact solution u = sin(pi x) sin(pi y) and f = 2 pi^2 u, the system is solved by a sparse LU factorization without constraints. The L2 error of u is 4.95e-3 on the square cut into 2 x 8 x 8 triangles and 1.24e-3 on 2 x 16 x 16 triangles, so the rate is 1.99.

### 36.6 Elasticity

Linear elasticity seeks the displacement u with -div(sigma(u)) = f, where sigma(u) = lambda div(u) I + 2 mu eps(u) and eps(u) is the symmetric part of grad(u). Its weak form is the integral of lambda div(u) div(v) + 2 mu eps(u) : eps(v) = f . v. For the test function i of copy a and the trial function j of copy d, with G the gradients of the space, the entry is lambda G(i, a) G(j, d) + mu G(i, d) G(j, a), plus mu G(i, :) . G(j, :) when a = d. So the block (a, d) of the cell matrix is:

```cpp
const fe::ProductSpace<double, 2> product({{&q2, 2}}, fe::Numbering::by_node);
// ... for each cell, each point q of weight w, and the copies a and d:
const int ra = values.row(0, a), rd = values.row(0, d);
K.block(ra, rd, n, n) += w * (lambda * G[q].col(a) * G[q].col(d).transpose() +
                              mu * G[q].col(d) * G[q].col(a).transpose());
if (a == d) K.block(ra, rd, n, n) += w * mu * G[q] * G[q].transpose();
```

The example takes Q2 elements on 4 x 4 quadrangles, lambda = 2 and mu = 1, the exact solution u = (x^2, x y) on the boundary, and f = -div(sigma(u)) = (-(3 lambda + 5 mu), 0). The numbering is by node, so a copy is not a contiguous range. The boundary conditions go through `dof` instead, which works in any numbering. The exact solution is interpolated into the product, and each boundary DOF j of Q2 is constrained in each copy to its value:

```cpp
fe::Vector<double> exact(product.num_dofs());
fe::interpolate(product, 0, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> u) {
  u.row(0) = x.row(0).cwiseProduct(x.row(0));
  u.row(1) = x.row(0).cwiseProduct(x.row(1));
}, exact);
fe::AffineConstraints<double> constraints(product.num_dofs());
for (const fe::Index j : q2.boundary_dofs())
  for (int a = 0; a < 2; ++a) constraints.constrain(product.dof(0, a, j), exact(product.dof(0, a, j)));
constraints.close();

const Eigen::SparseMatrix<double> Ar = fe::reduce(constraints, A);  // symmetric positive definite
const Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt(Ar);
const fe::Vector<double> x = fe::expand(constraints, ldlt.solve(fe::reduce_rhs(constraints, A, b)));
```

The loop is what `fe::constrain_trace(constraints, product, 0, fe::all_copies, f)` of section 35.11 does in one call, with f writing both components. The discrete solution is exact, since u lies in the space: the largest difference with the interpolated solution is 1.4e-15. The same code with the numbering by component, which changes only the construction of the product, gives 1.3e-15, and the displacements of the two numberings at the nodes differ by 5.6e-16.

### 36.7 Views of the components

The function `component(u, field, copy)` returns a view of one copy of a field inside a vector of `num_dofs()` entries, without copying: entry j of the view is the entry `dof(field, copy, j)` of u. The view is an `Eigen::Map` with an inner stride, 1 by component, where the copy is a contiguous segment, and the number of copies by node. It is writable when u is, read-only when u is const, and it stays valid while the data of u stay where they are. The vector u can be a `fe::Vector`, real or complex, or a segment, an `Eigen::Map` or an `Eigen::Ref` of one, which places the product inside a larger system:

```cpp
const fe::ProductSpace<double, 2> product({{&p1, 2}, {&p0, 1}}, fe::Numbering::by_node);  // the mesh of 36.1
fe::Vector<double> u = fe::Vector<double>::LinSpaced(10, 0, 9);  // u_i = i
auto uy = product.component(u, 0, 1);                   // 1, 3, 5, 7: an Eigen::Map with an inner stride of 2
uy *= 10;                                               // writes into u: 10, 30, 50, 70
product.component(u, 1, 0).mean();                      // 8.5, the mean of the pressure (8 + 9) / 2

// A product placed after 3 other unknowns of a larger system: a segment of it
fe::Vector<double> system = fe::Vector<double>::Zero(13);
product.component(system.segment(3, product.num_dofs()), 0, 0).setOnes();  // u_x: entries 3, 5, 7 and 9
```

The function throws `std::invalid_argument` if u does not have `num_dofs()` entries, and if the field or the copy is out of range. A view can be copied into a `fe::Vector` to pass one component to a function of module 3, such as `fe::node_values(space, fe::Vector<double>(view))`.

## 37. Forms and assembly

Module 5 (namespace `fe`, headers `fe/assembly/*.hpp`, CMake target `fe::assembly`, option `FE_ENABLE_ASSEMBLY`, which needs `FE_ENABLE_CONSTRAINTS`) builds matrices and right sides from forms, so that the loops over the cells of sections 26 and 36 are no longer written by hand. A bilinear form is a sum of terms between a test space, which gives the rows, and a trial space, which gives the columns. A linear form is a sum of terms on a test space, with one or several right sides. Each space is a `FunctionSpace` or a `ProductSpace`, a plain space counting as a product of one field with one copy. A term is written either with operators, such as the integral of grad u . grad v, or as a kernel, a function written by the user that fills the local matrix of a cell or a facet. The function `fe::assemble` computes the local matrices and adds them into a storage that the user chooses: a dense matrix, a sparse matrix in either storage order, the arrays of a sparse matrix of the user, triplets, or blocks. The forms are declared in `fe/assembly/forms.hpp`, the assembly in `fe/assembly/assemble.hpp`, the systems in `fe/assembly/system.hpp`, the error norms in `fe/assembly/errors.hpp` and the products without a matrix in `fe/assembly/matrix_free.hpp`, all included by `fe/fe.hpp`.

The terms written with operators integrate over the cells of the mesh of the spaces or of a mesh derived from it, such as its boundary (section 37.9), and the kernels run on the cells, the boundary facets and the interior facets of the mesh of the spaces. Forms between spaces on different meshes are assembled together as a system (section 37.10). The constraints of section 35 are applied either to the assembled system, with `reduce` and `reduce_rhs`, as sections 37.1 to 37.5 do, or during assembly (section 37.8). The error of a discrete function against a known function is measured by the functions of section 37.11. The products with the matrix of a form, and its diagonal, are computed without storing the matrix by the functions of section 37.12. The examples of this section are in `examples/user_guide_assembly_examples.cpp`, with the helper `square(k, shape)` of section 36. Section 38 solves complete problems with these functions on sequences of meshes, and measures their orders of convergence.

### 37.1 A Poisson problem

The problem -laplacian(u) = f on the unit square, with u = x^3 + y^2 on the boundary and f = -6 x - 2, has its exact solution in P3, so the discrete solution is exact. Its weak form asks that the integral of grad u . grad v equal the integral of f v for every v that vanishes on the boundary. The bilinear form a has one term, between the gradients of the test and the trial functions, and the linear form l has one term, between the values of the test functions and the datum f:

```cpp
const fe::Mesh<double, 2> mesh = square(4, fe::Shape::triangle);       // 32 triangles
const fe::FunctionSpace<double, 2> V(mesh, fe::Family::Lagrange, 3);  // 169 DOFs

// a(u, v) = integral of grad u . grad v, l(v) = integral of f v, with f = -6 x - 2
auto a = fe::bilinear_form<double>(V, V, 4);
a.add(fe::Operator::grad, fe::Operator::grad, mesh);
auto l = fe::linear_form<double>(V, 4);
l.add(fe::Operator::value, mesh, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> f) {
  f.row(0) = -6 * x.row(0).array() - 2;
});

Eigen::SparseMatrix<double> A;  // empty: sized 169 x 169 and given the pattern of the forms
fe::Matrix<double> B;           // empty: sized 169 x 1
fe::assemble(a, l, A, B);       // 2569 entries in A

// u = x^3 + y^2 on the boundary, with the constraints of module 4
const auto exact = [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> u) {
  u.row(0) = x.row(0).array().cube() + x.row(1).array().square();
};
fe::AffineConstraints<double> constraints(V.num_dofs());
fe::constrain_trace(constraints, V, exact);
constraints.close();
const Eigen::SparseMatrix<double> Ar = fe::reduce(constraints, A);
const Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt(Ar);
const fe::Matrix<double> u = fe::expand(constraints, ldlt.solve(fe::reduce_rhs(constraints, A, B)));
// the largest difference with the interpolated exact solution: 3.2e-15
```

The function `fe::bilinear_form<Scalar>(test, trial, degree)` returns a `fe::BilinearForm<Scalar, TestSpace, TrialSpace>`, the types of the spaces being deduced, and `fe::linear_form<Scalar>(test, degree, columns = 1)` returns a `fe::LinearForm<Scalar, TestSpace>`. Scalar is the type of the entries of the matrices: T, the real type of the spaces, or `std::complex<T>` (section 37.7). The degree is the degree of exactness of the quadrature rules of every term, on every shape of cell and of facet: 4 integrates exactly the products of the gradients of P3 functions on straight cells. The function `add(test_op, trial_op, mesh, k, colors)` adds the integral over the cells of `mesh` of (A_test v)^T K (A_trial u), where A_test and A_trial are the operators of section 37.2 and K is the material of section 37.3, 1 by default. The linear version `add(test_op, mesh, f, colors, column)` adds the integral of (A_test v)^T f to the right side `column`, 0 by default. Both return the form, so the terms can be chained. The mesh is the mesh of the spaces, or a mesh derived from it by `boundary()` or `entities()` (section 37.9): a mesh of another kind is refused at compile time, and another mesh throws `std::invalid_argument`.

The function `fe::assemble(a, l, A, B)` computes the matrix and the right sides in one pass over the cells, with the same values of the basis functions for both forms. The forms can also be assembled alone, with `fe::assemble(a, A)` and `fe::assemble(l, B)`. Every storage that is empty is first sized, and a sparse matrix is given the pattern of the forms: the couplings of the DOFs of every cell, and of the two cells of every interior facet that a kernel visits. A storage that is not empty is added to (section 37.5). The difference with the interpolated exact solution is 3.2e-15, a rounding error.

A form refers to its spaces and copies nothing, so the spaces, and their mesh, must outlive it. A temporary space is refused at compile time. A form can be moved but not copied, and its functions are const once it is built, so it can be assembled several times and by several threads.

**Colours.** The last argument of `add` selects the cells by their colour (section 17), all the cells when it is empty. Two materials are two terms with their colours. Here the left half of the square has colour 10 and the right half colour 11, with the coefficients 1 and 50:

```cpp
fe::Mesh<double, 2> layers = square(4, fe::Shape::triangle);
for (fe::Index c = 0; c < layers.num_cells(); ++c) {
  double x = 0;  // the largest abscissa of the vertices of the cell
  for (const fe::Index node : layers.cell_nodes(c)) x = std::max(x, layers.nodes()(0, node));
  layers.colors(2)(c) = x <= 0.5 ? 10 : 11;  // the left half has colour 10, the right half 11
}
const fe::FunctionSpace<double, 2> W(layers, fe::Family::Lagrange, 1);
auto layered = fe::bilinear_form<double>(W, W, 2);
layered.add(fe::Operator::grad, fe::Operator::grad, layers, 1.0, {10})
    .add(fe::Operator::grad, fe::Operator::grad, layers, 50.0, {11});
fe::Matrix<double> K;  // dense this time
fe::assemble(layered, K);
// with X the interpolation of u = x: X^T K X = 1 / 2 + 50 / 2 = 25.5
```

### 37.2 Operators

The enumeration `fe::Operator` names the operator applied to the test or the trial functions in a term. Each operator gives a number of components at each point, and its names and components follow those of `CellValues` (section 29). On a plain space, they are the following.

- `value` is the value v, with 1 component for a scalar family and SpaceDim for H(div) and H(curl).
- `grad` is the gradient of a scalar family, with SpaceDim components, tangential on surfaces and wires.
- `div` is the divergence of H(div), with 1 component.
- `curl` is the curl of H(curl), with 1 component in 2D and 3 in 3D.
- `curlS` is grad v x n of a scalar family, with 3 components in space and 1 in the plane, integrated on cells of dimension SpaceDim - 1: a surface, or the boundary or the facets of a volume (section 37.9).
- `hessian` and `laplacian` are the second derivatives of a scalar family, with SpaceDim x SpaceDim components (d^2 v / dx_a dx_b in component SpaceDim a + b) and 1 component, on cells of the dimension of the space.
- `normal_derivative` is grad v . n of a scalar family, and `normal_component` and `tangential_component` are v . n and v - (v . n) n of H(div) and H(curl), integrated on cells of dimension SpaceDim - 1: a surface, or the boundary or the facets of a volume (section 37.9). On a surface, the gradient of module 3 is tangential, so the normal derivative is zero.

On a field with k copies, an operator applies to each copy and the components follow one another, copy after copy: `value` has k times the components of the space, and `grad` has k SpaceDim components, with du_c / dx_a in component SpaceDim c + a. On a vector field, that is a scalar space with SpaceDim copies, five operators act on the field as a whole: `div` with 1 component, `curl` with 1 in 2D and 3 in 3D, `symmetric_gradient` with 3 components in 2D and 6 in 3D, and `normal_component` and `tangential_component` on cells of dimension SpaceDim - 1. The symmetric gradient is the strain in Voigt notation, in the order xx, yy, xy in 2D and xx, yy, zz, yz, xz, xy in 3D, with the engineering shear strains 2 eps_xy and so on, so that the energy density is eps^T C eps with C the stiffness matrix in Voigt notation.

The function `add(test_field, test_op, trial_field, trial_op, mesh, k, colors)` adds a term between two fields of products, and `add(test_field, test_op, mesh, f, colors, column)` a term of a linear form on one field. The elasticity of section 36.6 is one term with the Voigt stiffness, or two terms with the divergence and the strain:

```cpp
const fe::ProductSpace<double, 2> product({{&q2, 2}}, fe::Numbering::by_node);  // Q2 on 4 x 4 quadrangles
const double lambda = 2, mu = 1;

// sigma = C eps in Voigt notation (xx, yy, xy), with the engineering shear strain 2 eps_xy
fe::Matrix<double> C(3, 3);
C << lambda + 2 * mu, lambda, 0,
     lambda, lambda + 2 * mu, 0,
     0, 0, mu;
auto a = fe::bilinear_form<double>(product, product, 4);
a.add(0, fe::Operator::symmetric_gradient, 0, fe::Operator::symmetric_gradient, mesh, C);

// The same with lambda div(u) div(v) + 2 mu eps(u) : eps(v)
fe::Matrix<double> D = fe::Matrix<double>::Zero(3, 3);
D.diagonal() << 2 * mu, 2 * mu, mu;
auto b = fe::bilinear_form<double>(product, product, 4);
b.add(0, fe::Operator::div, 0, fe::Operator::div, mesh, lambda)
    .add(0, fe::Operator::symmetric_gradient, 0, fe::Operator::symmetric_gradient, mesh, D);
```

Both matrices agree with the matrix assembled by hand as in section 36.6, within 1.3e-16 and 2.5e-16 relative to its largest entry. The local rows follow `ProductValues` (section 36.2), so the same form serves both numberings.

The function `add` throws `std::invalid_argument` before anything is assembled if an operator does not apply to the family, the field or the dimension. The message names the operator, the field and the reason:

```cpp
auto wrong = fe::bilinear_form<double>(V, V, 4);  // V: Q2, a scalar space
wrong.add(fe::Operator::div, fe::Operator::div, mesh);
// throws "fe: BilinearForm::add: the operator div does not apply to field 0 (1 copy of a space of dimension 2 in dimension 2): it needs an H(div) space or a vector field (a scalar space without l2_piola, with SpaceDim copies)"
```

### 37.3 Materials

A bilinear term is the integral of (A_test v)^T K (A_trial u), with a components for the test operator and b for the trial operator, so K is a x b at each point. A linear term is the integral of (A_test v)^T f, with f of a x 1. The material K or the datum f is given in one of the following ways.

- A number is the number times the identity, which needs a = b for K and a = 1 for f.
- A matrix (`fe::Matrix<Scalar>`, or any Eigen expression) is a x b for K and a x 1 for f. Its size is checked.
- A function `f(x, values)` receives the points x as a `PointsIn<T, SpaceDim>` of m columns and writes `values`, a `MatrixOut<Scalar>` of m columns. For K, it writes 1 row when a = b, a coefficient times the identity, and a times b rows otherwise, each column holding the a x b matrix of one point in column-major order. For f, it writes a rows.
- A function wrapped in `fe::tensor(f)` writes a times a rows, a full a x a matrix at each point in column-major order, for K when a = b.
- A function `f(cell, x, values)`, with the index of the cell first, is the same with data per cell.

The rows are set to zero before each call. A function is called at the quadrature points of each cell, and it must be callable as const: with several threads (section 37.6), it is called by all of them at once. Here are the four kinds of function, on Q2 over 4 x 4 quadrangles:

```cpp
// A coefficient: 1 row when both operators have the same components (here 2)
auto heat = fe::bilinear_form<double>(V, V, 4);
heat.add(fe::Operator::grad, fe::Operator::grad, mesh, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> k) {
  k.row(0) = 1 + x.row(0).array();
});
// A convection velocity b = (y, -x) between value (1 component) and grad (2): 1 x 2 = 2 rows
auto convection = fe::bilinear_form<double>(V, V, 4);
convection.add(fe::Operator::value, fe::Operator::grad, mesh, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> b) {
  b.row(0) = x.row(1);
  b.row(1) = -x.row(0);
});
// A full tensor: 2 x 2 = 4 rows, column-major, K = [2 0.5; 1 3]
auto anisotropic = fe::bilinear_form<double>(V, V, 4);
anisotropic.add(fe::Operator::grad, fe::Operator::grad, mesh,
                fe::tensor([](fe::PointsIn<double, 2>, fe::MatrixOut<double> k) {
                  k.row(0).setConstant(2);    // K_xx
                  k.row(1).setConstant(1);    // K_yx
                  k.row(2).setConstant(0.5);  // K_xy
                  k.row(3).setConstant(3);    // K_yy
                }));
// A coefficient per cell
const fe::Vector<double> kappa = fe::Vector<double>::LinSpaced(mesh.num_cells(), 1, 16);  // kappa(c) = 1 + c
auto per_cell = fe::bilinear_form<double>(V, V, 4);
per_cell.add(fe::Operator::value, fe::Operator::value, mesh,
             [&kappa](fe::Index cell, fe::PointsIn<double, 2>, fe::MatrixOut<double> k) {
               k.setConstant(kappa(cell));
             });
```

With X, Y and R2 the interpolations of x, y and x^2 + y^2, and 1 the vector of ones, the matrices give X^T H X = 1.5, the integral of 1 + x. The convection matrix gives Cv R2 = 0 to 2.8e-17, since b . grad(x^2 + y^2) = 0, and 1^T Cv X = 0.5, the integral of y. The tensor gives Y^T T X = 1 = K_yx and X^T T Y = 0.5 = K_xy, so the test operator is on the left of K, and it agrees with the constant matrix [2 0.5; 1 3] given directly. The coefficient per cell gives 1^T P 1 = 8.5, the sum of kappa times the areas.

A number with operators of different components throws, since the identity is not defined:

```cpp
wrong.add(fe::Operator::value, fe::Operator::grad, mesh, 2.0);
// throws "fe: BilinearForm::add: a number needs two operators of the same components, and the operators have 1 and 2 components; give a matrix or a function"
```

### 37.4 Kernels

A kernel is a function `kernel(c, local)` written by the user that adds to the local matrix of a cell or a facet. The functions `add_cells(kernel, colors)`, `add_boundary(kernel, colors)` and `add_interior(kernel, colors)` of both forms call it on the cells, the boundary facets and the interior facets of the given colours, all when the list is empty. The context c of a bilinear form, a `fe::BilinearContext`, has the following members.

- `test` and `trial` are the values of the test and trial spaces, a `CellValues` for a plain space and a `ProductValues` for a product, already placed on the points of the rule, on the facet for a facet kernel. When the two spaces are the same object, they are the same values object.
- `cell` is the cell, or the first cell of an interior facet, `facet` is the local facet in that cell (-1 for a cell kernel), and `color` is the colour of the cell or of the facet.
- `test_across`, `trial_across`, `cell_across` and `facet_across` are the values, the cell and the local facet on the other side of an interior facet, at the same points. They are null and -1 elsewhere.

The context of a linear form, a `fe::LinearContext`, has the same members without the trial values. The local matrix is a `MatrixOut<Scalar>`, set to zero before each call. On a cell or a boundary facet, it has the rows of `test.size()` and the columns of `trial.size()`. On an interior facet, its rows are the test functions of the first cell then those of the cell across, and its columns are the trial functions in the same way. For a linear form, it has one column per right side.

A boundary facet has one cell and no neighbour. An interior facet is visited once, from the first cell of `mesh.entity_cells(Dim - 1, f)`, or from the fine side of a hanging facet (section 32), whose coarse side is not visited. A facet shared by three cells or more, which interior kernels do not handle, throws if a kernel selects it. In 1D, the facets are the end points of the lines and their colours are those of the nodes.

The example writes the stiffness of DG1 with a penalty on the jumps across the interior facets, the integral of sigma [u] [v], and a Neumann datum h = x on the boundary through a kernel of a linear form:

```cpp
const fe::FunctionSpace<double, 2> W(mesh, fe::Family::DG, 1);  // 96 DOFs, 3 per triangle of square(4, triangle)
const double sigma = 10;

auto dg = fe::bilinear_form<double>(W, W, 2);
dg.add_cells([](const auto& c, fe::MatrixOut<double> K) {  // the integral of grad u . grad v on the cell
  const auto grad = c.test.grad_bf();
  const auto w = c.test.weights();
  for (int q = 0; q < c.test.num_points(); ++q) K.noalias() += w(q) * grad[q] * grad[q].transpose();
});
dg.add_interior([sigma](const auto& c, fe::MatrixOut<double> K) {  // sigma times the integral of [u] [v]
  const auto& v1 = c.test;          // the first cell
  const auto& v2 = *c.test_across;  // the cell across, at the same points
  const auto phi1 = v1.bf();
  const auto phi2 = v2.bf();
  const auto w = v1.weights();
  fe::Vector<double> jump(v1.size() + v2.size());  // rows: the functions of the first cell, then those across
  for (int q = 0; q < v1.num_points(); ++q) {
    jump << phi1[q].col(0), -phi2[q].col(0);
    K.noalias() += sigma * w(q) * jump * jump.transpose();
  }
});
Eigen::SparseMatrix<double> K;  // the pattern includes the couplings across the interior facets
fe::assemble(dg, K);            // 1008 entries: 32 x 9 in the cells and 2 x 40 x 9 across the 40 interior edges

// A Neumann datum h = x on the boundary
auto l = fe::linear_form<double>(W, 2);
l.add_boundary([](const auto& c, fe::MatrixOut<double> b) {
  const auto phi = c.test.bf();
  const auto w = c.test.weights();
  for (int q = 0; q < c.test.num_points(); ++q) b.col(0) += w(q) * c.test.points()(0, q) * phi[q].col(0);
});
fe::Matrix<double> b;
fe::assemble(l, b);
```

The kernels are generic lambdas, so the same code serves a plain space and a product, and float and double. For u = x + 2 y interpolated into W, which has no jump, u^T K u = 5, the integral of |grad u|^2, and 1^T b = 2, the integral of x over the boundary, where 1 is the interpolation of the constant 1 into W. The basis of DG need not sum to 1, so the sum of the entries of b would not do. The operator terms and the kernels can be mixed in one form, and the kernels of a form on cells share the loop over the cells with its operator terms.

### 37.5 Storages and blocks

Every assembly adds to the storage it is given. The storage is one of the following.

- A dense matrix, `fe::Matrix<Scalar>&`. An empty one is sized and set to zero.
- A sparse matrix, `Eigen::SparseMatrix<Scalar, Options, I>&`, column-major or row-major. An empty one, with no stored entry, is sized, given the pattern of the forms and compressed. One that is not empty must have the right size and contain every entry that the forms reach. This is checked before anything is added, and the message names a missing entry.
- The arrays of a sparse matrix of the user, `Eigen::Map<Eigen::SparseMatrix<Scalar, Options, I>>`, which must hold the pattern already, for example copied from a matrix assembled once. The indices of an outer vector need not be sorted. The map is a temporary, passed by value.
- Triplets, `std::vector<Eigen::Triplet<Scalar, I>>&`, appended to, with the repeated entries kept.
- Blocks, `std::vector<fe::Matrix<Scalar>>&` or `std::vector<Eigen::SparseMatrix<Scalar, Options, I>>&`. An empty vector becomes R x S blocks, block (r, s) at position r S + s, where R and S are the numbers of fields of the test and trial spaces. Each block follows the rules above, with the DOFs of field r of the test space as rows and those of field s of the trial space as columns, counted from the start of each field.
- The right sides are always a dense matrix, `fe::Matrix<Scalar>&`, with `columns()` columns.

The Stokes problem of section 36.4 takes three terms and a datum with forms. The datum f = (-1, -1) is a constant matrix of 2 rows, the components of the 2 copies of the velocity:

```cpp
const fe::ProductSpace<double, 2> product({{&p2, 2}, {&p1, 1}});  // 187 DOFs: u_x, u_y, p
const int velocity = 0, pressure = 1;

// grad(u_a) . grad(v_a) - p div(v) - q div(u) = f . v, with f = (-1, -1)
auto a = fe::bilinear_form<double>(product, product, 4);
a.add(velocity, fe::Operator::grad, velocity, fe::Operator::grad, mesh)
    .add(velocity, fe::Operator::div, pressure, fe::Operator::value, mesh, -1.0)
    .add(pressure, fe::Operator::value, velocity, fe::Operator::div, mesh, -1.0);
auto l = fe::linear_form<double>(product, 4);
l.add(velocity, fe::Operator::value, mesh, fe::Matrix<double>::Constant(2, 1, -1.0));

Eigen::SparseMatrix<double> A;
fe::Matrix<double> B;
fe::assemble(a, l, A, B);  // 187 x 187 with 4721 entries
```

Between the gradients of the velocity, the number 1 is the identity on their 4 components, the derivatives of the two copies, so the term is the sum of grad u_a . grad v_a. With the constraints of section 36.4, set by `constrain_trace` on the field with `fe::all_copies` (section 35.11), the largest difference with the exact solution is 2.1e-12, a rounding error of the indefinite system, as in section 36.4.

The same form gives the four blocks of the system, or triplets, or the CSR arrays of the user:

```cpp
std::vector<Eigen::SparseMatrix<double>> blocks;
fe::assemble(a, blocks);  // 162 x 162 (3204 entries), 162 x 25 (690), 25 x 162 (690), 25 x 25 (137)

std::vector<Eigen::Triplet<double>> triplets;
fe::assemble(a, triplets);  // 7200 triplets

// CSR arrays that hold the pattern, here copied from a matrix assembled once
Eigen::SparseMatrix<double, Eigen::RowMajor> csr;
fe::assemble(a, csr);
std::vector<int> outer(csr.outerIndexPtr(), csr.outerIndexPtr() + csr.rows() + 1);
std::vector<int> inner(csr.innerIndexPtr(), csr.innerIndexPtr() + csr.nonZeros());
std::vector<double> values(inner.size(), 0.0);
fe::assemble(a, Eigen::Map<Eigen::SparseMatrix<double, Eigen::RowMajor>>(csr.rows(), csr.cols(), csr.nonZeros(),
                                                                          outer.data(), inner.data(), values.data()));
// values now holds the entries of a, in the order of the arrays
```

The pattern covers every coupling of the DOFs of a cell, whatever the terms, so the pressure block (1, 1) holds the 137 couplings of P1 with zero values. The block (0, 1) equals the corresponding part of A.

A storage that is not empty is added to, so assembling twice into A gives 2 a. To refill a sparse matrix with the same pattern, as in time stepping or a Newton method, set its values to zero and assemble again. No memory is allocated, and the values stay in the same arrays:

```cpp
A.coeffs().setZero();
fe::assemble(a, A);  // A holds a again
```

A sparse matrix without an entry that the forms reach throws before anything is added, and is left unchanged:

```cpp
Eigen::SparseMatrix<double> diagonal(187, 187);
diagonal.setIdentity();
fe::assemble(a, diagonal);
// throws "fe: assemble: the sparse matrix has no entry (1, 0), which the forms reach; give an empty matrix to have its pattern built"
```

The function `fe::assemble(a, l, A, B)` needs l on the test space of a, the same object, and the same degree for both forms to share the pass over the cells. With different degrees, it assembles them one after the other. A dense matrix or right sides of the wrong size throw, with the size that the forms need.

### 37.6 Threads

The last argument of every `assemble` is a `fe::AssemblyOptions`, whose member `threads` is the number of threads that share the cells: 1 by default, and 0 for one per hardware thread. The threads compute the local matrices of consecutive cells and facets into buffers, and the buffers are added to the storage in the order of the cells. The result is therefore the same as with one thread, to the last bit, whatever the number of threads:

```cpp
const fe::Mesh<double, 2> mesh = square(64, fe::Shape::triangle);     // 8192 triangles
const fe::FunctionSpace<double, 2> V(mesh, fe::Family::Lagrange, 2);  // 16641 DOFs
auto a = fe::bilinear_form<double>(V, V, 4);
a.add(fe::Operator::grad, fe::Operator::grad, mesh).add(fe::Operator::value, fe::Operator::value, mesh);

Eigen::SparseMatrix<double> one, many;
fe::assemble(a, one);
fe::AssemblyOptions options;
options.threads = 0;  // one per hardware thread
fe::assemble(a, many, options);
// the values of one and many are identical
```

Each thread has its own values objects, so the kernels and the material functions are called by several threads at once on different cells. They must not modify shared data without synchronisation. An exception thrown by a kernel or a material function in any thread reaches the caller of `assemble`. The pattern of a sparse matrix is built by one thread, before the local matrices are computed.

### 37.7 Complex scalars

With Scalar = `std::complex<T>`, the matrices, the right sides, the materials and the data are complex, while the spaces stay real. The forms are bilinear: nothing is conjugated, so a complex symmetric material gives a complex symmetric matrix, as time-harmonic problems need. A number or a matrix can be real or complex, and a material function writes a `MatrixOut<std::complex<T>>`. Here is the Helmholtz operator -laplacian(u) - k^2 (1 + i a) u, with the absorption a = x in the right half of the square and a = 0 in the left half:

```cpp
using C = std::complex<double>;
const double k = 3;
auto a = fe::bilinear_form<C>(V, V, 4);
a.add(fe::Operator::grad, fe::Operator::grad, mesh)
    .add(fe::Operator::value, fe::Operator::value, mesh, [k](fe::PointsIn<double, 2> x, fe::MatrixOut<C> m) {
      for (fe::Index q = 0; q < x.cols(); ++q) m(0, q) = -k * k * C(1, x(0, q) > 0.5 ? x(0, q) : 0.0);
    });
Eigen::SparseMatrix<C> A;
fe::assemble(a, A);
```

The matrix equals S - k^2 M - i k^2 D within 1.4e-17, with S, M and D the real stiffness, mass and absorption matrices assembled from real forms. Complex kernels write a `MatrixOut<std::complex<T>>` from the real values of the spaces, and the constraints of section 35.10 apply to the result.

### 37.8 Constraints during assembly

The constraints of section 35 can be applied while the local matrices are added, rather than to the assembled system. Each entry of a local matrix is then condensed at once: an entry in the row or the column of a constrained unknown goes to the rows and the columns of its masters, and the values g of the constraints go to the right sides. The matrix of the forms is never built, so the memory holds only the system that is solved. Two functions of `fe/assembly/assemble.hpp` take the constraints and a method:

```cpp
fe::assemble(a, l, constraints, method, A, B, options);  // the matrix and its right sides
fe::assemble(a, constraints, method, A, options);        // the matrix alone, for homogeneous constraints
```

The method is a `fe::ConstraintMethod`. With `fe::ConstraintMethod::reduction`, A and B are those of `fe::reduce` and `fe::reduce_rhs` (section 35.3), C^H A C and C^H (B - A g), whose rows and columns are the free unknowns, free unknown r being `constraints.free_dofs()[r]`. With `fe::ConstraintMethod::elimination`, they are those of `fe::eliminate` (section 35.4): the size and the numbering of the space are kept, the row and the column of each constrained unknown i hold only its diagonal entry d_i, and B_i is d_i g_i. The constraints must be closed and must have one unknown per DOF of the space of the forms. The bilinear form has the same space for its test and its trial functions, so the system is square, and the linear form is on that space. The options, the storages, the threads and the two passes for forms of different degrees are those of sections 37.1 to 37.6.

The Poisson problem of section 37.1 is solved by both methods, with its forms and its constraints:

```cpp
Eigen::SparseMatrix<double> Ar;
fe::Matrix<double> Br;
fe::assemble(a, l, constraints, fe::ConstraintMethod::reduction, Ar, Br);  // 121 x 121, 1573 entries
const Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> reduced(Ar);
const fe::Matrix<double> u = fe::expand(constraints, reduced.solve(Br));

Eigen::SparseMatrix<double> Ae;
fe::Matrix<double> Be;
fe::assemble(a, l, constraints, fe::ConstraintMethod::elimination, Ae, Be);  // 169 x 169, 1621 entries
const Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> eliminated(Ae);
fe::Matrix<double> v = eliminated.solve(Be);
fe::distribute(constraints, v);  // the share of the masters: nothing here, since no constraint has one
// the largest differences with the interpolated exact solution: 3.2e-15 for u and for v
```

Both systems are those of module 4 applied to the matrix and the right side of section 37.1, within 4.4e-16. An empty sparse storage gets the pattern of the condensed system: the couplings of the unknowns of each cell after condensation, which include those that the masters create, and, for the elimination, the diagonal entry of every constrained unknown. A constrained row or column of Ae therefore holds one entry, while `fe::eliminate` keeps the entries that it clears as explicit zeros. Ae has 1621 entries, the 1573 of the reduced matrix and the diagonal entries of the 48 constrained unknowns, while the matrix of module 4 keeps the 2569 entries of the matrix of the forms.

Every storage of section 37.5 can receive a constrained system. A filled sparse matrix or map must hold the entries of the condensed system, and a first call into an empty `Eigen::SparseMatrix` gives that pattern. Blocks are those of the fields in the numbering of the output, so with the reduction each block has the free unknowns of its fields. The Stokes problem of section 37.5 has its velocity given on the boundary and its pressure set to zero at the origin, `corner` being the unknown of the pressure there:

```cpp
fe::AffineConstraints<double> walls(product.num_dofs());
fe::constrain_trace(walls, product, velocity, fe::all_copies, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> g) {
  g.row(0) = x.row(1).cwiseProduct(x.row(1));  // u_x = y^2
  g.row(1) = x.row(0).cwiseProduct(x.row(0));  // u_y = x^2
});
walls.constrain(corner, 0.0);  // p(0, 0) = 0
walls.close();

std::vector<Eigen::SparseMatrix<double>> blocks;  // (velocity, velocity), (velocity, pressure), ...
fe::Matrix<double> F;
fe::assemble(stokes, load, walls, fe::ConstraintMethod::reduction, blocks, F);
// blocks of 98 x 98 (1620 entries), 98 x 24 (438), 24 x 98 (438) and 24 x 24 (130); F has 122 rows
```

The velocity has 162 DOFs, 64 of them on the boundary, and the pressure has 25 DOFs, one of them constrained, so the blocks have 98 and 24 rows and F has 122 rows. The four blocks are those of the reduced matrix assembled into an `Eigen::SparseMatrix`, to the bit, and the block of the pressures holds explicit zeros, as in section 37.5.

**The diagonal of the elimination.** The diagonal d_i of a constrained unknown i is the sum of the entries (i, i) of the local matrices of the call, which is A_ii. Where it is zero, d_i is the mean of the moduli of the non-zero diagonal entries of the call, 1 if there is none, as `fe::eliminate` does. The equation of the pressure of Stokes has no diagonal term, so the constrained pressure at the corner gets the mean of the diagonal of the velocity:

```cpp
Eigen::SparseMatrix<double> E;
fe::Matrix<double> H;
fe::assemble(stokes, load, walls, fe::ConstraintMethod::elimination, E, H);
const Eigen::SparseLU<Eigen::SparseMatrix<double>> lu(E);
fe::Matrix<double> x = lu.solve(H);
fe::distribute(walls, x);
// E.coeff(corner, corner) = 3.95, and the error is 1.9e-12
```

**Several calls.** Several calls into the same storage add up, as without constraints. With the reduction, the sum is the system of the sum of the forms, exactly. With the elimination, each call adds its own d_i, and d_i g_i to the right sides, so the sum equals one call on the sum of the forms as long as no call replaces a zero diagonal by the mean. The solution does not depend on the diagonal anyway, since the row of a constrained unknown says d_i x_i = d_i g_i and its column is cleared: a call that replaces a zero diagonal only changes the conditioning. A call whose constraints have values g must receive the right sides, since it adds its share of the lifting -A g. A matrix without a load, such as the terms of a second form, is therefore assembled with a linear form without terms, `fe::linear_form<double>(V, degree)`, and the same right sides.

**The matrix alone.** The function without right sides does not use the values g, so it suits homogeneous constraints and eigenvalue problems. The reduction is the method of eigenvalue problems, since the elimination adds an eigenvalue d_i(K) / d_i(M) for each constrained unknown (section 35.5). Here are the eigenvalues of the Laplacian on the unit square with u = 0 on the boundary, in P2 on the square cut into 8 x 8 pairs of triangles:

```cpp
fe::AffineConstraints<double> zero(V.num_dofs());  // V: P2, 289 DOFs
fe::constrain_trace(zero, V, [](fe::PointsIn<double, 2>, fe::MatrixOut<double> g) { g.setZero(); });
zero.close();
fe::Matrix<double> K, M;
fe::assemble(stiffness, zero, fe::ConstraintMethod::reduction, K);  // 225 x 225
fe::assemble(mass, zero, fe::ConstraintMethod::reduction, M);
const Eigen::GeneralizedSelfAdjointEigenSolver<fe::Matrix<double>> dirichlet(K, M);
// the two lowest eigenvalues: 19.7436 and 49.388, with the relative errors 2.3e-4 and 8.1e-4
```

The two lowest eigenvalues of the continuous problem are 2 pi^2 = 19.739 and 5 pi^2 = 49.348, the second one double.

**Complex scalars.** With complex scalars, the rows take the conjugates of the coefficients, as in section 35.10, so a Hermitian form gives a Hermitian system. The Floquet-Bloch conditions u(x + 1, y) = exp(i theta_x) u(x, y) and u(x, y + 1) = exp(i theta_y) u(x, y) are two periodic conditions with complex factors, on the sides coloured as in section 35.8. The forms are the stiffness and the mass with Scalar = `std::complex<double>`:

```cpp
using Complex = std::complex<double>;
const double theta_x = 0.7, theta_y = 0.4;
fe::AffineConstraints<Complex> bloch(V.num_dofs());
fe::constrain_periodic(bloch, V, {2}, {4}, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> y) {
  y = x;
  y.row(0).array() -= 1;  // x = 1 onto x = 0
}, std::polar(1.0, theta_x));
fe::constrain_periodic(bloch, V, {3}, {1}, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> y) {
  y = x;
  y.row(1).array() -= 1;  // y = 1 onto y = 0
}, std::polar(1.0, theta_y));
bloch.close();
fe::Matrix<Complex> Kb, Mb;
fe::assemble(complex_stiffness, bloch, fe::ConstraintMethod::reduction, Kb);  // 256 x 256, Hermitian
fe::assemble(complex_mass, bloch, fe::ConstraintMethod::reduction, Mb);
const Eigen::GeneralizedSelfAdjointEigenSolver<fe::Matrix<Complex>> waves(Kb, Mb);
// the two lowest eigenvalues: 0.65 and 31.3401, with the relative errors 4.1e-7 and 2.6e-4
```

The matrix Kb differs from its adjoint by 4.4e-16. The lowest eigenvalue of the continuous problem is theta_x^2 + theta_y^2 = 0.65, the Bloch wave exp(i (theta_x x + theta_y y)), and the next one is (theta_x - 2 pi)^2 + theta_y^2 = 31.33.

**Threads and errors.** The entries are condensed where the buffers of the threads are added, in the order of the cells, so the result is the same for any number of threads, to the bit. The function throws `std::invalid_argument`, before it writes anything, if the constraints are not closed, if they do not have one unknown per DOF of the space, and for the errors of the storages and the right sides of section 37.5. The constraints of the Stokes product with the forms of the Poisson problem give:

```cpp
fe::assemble(a, l, walls, fe::ConstraintMethod::reduction, wrong, none);  // walls: the 187 unknowns of Stokes
// throws "fe: assemble: the constraints have 187 unknowns, and the spaces of the forms have 169 and 169 DOFs", and
// writes nothing
```

### 37.9 Integration meshes

The mesh given to `add`, called the domain below, is either the mesh of the spaces or a `fe::DerivedMesh` made from it by `fe::boundary` or `fe::entities` (section 22). The derived meshes give the following terms.

- `boundary(mesh)` gives boundary terms. Its cells are the boundary facets, oriented outwards, so its normal is the outward normal of the volume.
- `entities<Dim - 1>(mesh)` gives one-sided terms on every facet. Each facet is integrated once, from the first of its cells, with the normal of the facet in its reference orientation (section 22), whose direction on an interior facet is therefore arbitrary.
- `entities<1>(mesh)` gives wires, such as the edges of a volume mesh, and `entities<0>(mesh)` gives the vertices, where the integral of a function is its value.

The cells of a derived mesh keep the colours of their source entities, so the colours of the boundary facets select parts of the boundary, as the colours of the cells select parts of the mesh.

Each space of a term lives either on the domain itself, such as a space on `gamma.mesh`, or on the mesh that the domain was made from. A space on the source mesh is evaluated in the source cell of each cell of the domain, `link.cell`. When the facet of the source cell has the parametrisation of the cell of the domain, the values are those of the rule of the facet, as for a kernel on the boundary. Otherwise, as on a facet that the boundary reverses to orient it outwards, they are computed at the points that `fe::source_points` maps into the source cell. The weights of the rule are those of the cells of the domain, and the normal operators use the normal of the cells of the domain (`Mesh::normals`). The test and the trial spaces may live on different meshes, such as a multiplier on the boundary against a volume space, and section 37.10 assembles such forms together.

The normal operators, `normal_derivative`, `normal_component` and `tangential_component`, and `curlS` need a normal, so their domain has cells of dimension SpaceDim - 1: a surface, or the boundary or the facets of a volume. On the boundary of a volume, `normal_derivative` is grad v . n of the volume function, which is not zero as on a surface, and `curlS` is grad v x n, the surface curl of its trace.

The Poisson problem of section 37.1 has here the Robin condition du/dn + u = g on the boundary, which adds the integral of u v over the boundary to the bilinear form and the integral of g v to the linear form. The sides of the square are coloured 1 to 4 as in section 37.8, and the normal derivative of u = x^3 + y^2 is 0 on y = 0 and on x = 0, 3 on x = 1 and 2 on y = 1, so g has one term per side:

```cpp
fe::Mesh<double, 2> mesh = square(4, fe::Shape::triangle);
colour_sides(mesh);                                              // 1 on y = 0, 2 on x = 1, 3 on y = 1, 4 on x = 0
const fe::DerivedMesh<double, 1, 2> gamma = fe::boundary(mesh);  // 16 segments, with the colours of the sides
const fe::FunctionSpace<double, 2> V(mesh, fe::Family::Lagrange, 3);
auto a = fe::bilinear_form<double>(V, V, 6);
a.add(fe::Operator::grad, fe::Operator::grad, mesh).add(fe::Operator::value, fe::Operator::value, gamma);
auto l = fe::linear_form<double>(V, 6);
l.add(fe::Operator::value, mesh, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> f) {
  f.row(0) = -6 * x.row(0).array() - 2;
});
// g = du/dn + u, du/dn being 0 on y = 0 and x = 0, 3 x^2 = 3 on x = 1, and 2 y = 2 on y = 1
const double flux[] = {0, 0, 3, 2, 0};  // by colour
for (int side = 1; side <= 4; ++side)
  l.add(fe::Operator::value, gamma, [exact, dn = flux[side]](fe::PointsIn<double, 2> x, fe::MatrixOut<double> g) {
    exact(x, g);
    g.array() += dn;
  }, {side});
Eigen::SparseMatrix<double> A;
fe::Matrix<double> B;
fe::assemble(a, l, A, B);  // 2569 entries in A
const Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt(A);
const fe::Vector<double> u = ldlt.solve(B).col(0);
// the largest difference with the interpolated exact solution: 1.6e-14
```

The degree 6 integrates exactly the products of two P3 functions on the boundary, and the matrix is symmetric and positive definite without constraints, so the solution is exact. The two forms have terms on two domains, the square and its boundary, and one pass over the cells of both gives the matrix and the right side.

**Fluxes.** A linear form with `normal_derivative` on the boundary gives the flux of a solution, the integral of du/dn, as a dot product. With one column per side and the colours, the same form gives the flux through each side:

```cpp
auto outflow = fe::linear_form<double>(V, 2, 5);
outflow.add(fe::Operator::normal_derivative, gamma, 1.0);  // column 0: the whole boundary
for (int side = 1; side <= 4; ++side) outflow.add(fe::Operator::normal_derivative, gamma, 1.0, {side}, side);
fe::Matrix<double> F;
fe::assemble(outflow, F);
const fe::Vector<double> fluxes = F.transpose() * u;  // 5, then 5.3e-15, 3, 2 and 9.8e-15
```

The total flux is the integral of the Laplacian of u, 6 x + 2, over the square, which is 5, and the fluxes through the sides are 0, 3, 2 and 0.

**Points.** The cells of `entities<0>(mesh)` are the vertices, where a rule has one point of weight 1. A linear form on them gives the values of the test functions at the vertices, so point loads and point evaluations need no kernel:

```cpp
const fe::DerivedMesh<double, 0, 2> vertices = fe::entities<0>(mesh);
auto at_vertices = fe::linear_form<double>(V, 0);
at_vertices.add(fe::Operator::value, vertices, 1.0);
fe::Matrix<double> P;
fe::assemble(at_vertices, P);
const double sum = P.col(0).dot(u);  // the sum of u over the 25 vertices: 17.1875
```

**The mixed Poisson problem.** The mixed form of the Poisson problem has the unknowns sigma = -grad u in RT and u in DG. Its equations are (sigma, tau) - (u, div tau) = -<u_D, tau . n> and (div sigma, v) = (f, v), so the Dirichlet datum u_D enters the linear form through the normal component of the test functions tau on the boundary. With u = x^2 + y^2, sigma = -2 x is in RT1 and f = -4:

```cpp
fe::SpaceOptions piola;
piola.l2_piola = true;
const fe::FunctionSpace<double, 2> rt(mesh, fe::Family::RT, 1), dg(mesh, fe::Family::DG, 1, piola);
const fe::ProductSpace<double, 2> mixed({{&rt}, {&dg}});  // field 0: sigma; field 1: u
auto m = fe::bilinear_form<double>(mixed, mixed, 4);
m.add(0, fe::Operator::value, 0, fe::Operator::value, mesh)
    .add(0, fe::Operator::div, 1, fe::Operator::value, mesh, -1.0)
    .add(1, fe::Operator::value, 0, fe::Operator::div, mesh);
auto r = fe::linear_form<double>(mixed, 4);
r.add(1, fe::Operator::value, mesh, -4.0)
    .add(0, fe::Operator::normal_component, gamma, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> g) {
      g.row(0) = -x.colwise().squaredNorm();  // -u_D
    });
Eigen::SparseMatrix<double> M;
fe::Matrix<double> R;
fe::assemble(m, r, M, R);  // 272 unknowns
const Eigen::SparseLU<Eigen::SparseMatrix<double>> lu(M);
const fe::Vector<double> x = lu.solve(R).col(0);
// sigma equals the interpolation of -2 x within 1.8e-15, and u its L2 projection on DG1 within 6.9e-17
```

Since sigma is in RT1 and the divergence of RT1 is DG1, the discrete sigma is exact and the discrete u is the L2 projection of u on DG1, which the example computes apart with the mass matrix of DG1.

**Errors.** Besides the errors of section 37.2, `add` throws `std::invalid_argument` if a space neither lives on the domain nor on a mesh of higher dimension that the domain derives from, if the link of a derived mesh has no local entity per cell (a mesh made by `submesh` is not a domain), and if a cell of the link is not a cell of the mesh of the space. It cannot check that the domain was made from the mesh of the space rather than from another mesh with as many cells, which is a requirement of the user: such a domain gives wrong integrals, or an error of `source_points` during assembly if a cell of the link does not contain the cell of the domain. The domain must outlive the form, and a temporary domain is refused at compile time. A normal operator on the vertices gives:

```cpp
a.add(fe::Operator::normal_derivative, fe::Operator::value, vertices);
// throws "fe: BilinearForm::add: the operator normal_derivative does not apply to field 0 (1 copy of a space of dimension 2 in dimension 2, integrated on cells of dimension 0): it needs a scalar family without l2_piola, integrated on lines in the plane or surfaces in space"
```

The kernels of section 37.4 stay on the mesh of the spaces: they cover the cells, the boundary facets and the interior facets, with values on both sides of an interior facet, which a derived mesh does not give.

### 37.10 Systems

A form between spaces on different meshes, such as a multiplier on the boundary against a volume space, is one block of a larger system. The class `fe::System<T, SpaceDim>` of `fe/assembly/system.hpp`, included by `fe/fe.hpp`, numbers spaces and products one after the other, and `fe::assemble` places the forms between them at the offsets of their spaces. A system keeps the addresses of its members, which must outlive it, and copies nothing; it can be moved, not copied. Its functions are the following.

- `add(space)` adds a `FunctionSpace` or a `ProductSpace` of any dimension at the end and returns its index, the member. It throws `std::invalid_argument` if the object is already a member, and a temporary is refused at compile time.
- `num_members()` and `num_dofs()` give the number of members and of unknowns.
- `offset(member)` and `size(member)` give the first unknown of a member and its number of unknowns: member k holds the unknowns `offset(k)` to `offset(k) + size(k) - 1`, in its own numbering.
- `num_blocks()` gives the number of fields of all the members, a plain space being one field, and `first_block(member)` the block of the first field of a member. These are the blocks of a vector of blocks (section 37.5).

The Poisson problem of section 37.1 can impose u = u_D on the boundary by a multiplier lambda, in P3 on the boundary mesh, rather than by constraints. The equations are the integral of grad u . grad v plus that of lambda v on the boundary, equal to the integral of f v, and the integral of mu u on the boundary, equal to that of mu u_D. The functions `exact` and `source` write u_D = x^3 + y^2 and f = -6 x - 2, as in section 37.1:

```cpp
const fe::Mesh<double, 2> mesh = square(4, fe::Shape::triangle);
const fe::DerivedMesh<double, 1, 2> gamma = fe::boundary(mesh);
const fe::FunctionSpace<double, 2> V(mesh, fe::Family::Lagrange, 3);          // 169 DOFs
const fe::FunctionSpace<double, 1, 2> M(gamma.mesh, fe::Family::Lagrange, 3);  // the multiplier: 48 DOFs
fe::System<double, 2> system;
system.add(V);  // member 0: unknowns 0 to 168
system.add(M);  // member 1: unknowns 169 to 216

auto a = fe::bilinear_form<double>(V, V, 4);
a.add(fe::Operator::grad, fe::Operator::grad, mesh);
auto b = fe::bilinear_form<double>(M, V, 6);  // rows in M, columns in V: the integral of mu u on the boundary
b.add(fe::Operator::value, fe::Operator::value, gamma);
auto bt = fe::bilinear_form<double>(V, M, 6);
bt.add(fe::Operator::value, fe::Operator::value, gamma);
auto f = fe::linear_form<double>(V, 4);
f.add(fe::Operator::value, mesh, source);  // f = -6 x - 2
auto g = fe::linear_form<double>(M, 6);
g.add(fe::Operator::value, gamma, exact);  // u_D

Eigen::SparseMatrix<double> A;  // [A B^T; B 0], with the pattern of the three forms
fe::Matrix<double> B;
fe::assemble(system, {a, b, bt}, {f, g}, A, B);  // 217 x 217, 3769 entries
const Eigen::SparseLU<Eigen::SparseMatrix<double>> lu(A);
const fe::Matrix<double> x = lu.solve(B);
const fe::Vector<double> u = x.col(0).head(V.num_dofs());  // the multiplier is x.col(0).tail(M.num_dofs())
// u differs from the solution with constraints by 2.0e-14, and from the exact solution by 2.0e-14
```

The trace of V on the boundary is M, so the multiplier imposes u = u_D exactly where u_D is a trace of P3, as here, and the solution is that of section 37.1 with constraints.

The function `fe::assemble(system, forms, loads, A, B, options)` takes the bilinear forms and the linear forms as two lists between braces. Their forms have different types, so the lists hold `fe::BilinearFormRef<Scalar, T, SpaceDim>` and `fe::LinearFormRef<Scalar, T, SpaceDim>`, to which every form converts implicitly and which keep its address without copying it. Scalar comes from B and T and SpaceDim from the system, so the forms convert without deduction. The system finds the members of each form by the addresses of its spaces, and places its local matrices at their offsets. Each form keeps its own domains and its own degree. A pair of members without a form gives a zero block, without entries in the pattern of a sparse matrix, and a pair with several forms gets their sum. The storages are those of section 37.5, square with num_dofs() rows, and a vector of blocks has num_blocks() x num_blocks() blocks:

```cpp
std::vector<Eigen::SparseMatrix<double>> blocks;
fe::Matrix<double> B2;
fe::assemble(system, {a, b, bt}, {f, g}, blocks, B2);
// blocks of 169 x 169 (2569 entries), 169 x 48 (600), 48 x 169 (600) and 48 x 48 (no entry)
```

B has num_dofs() rows and the columns of the linear forms, which must all have the same number of columns. Without a linear form, the list is `{}` and B has no column. A linear form whose space is both the test and the trial space of a bilinear form of the same degree is assembled in the same pass as the first such form, as `fe::assemble(a, l, A, B)` does; the other forms are assembled one after the other. The threads are those of section 37.6, and the result does not depend on their number.

**Constraints.** The same function with constraints and a method, `fe::assemble(system, forms, loads, constraints, method, A, B, options)`, applies constraints on the whole system during assembly, as in section 37.8. The constraints have num_dofs() unknowns, and those of a member are set with the offset of the member as the argument `first` of the functions of module 4, such as `fe::constrain_trace(constraints, V, u_D, colors, system.offset(0))`. Without a linear form, B has no column and the values g of the constraints are not used.

**When to use a system.** A system is needed only when the spaces live on different meshes. A single space or a single product is assembled directly, and a product is the better choice when its fields share a mesh: the mixed Poisson problem of section 37.9, as a system of rt and dg with three forms, gives the same matrix and right side, but the pattern of the product also holds the block of u and v of each cell, where the system has no form.

**Errors.** The function throws `std::invalid_argument`, before it writes anything, if a space of a form is not a member, if the linear forms do not have the same number of columns, if the constraints do not have num_dofs() unknowns, and for the errors of section 37.5. A form on a space that is not a member gives:

```cpp
fe::assemble(system, {a, w}, {f}, wrong, none);  // w on a P1 space W, which is not a member
// throws "fe: assemble: the test space of form 1 is not a member of the system", and writes nothing
```

### 37.11 Error norms

The functions `fe::error_norm` and `fe::cell_errors` of `fe/assembly/errors.hpp`, included by `fe/fe.hpp`, measure the error of a discrete function against a function that the user knows, such as an exact solution. Given an operator A of section 37.2, the function u_h of coefficients x in a space or in a field of a product, and the values of A u, `error_norm` returns the L2 norm of A u_h - A u over the cells of a domain, the square root of the integral of |A u_h - A u|^2, and `cell_errors` writes the square of that norm on each cell. On each cell, A u_h is computed at the points of the rule as the forms compute their test functions, with the same Jacobians, Piola transforms, normals and engineering shears. The datum A u is subtracted, and the cell gets the sum over its points of the weight times the squared modulus of the difference. The functions build no matrix and make one pass over the cells. They are the following.

- `error_norm(space, x, op, domain, exact, degree, colors, options)` returns the norm on a `FunctionSpace`.
- `error_norm(product, x, field, op, domain, exact, degree, colors, options)` returns the norm on field `field` of a `ProductSpace`, as `add(field, op, ...)` of the forms does. On a field with copies, the components of the operator follow one another copy after copy.
- `cell_errors(space, x, op, domain, exact, degree, squares, colors, options)` and `cell_errors(product, x, field, op, domain, exact, degree, squares, colors, options)` write into `squares` the square of the error of each cell of the domain, and 0 for a cell whose colour is not selected. The vector `squares` has one entry per cell of the domain, and its entries add up to the square of `error_norm` with the same arguments.

The arguments are those of a term of a linear form, with the coefficients in addition.

- The vector x holds the coefficients of every DOF of the space or of the product, constrained or not. It is a `fe::Vector<T>`, or a `fe::Vector<std::complex<T>>` for complex coefficients, and it is read through a view, so a column of a matrix or a block of a vector, such as `x.head(n)`, is read without copy. The result is real in both cases.
- The operator `op` is one of section 37.2, with the checks of `add` of the forms. The operators `normal_derivative`, `normal_component` and `tangential_component` need a domain of dimension SpaceDim - 1.
- The domain is the mesh of the space or a mesh derived from it by `boundary` or `entities`, with the rules of section 37.9, and the rule is that of its cells.
- The argument `exact` gives A u as the datum of a linear form (section 37.3). A number needs an operator of 1 component, a matrix has the components of the operator as rows and 1 column, and a function f(x, values) or f(cell, x, values) writes one row per component at each point. A function with the cell first receives the index of the cell of the domain, and a function must be callable as const, since several threads call it at once.
- The degree of the rule must be given, as for the forms. It should exceed twice the degree of the space, since the squared error is not a polynomial.
- The argument `colors` selects the cells of the domain by their colours, all of them when it is empty, and `options` gives the number of threads (section 37.6). Both may be omitted.

The library does not differentiate the function of the user: for the operator `grad`, the datum is grad u, for `div`, it is div u, and for `symmetric_gradient`, it is the strain in Voigt notation. In the examples below, u = cos(pi x) cos(pi y) on the unit square, whose normal derivative vanishes on the boundary, and the functions `exact` and `gradient` write u and grad u. The discrete function is the interpolant of u in P2, so the errors are those of the interpolation:

```cpp
fe::Mesh<double, 2> mesh = square(8, fe::Shape::triangle);
colour_sides(mesh);                                                    // 1 on y = 0, 2 on x = 1, 3 on y = 1, 4 on x = 0
const fe::FunctionSpace<double, 2> V(mesh, fe::Family::Lagrange, 2);  // 289 DOFs
const fe::Vector<double> u = fe::interpolate(V, exact);

// The L2 error, the H1 seminorm and the H1 norm
const double l2 = fe::error_norm(V, u, fe::Operator::value, mesh, exact, 8);    // 5.47e-04
const double h1 = fe::error_norm(V, u, fe::Operator::grad, mesh, gradient, 8);  // 3.36e-02
const double full = std::hypot(l2, h1);                                          // 3.36e-02
// A relative error: the norm of u is the error of the zero function
const double norm = fe::error_norm(V, fe::Vector<double>::Zero(V.num_dofs()), fe::Operator::value, mesh, exact, 8);
const double relative = l2 / norm;  // the norm is 0.5, and the relative error 1.09e-03
// The norms of u_h and of its gradient: the datum 0, or a zero matrix for an operator of 2 components
const double size = fe::error_norm(V, u, fe::Operator::value, mesh, 0.0, 8);                              // 0.499939
const double energy = fe::error_norm(V, u, fe::Operator::grad, mesh, fe::Matrix<double>::Zero(2, 1), 8);  // 2.22142
```

The H1 norm is the hypot of the L2 norms of the error and of its gradient, one call per operator. The norm of u is the error of the function whose coefficients are all 0, so a relative error needs no other function. The datum 0 gives the norm of A u_h itself. It is a number, which needs an operator of 1 component, so the norm of the gradient takes a zero matrix of 2 rows. The two norms of u_h are close to those of u, 1/2 and pi / sqrt(2) = 2.22144.

**Complex coefficients.** Complex coefficients are measured against a datum that may be complex, such as a function that writes a `fe::MatrixOut<std::complex<double>>`, or real. The squared modulus of the complex difference is integrated, so the error is the hypot of the errors of the real and the imaginary parts. Here w = exp(i pi x) cos(pi y), which the function `wave` writes, has the real part u, and the function `imaginary` writes its imaginary part sin(pi x) cos(pi y):

```cpp
using Complex = std::complex<double>;
const fe::Vector<double> s = fe::interpolate(V, imaginary);
fe::Vector<Complex> w(V.num_dofs());
w.real() = u;
w.imag() = s;
const double complex_l2 = fe::error_norm(V, w, fe::Operator::value, mesh, wave, 8);  // 7.73e-04
// the hypot of l2 and of fe::error_norm(V, s, fe::Operator::value, mesh, imaginary, 8), to rounding
```

**Products.** On a product, the field comes after x, as in the forms. The velocity v = (du/dy, -du/dx), which the function `velocity` writes, has no divergence. It is interpolated into the velocity of Taylor-Hood P2-P1, and u into its pressure:

```cpp
const fe::FunctionSpace<double, 2> p1(mesh, fe::Family::Lagrange, 1);
const fe::ProductSpace<double, 2> th({{&V, 2}, {&p1, 1}});  // 659 DOFs
fe::Vector<double> x(th.num_dofs());
fe::interpolate(th, 0, velocity, x);
fe::interpolate(th, 1, exact, x);
const double velocity_l2 = fe::error_norm(th, x, 0, fe::Operator::value, mesh, velocity, 8);  // 2 rows: 2.43e-03
const double pressure_l2 = fe::error_norm(th, x, 1, fe::Operator::value, mesh, exact, 8);     // 1.56e-02
const double divergence = fe::error_norm(th, x, 0, fe::Operator::div, mesh, 0.0, 8);          // 1.09e-01
```

The divergence of v is 0, so the datum 0 gives the norm of the divergence of v_h, which the interpolation does not keep at 0. An H(div) norm is the hypot of the L2 norms of the error and of its divergence. Here grad u is interpolated into RT1, and the function `laplacian` writes div grad u = -2 pi^2 u:

```cpp
const fe::FunctionSpace<double, 2> rt(mesh, fe::Family::RT, 1);
const fe::Vector<double> sigma = fe::interpolate(rt, gradient);
const double sigma_l2 = fe::error_norm(rt, sigma, fe::Operator::value, mesh, gradient, 8);  // 1.41e-02
const double sigma_div = fe::error_norm(rt, sigma, fe::Operator::div, mesh, laplacian, 8);  // 9.84e-02
const double hdiv = std::hypot(sigma_l2, sigma_div);                                        // 9.95e-02
```

**Derived meshes.** On a derived mesh, the error is that of the trace of the space, or of a normal operator, as in the forms. The boundary mesh has the colours of the sides, which select the side x = 1. A space on the boundary mesh itself is measured on that mesh. The trace of P2 is P2 on each segment, and the interpolant of u in P2 on the boundary mesh is the trace of its interpolant in V, since they share their nodes, so both give the same error:

```cpp
const fe::DerivedMesh<double, 1, 2> gamma = fe::boundary(mesh);  // 32 segments, with the colours of the sides
const double trace = fe::error_norm(V, u, fe::Operator::value, gamma, exact, 8);           // 4.91e-04
const double side = fe::error_norm(V, u, fe::Operator::value, gamma, exact, 8, {2});       // x = 1: 2.46e-04
const double flux = fe::error_norm(V, u, fe::Operator::normal_derivative, gamma, 0.0, 8);  // 9.81e-02
// The same trace as a function of P2 on the boundary mesh
const fe::FunctionSpace<double, 1, 2> M(gamma.mesh, fe::Family::Lagrange, 2);  // 64 DOFs
const double on_gamma = fe::error_norm(M, fe::interpolate(M, exact), fe::Operator::value, gamma.mesh, exact, 8);
// on_gamma is the error of the trace, 4.91e-04
```

The four sides have the same error, by symmetry, so the side x = 1 has half of the norm on the whole boundary. The normal derivative of u is 0, so the datum 0 gives the norm of the normal derivative of u_h.

**Errors of the cells.** The squares of the cells serve as error indicators, for adaptive refinement (section 23). Here the cells whose squares exceed a tenth of the largest one are refined:

```cpp
fe::Vector<double> squares(mesh.num_cells());
fe::cell_errors(V, u, fe::Operator::grad, mesh, gradient, 8, squares);
std::vector<fe::Index> marked;
for (fe::Index c = 0; c < mesh.num_cells(); ++c)
  if (squares(c) > 0.1 * squares.maxCoeff()) marked.push_back(c);
const fe::Refinement<double, 2, 2> finer = fe::refine(mesh, marked, fe::Conformity::conforming);
// the squares add up to h1^2 within 4.4e-16; 112 of the 128 cells are marked, and finer.mesh has 492 cells
```

The error of this smooth function is spread over the square, so most cells are marked. An exact solution is rarely known where refinement is needed. The user then writes an a posteriori estimator, and `cell_errors` serves to check it on problems whose solution is known.

**Threads and accuracy.** The threads share the cells, as for the assembly. Each cell has its own square, and `error_norm` sums the squares in the order of the cells, so its result is the same for any number of threads, to the bit:

```cpp
fe::AssemblyOptions parallel;
parallel.threads = 0;  // every hardware thread
const double h1_parallel = fe::error_norm(V, u, fe::Operator::grad, mesh, gradient, 8, {}, parallel);
// h1_parallel == h1
```

The functions integrate |A u_h - A u|^2 itself, so they measure errors down to the rounding of the integrand, as the error of 5.36e-15 of section 38.5 shows. The same integral can be written with assembled forms, as x^T M x - 2 x^T b + c with the mass matrix M of the operator, the load b of A u and the integral c of |A u|^2, but that subtraction loses the digits below about 1e-8 times the norm of A u.

The functions do not compute a maximum norm. A maximum over the points of the rule is not the maximum of the error, and the maximum over the DOFs is `(x - fe::interpolate(space, u)).cwiseAbs().maxCoeff()`. They do not weight the error by a material, as an energy norm of elasticity would, and they do not compare two discrete functions on different meshes. Two functions of the same space are compared by passing the difference of their coefficients with the datum 0.

**Errors.** The functions throw `std::invalid_argument`, before they compute anything, if x does not have one entry per DOF, if the field is out of range, if the operator does not apply to the field or to the domain, with the messages of the forms, if the domain is not the mesh of the space or a mesh derived from it, if a number or a matrix does not have the components of the operator, if `squares` does not have one entry per cell of the domain, and if the degree or the number of threads is negative. The function `cell_errors` then leaves `squares` as it was. The coefficients of the product, given with the space V, give:

```cpp
fe::error_norm(V, x, fe::Operator::value, mesh, exact, 8);  // x of the product th
// throws "fe: error_norm: x has 659 entries, and the space has 289 DOFs"
```

### 37.12 Products without a matrix

The functions `fe::apply` and `fe::diagonal` of `fe/assembly/matrix_free.hpp`, included by `fe/fe.hpp`, give the product of the matrix of a bilinear form with vectors, and its diagonal, without storing the matrix. The function `apply` visits the cells and facets that the terms of the form reach, as `assemble` does, and adds the local product of each to the output instead of adding its local matrix to a storage. On each cell, the values of the spaces are placed at the points of the rules as for the assembly, with the same Jacobians, Piola transforms, normals and engineering shears. For a term written with operators, the integral of (A_test v)^T K (A_trial u), the local product is computed at the points without the local matrix: the trial operator is applied to the entries of X at the DOFs of the cell, the result is multiplied by the weight and by K at each point, and the test operator is applied to it. A kernel fills its local matrix, as in the assembly, and its product with those entries is added. Every term of sections 37.1 to 37.9 applies, on the mesh of the spaces and on derived meshes, with products of spaces and complex scalars. The functions keep nothing between two calls, so the values of the cells are computed again at each product. They are the following.

- `apply(a, X, Y, options)` adds A X to Y, A being the matrix that `assemble(a, A)` builds. X has one row per DOF of the trial space and Y one row per DOF of the test space, with the same number of columns. The spaces may live on different meshes, as for `assemble(a, A)`.
- `apply(a, constraints, X, Y, options)` adds C^H A C X to Y, the matrix of the free unknowns that `assemble(a, constraints, fe::ConstraintMethod::reduction, A)` builds (section 37.8). X and Y have one row per free unknown, free unknown r being `constraints.free_dofs()[r]`. On each cell, a constrained DOF takes the combination of its masters, without its value g, and a constrained row goes to its masters, times the conjugates of their coefficients. The values g are therefore not used, and the product is linear in X.
- `diagonal(a, d, options)` adds the diagonal of A to d, one entry per DOF, and `diagonal(a, constraints, d, options)` adds the diagonal of C^H A C, one entry per free unknown. The test and the trial spaces of the form must be the same object.
- `assemble(a, l, constraints, method, B, options)`, of `fe/assembly/assemble.hpp`, gives the right sides of the constrained system without its matrix: the B that `assemble(a, l, constraints, method, A, B)` gives, to the bit, which is C^H (L - A g) for the reduction. B is sized when it is empty and added to otherwise.

The functions add to Y, d and B, as `assemble` adds to its storage, so Y must be set to zero first when only A X is wanted, and several forms can add their products to the same vector. X, Y and d are views, so a vector, a matrix, a column, or a block of a vector or of a matrix is passed without copy, and Scalar comes from the form alone. A row of a matrix, whose entries are not contiguous, is copied when it is X and refused at compile time when it is Y. X and Y must not overlap. With constraints, the test and the trial spaces of the form have the same type, and the constraints must be closed and have one unknown per DOF of each, as for `assemble` with constraints.

**A solve without the matrix.** The Poisson problem of section 37.1 is solved here on the square cut into 16 x 16 pairs of triangles, with its forms a and l, its constraints and P3, which gives 2401 DOFs and 2209 free unknowns. The conjugate gradient with a Jacobi preconditioner needs the right side of the free unknowns, the diagonal and a product per iteration:

```cpp
const fe::Index n = static_cast<fe::Index>(constraints.free_dofs().size());  // 2209 free unknowns

fe::Matrix<double> rhs;  // C^T (L - A g), n x 1: the right side of the free unknowns
fe::assemble(a, l, constraints, fe::ConstraintMethod::reduction, rhs);
fe::Vector<double> d = fe::Vector<double>::Zero(n);
fe::diagonal(a, constraints, d);  // the diagonal of C^T A C

fe::Vector<double> x = fe::Vector<double>::Zero(n), r = rhs.col(0), z = r.cwiseQuotient(d), p = z, q(n);
double rz = r.dot(z);
while (r.norm() > 1e-12 * rhs.norm()) {
  q.setZero();
  fe::apply(a, constraints, p, q);  // q = C^T A C p
  const double alpha = rz / p.dot(q);
  x += alpha * p;
  r -= alpha * q;
  z = r.cwiseQuotient(d);
  const double next = r.dot(z);
  p = z + (next / rz) * p;
  rz = next;
}
const fe::Vector<double> u = fe::expand(constraints, x);  // every unknown, the values g included
// 264 iterations; the largest difference with the interpolated exact solution: 7.9e-12
```

The right side and the diagonal are those of `assemble(a, l, constraints, fe::ConstraintMethod::reduction, Ar, Br)` of section 37.8, to the bit, and x differs from the direct solve of that system by 7.8e-12, the order of the tolerance of the iterations. The conjugate gradient is written by hand, as in section 38.4, since Eigen's iterative solvers take a matrix.

The diagonal is computed from the local matrices, at about the cost of an assembly, so it is computed once per solve. With constraints, it includes the entries of the local matrices between two DOFs that the constraints combine into one free unknown, as the assembly does. The right sides alone follow the passes of the overload with the matrix and discard its entries. When the constraints have no value g, the lifting -A g is zero, so the local matrices are not computed and the right sides cost the linear form alone. With values, the lifting comes from the local matrices, at about the cost of an assembly without its storage.

**Other products.** A product needed once, such as an energy or a residual, costs less than an assembly. Several columns are applied in one pass, with the values of the cells computed once for all of them:

```cpp
// The energy u^T A u, and the residual of the conjugate gradient
fe::Vector<double> Au = fe::Vector<double>::Zero(V.num_dofs());
fe::apply(a, u, Au);
const double energy = u.dot(Au);  // 3.13333: the integral of |grad u|^2, 47 / 15, within 1.5e-12
fe::Vector<double> Ax = fe::Vector<double>::Zero(n);
fe::apply(a, constraints, x, Ax);
const double residual = (rhs.col(0) - Ax).norm() / rhs.norm();  // 9.1e-13

// Three columns: the interpolants of 1, whose gradient is 0, of x and of u
fe::Matrix<double> X(V.num_dofs(), 3);
X.col(0).setOnes();
X.col(1) = fe::interpolate(V, [](fe::PointsIn<double, 2> y, fe::MatrixOut<double> v) { v = y.row(0); });
X.col(2) = u;
fe::Matrix<double> Y = fe::Matrix<double>::Zero(V.num_dofs(), 3);
fe::apply(a, X, Y);
// Y differs from A X by 1.2e-16 relative to max |A| |X|, A being the assembled matrix; Y.col(0) is 1.8e-16 at most
```

**Systems.** Since `apply` adds and takes blocks, a system is applied form by form, at the offsets of its members. Here is the system of section 37.10 on the same mesh, [A B^T; B 0] with the multiplier in P3 on the boundary (192 DOFs), applied to its solution s:

```cpp
fe::Vector<double> y = fe::Vector<double>::Zero(system.num_dofs());  // 2593 unknowns
fe::apply(a, s.segment(system.offset(0), system.size(0)), y.segment(system.offset(0), system.size(0)));   // A u
fe::apply(bt, s.segment(system.offset(1), system.size(1)), y.segment(system.offset(0), system.size(0)));  // B^T lambda
fe::apply(b, s.segment(system.offset(0), system.size(0)), y.segment(system.offset(1), system.size(1)));   // B u
// y differs from S s by 1.1e-16 relative to max |S| |s|, S being the assembled system, and from its right side by
// 1.6e-13 relative to its largest entry, the rounding of the solve
```

**Complex scalars and threads.** A complex form applies to complex vectors, and the threads share the cells and facets in rounds, as for the assembly (section 37.6). Each thread records its local products, and the records are added in the order of the cells, so the result is the same for any number of threads, to the bit. Here `helmholtz` is the form of section 37.7 on V, and w a complex vector:

```cpp
fe::Vector<std::complex<double>> W = fe::Vector<std::complex<double>>::Zero(V.num_dofs());
fe::apply(helmholtz, w, W);  // W differs from H w by 1.2e-16 relative to max |H| |w|, H being the assembled matrix

fe::AssemblyOptions parallel;
parallel.threads = 0;  // every hardware thread
fe::Vector<double> Au_parallel = fe::Vector<double>::Zero(V.num_dofs());
fe::apply(a, u, Au_parallel, parallel);  // the same bits as Au
```

**Times.** The times below were measured in Release on a machine with 16 hardware threads, for the Laplacian, `grad` against `grad`, with a rule of degree 2p, on one thread. A product without the matrix is compared with a product with the assembled sparse matrix and with a refill, an assembly into the pattern of a matrix already built.

- P2 on 524288 triangles, with 1050625 DOFs: a product takes 0.354 s, which is 34 sparse products or 0.67 refill.
- P1 on 1572864 tetrahedra, with 274625 DOFs: a product takes 1.10 s, which is 349 sparse products or 0.94 refill.
- P2 on 196608 tetrahedra, with 274625 DOFs: a product takes 0.250 s, which is 43 sparse products or 0.35 refill.
- Q2 on 32768 hexahedra, with 274625 DOFs: a product takes 0.109 s, which is 8.4 sparse products or 0.13 refill.

The time goes to the values of the cells, the Jacobians and the functions at the points, which the assembly computes too. A product therefore costs about a refill for P1 on tetrahedra, with many small cells, and the gain against the assembly grows with the order. A product of four columns costs from 1 to 2.2 products of one column, 16 threads divide the time by 2.3 to 5, and the diagonal costs from 0.5 to 0.7 refill.

**When to use them.** A product without the matrix costs from 8 to 350 sparse products, so an iterative solver that makes many products is faster with an assembled matrix, when the matrix fits in memory. The gain is memory: the functions store nothing proportional to the matrix, while the matrix of Q2 on hexahedra above holds 17.0 million entries, about 200 MB with double values and int indices. The functions therefore serve three cases. The first is a problem whose matrix does not fit in memory, solved by an iterative method. The second is a product needed once, such as a residual, an energy or the load A u_D of a known function. The third is a check of an assembled matrix or of a kernel.

The functions do not keep the values of the cells between two products, which would trade memory for time. They do not use sum factorization, which would make high orders on quadrangles and hexahedra cheaper. They apply the reduction only, since the diagonal of the elimination depends on the whole diagonal of A and its pattern has no use without a matrix. They do not plug into Eigen's iterative solvers, and a linear form, which is already a vector, is assembled by `assemble(l, B)`.

**Errors.** The functions throw `std::invalid_argument`, before they write anything, if X or Y does not have the right number of rows, if X and Y do not have the same number of columns, if X and Y overlap, if d does not have one entry per DOF or per free unknown, if the test and trial spaces of `diagonal` are not the same object, if the constraints are not closed or do not have one unknown per DOF of the spaces, if the number of threads is negative, and for an interior facet term on a junction of three cells or more. The right sides alone have the errors of the overload with the matrix. The vector of every DOF, given with the constraints, gives:

```cpp
fe::apply(a, constraints, u, Au);  // u: every DOF
// throws "fe: apply: X has 2401 rows, and the constraints have 2209 free unknowns", and writes nothing
```

## 38. Complete examples

This section solves six problems with the functions of sections 35 to 37, each on a sequence of meshes, and compares the discrete solutions with exact solutions. The problems are the Poisson problem, the Helmholtz equation with a Floquet-Bloch condition, the Stokes problem solved as one matrix and from its blocks, an orthotropic elastic cube, the mixed form of the Poisson problem, and the Poisson problem with a multiplier on the boundary. The meshes are those of the helper `square(k, shape)` of section 36, the unit square cut into k x k squares and each square into two triangles, with k = 4, 8, 16 and 32, and its sides have the colours of section 35.8: 1 on y = 0, 2 on x = 1, 3 on y = 1 and 4 on x = 0. The elastic cube uses k x k x k hexahedra. Each program prints the error on each mesh and the order of convergence between a mesh and the one before, which is log2 of the ratio of the two errors since h is halved. The orders are those that the theory predicts. The examples are in `examples/user_guide_convergence_examples.cpp`, run by ctest as `UserGuideConvergenceExamples`, which checks every order. The whole program takes about one second in Release.

### 38.1 Errors

Each program measures the errors of its solution with `fe::error_norm` (section 37.11): the L2 norm, the square root of the integral of |u_h - u|^2, and for the Poisson problem the H1 seminorm, the same norm of the gradient. Each error takes one call, on a space, on a field of a product or on a member of a system, and a complex solution is measured as a whole. The rules have a degree above that of the forms, so that they integrate the squared error, which is not a polynomial, with an error far below the one they measure. The functions integrate the squared difference itself, so they also measure the error of an exact solution, a rounding error, as section 38.5 does.

### 38.2 Poisson

The problem -laplacian(u) = f on the unit square has the exact solution u = exp(x) sin(pi y), with f = (pi^2 - 1) u. The side x = 1, of colour 2, has the Neumann condition du/dn = u, which is a term of the linear form on the boundary mesh (section 37.9). The three other sides have u given, by constraints applied during assembly (section 37.8). The functions `exact`, `gradient` and `source` write u, grad u and f:

```cpp
const fe::Mesh<double, 2> mesh = square(k, fe::Shape::triangle);       // k = 4, 8, 16 and 32
const fe::DerivedMesh<double, 1, 2> gamma = fe::boundary(mesh);
const fe::FunctionSpace<double, 2> V(mesh, fe::Family::Lagrange, p);  // p = 1 and 2

auto a = fe::bilinear_form<double>(V, V, 2 * p + 2);
a.add(fe::Operator::grad, fe::Operator::grad, mesh);
auto l = fe::linear_form<double>(V, 2 * p + 2);
l.add(fe::Operator::value, mesh, source).add(fe::Operator::value, gamma, exact, {2});  // du/dn = u on x = 1

fe::AffineConstraints<double> constraints(V.num_dofs());
fe::constrain_trace(constraints, V, exact, {1, 3, 4});  // u on the other sides
constraints.close();
Eigen::SparseMatrix<double> A;
fe::Matrix<double> B;
fe::assemble(a, l, constraints, fe::ConstraintMethod::reduction, A, B);
const Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt(A);
const fe::Vector<double> u = fe::expand(constraints, ldlt.solve(B));

const double l2 = fe::error_norm(V, u, fe::Operator::value, mesh, exact, 2 * p + 4);
const double h1 = fe::error_norm(V, u, fe::Operator::grad, mesh, gradient, 2 * p + 4);
// P1: orders 1.96, 1.99 and 2.00 in L2, and 0.98, 0.99 and 1.00 in H1
// P2: orders 2.97, 2.98 and 2.99 in L2, and 1.97, 1.98 and 1.99 in H1
```

The orders are p + 1 in L2 and p in H1, as the theory predicts for a smooth solution. On the finest mesh, the errors are 1.42e-03 in L2 and 1.34e-01 in H1 for P1, and 7.56e-06 and 1.71e-03 for P2. The forms have the degree 2 p + 2, which integrates the stiffness exactly and the data with an error far below that of the discretisation. The errors use the degree 2 p + 4.

### 38.3 Helmholtz with Floquet-Bloch periodicity

The plane wave u = exp(i (kx x + ky y)), with kappa = 6, kx = kappa cos(pi / 3) and ky = kappa sin(pi / 3), solves -laplacian(u) - kappa^2 u = 0. On the unit square, it satisfies three conditions.

- The Floquet-Bloch condition u(1, y) = exp(i kx) u(0, y) ties the side x = 1 to the side x = 0.
- The impedance condition du/dn - i kappa u = g holds on the side y = 1, with g = i (ky - kappa) u.
- The flux condition du/dn = h holds on the side y = 0, with h = -i ky u.

The impedance is a boundary term of the bilinear form, and the data g and h are boundary terms of the linear form. The periodic sides need no term, since the constraints tie them (section 37.8). The functions `wave`, `impedance` and `incident` write u, g and h as complex values, and `shift` maps x = 1 onto x = 0:

```cpp
using C = std::complex<double>;
const fe::FunctionSpace<double, 2> V(mesh, fe::Family::Lagrange, 2);

// grad u . grad v - kappa^2 u v in the square, and - i kappa u v on y = 1
auto a = fe::bilinear_form<C>(V, V, 6);
a.add(fe::Operator::grad, fe::Operator::grad, mesh)
    .add(fe::Operator::value, fe::Operator::value, mesh, C(-kappa * kappa))
    .add(fe::Operator::value, fe::Operator::value, gamma, C(0, -kappa), {3});
auto l = fe::linear_form<C>(V, 6);
l.add(fe::Operator::value, gamma, impedance, {3}).add(fe::Operator::value, gamma, incident, {1});

// u(1, y) = exp(i kx) u(0, y)
fe::AffineConstraints<C> bloch(V.num_dofs());
fe::constrain_periodic(bloch, V, {2}, {4}, shift, std::polar(1.0, kx));
bloch.close();

Eigen::SparseMatrix<C> A;
fe::Matrix<C> B;
fe::assemble(a, l, bloch, fe::ConstraintMethod::elimination, A, B);
const Eigen::SparseLU<Eigen::SparseMatrix<C>> lu(A);  // complex symmetric, not Hermitian
fe::Matrix<C> X = lu.solve(B);
fe::distribute(bloch, X);  // the DOFs on x = 1 from their partners on x = 0

const double l2 = fe::error_norm(V, X.col(0), fe::Operator::value, mesh, wave, 8);  // the complex u_h, without copy
// orders 3.31, 3.19 and 3.06 in L2
```

The space is real and the coefficients are complex. The function `error_norm` reads the column of X through a view and integrates the squared modulus of the complex difference, so the solution is measured as a whole. The orders tend to 3, the order of P2 in L2, from above. On the coarse meshes, the dispersion error, the lag of the phase of the discrete wave, still counts, and it decreases as h^4 in P2. The error on the finest mesh is 5.76e-05. The elimination keeps the numbering of the space, and `distribute` gives the DOFs on x = 1 their values from their partners on x = 0.

### 38.4 Stokes, as one matrix and as blocks

The velocity u = (pi sin^2(pi x) sin(2 pi y), -pi sin(2 pi x) sin^2(pi y)) is divergence-free and zero on the boundary, and the pressure p = cos(pi x) cos(pi y) has zero mean. With f = -laplacian(u) + grad p, which the function `force` writes, they solve the Stokes problem of section 37.5, here in Taylor-Hood P2-P1. The velocity is zero on the whole boundary. The pressure is defined up to a constant, so it is fixed at its first DOF, at the corner (0, 0), to its exact value. The system is solved first as one matrix, with a direct solver:

```cpp
const fe::FunctionSpace<double, 2> p2(mesh, fe::Family::Lagrange, 2), p1(mesh, fe::Family::Lagrange, 1);
const fe::ProductSpace<double, 2> th({{&p2, 2}, {&p1, 1}});  // field 0: the velocity; field 1: the pressure

// grad u : grad v - p div v - q div u = f . v
auto a = fe::bilinear_form<double>(th, th, 6);
a.add(0, fe::Operator::grad, 0, fe::Operator::grad, mesh)
    .add(0, fe::Operator::div, 1, fe::Operator::value, mesh, -1.0)
    .add(1, fe::Operator::value, 0, fe::Operator::div, mesh, -1.0);
auto l = fe::linear_form<double>(th, 6);
l.add(0, fe::Operator::value, mesh, force);

// u = 0 on the boundary, and p exact at its first DOF, the corner (0, 0)
fe::AffineConstraints<double> constraints(th.num_dofs());
fe::constrain_trace(constraints, th, 0, fe::all_copies);
const Eigen::Vector2d corner = p1.dof_points().col(0);
constraints.constrain(th.dof(1, 0, 0), std::cos(pi * corner.x()) * std::cos(pi * corner.y()));
constraints.close();

// One matrix, for a direct solver
Eigen::SparseMatrix<double> A;
fe::Matrix<double> B;
fe::assemble(a, l, constraints, fe::ConstraintMethod::reduction, A, B);
const Eigen::SparseLU<Eigen::SparseMatrix<double>> lu(A);
const fe::Vector<double> x = fe::expand(constraints, lu.solve(B));

const double u_l2 = fe::error_norm(th, x, 0, fe::Operator::value, mesh, velocity, 8);
const double p_l2 = fe::error_norm(th, x, 1, fe::Operator::value, mesh, pressure, 8);
// orders 2.99, 2.98 and 2.99 for u, and 3.22, 2.48 and 2.08 for p, in L2
```

The orders tend to 3 for the velocity and 2 for the pressure, the orders of Taylor-Hood in L2. On the finest mesh, the errors are 1.67e-04 and 1.67e-03.

The blocks of the reduced system serve the solvers that work field by field. Here, the conjugate gradient solves the Schur complement S = D K^-1 G of the pressure, where K is the block of the velocity, G the block of the gradient (velocity rows, pressure columns) and D that of the divergence. The mass matrix Q of the pressure preconditions S. It is the block (1, 1) of a second form, assembled with the same constraints, so that its rows are the free pressures too:

```cpp
std::vector<Eigen::SparseMatrix<double>> blocks;
fe::Matrix<double> F;
fe::assemble(a, l, constraints, fe::ConstraintMethod::reduction, blocks, F);
auto mass = fe::bilinear_form<double>(th, th, 2);
mass.add(1, fe::Operator::value, 1, fe::Operator::value, mesh);
std::vector<Eigen::SparseMatrix<double>> mass_blocks;
fe::assemble(mass, constraints, fe::ConstraintMethod::reduction, mass_blocks);
const Eigen::SparseMatrix<double>&K = blocks[0], &G = blocks[1], &D = blocks[2];
const fe::Index nu = K.rows(), np = D.rows();
const fe::Vector<double> f = F.col(0).head(nu), g = F.col(0).tail(np);
const Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> velocity_solver(K), Q(mass_blocks[3]);
fe::Vector<double> p = fe::Vector<double>::Zero(np);
fe::Vector<double> r = D * velocity_solver.solve(f) - g;  // S p = D K^-1 f - g, with p = 0 first
fe::Vector<double> z = Q.solve(r), d = z;
double rz = r.dot(z);
const double stop = 1e-24 * r.squaredNorm();
int steps = 0;
while (r.squaredNorm() > stop) {
  const fe::Vector<double> Sd = D * velocity_solver.solve(G * d);
  const double alpha = rz / d.dot(Sd);
  p += alpha * d;
  r -= alpha * Sd;
  z = Q.solve(r);
  const double next = r.dot(z);
  d = z + (next / rz) * d;
  rz = next;
  ++steps;
}
fe::Vector<double> free(nu + np);
free << velocity_solver.solve(f - G * p), p;  // the velocity from the first equation
const fe::Vector<double> y = fe::expand(constraints, free);
// 18, 26, 29 and 31 iterations; y differs from x by 3.09e-09 at most
```

The right sides F have the rows of the reduced system, the free velocities first and then the free pressures, as the blocks do. With the mass matrix, the number of iterations depends little on the mesh. The two solutions differ by 3.1e-9 at most, on the finest mesh: this is a rounding error of the two solvers on a system whose pressure is fixed at one point, far below the error of the discretisation.

### 38.5 Anisotropic elasticity

An orthotropic material whose axes are x, y and z has the Young moduli E_x = 10, E_y = 5 and E_z = 2, the Poisson ratios nu_yz = 0.25, nu_xz = 0.3 and nu_xy = 0.2, and the shear moduli G_yz = 1.5, G_xz = 2 and G_xy = 3. Its stiffness in Voigt notation, in the order of the operator `symmetric_gradient` (section 37.2), is the inverse of its compliance:

```cpp
fe::Matrix<double> orthotropic(const Eigen::Vector3d& E, const Eigen::Vector3d& nu, const Eigen::Vector3d& G) {
  fe::Matrix<double> S = fe::Matrix<double>::Zero(6, 6);  // the compliance
  for (int i = 0; i < 3; ++i) {
    S(i, i) = 1 / E(i);
    S(i + 3, i + 3) = 1 / G(i);
  }
  S(1, 2) = S(2, 1) = -nu(0) / E(1);
  S(0, 2) = S(2, 0) = -nu(1) / E(0);
  S(0, 1) = S(1, 0) = -nu(2) / E(0);
  return S.inverse();
}
const fe::Matrix<double> C = orthotropic({10, 5, 2}, {0.25, 0.3, 0.2}, {1.5, 2, 3});
```

The displacement u = (x^2 + y^2, y^2 + z^2, z^2 + x^2) has the strain eps = E x in Voigt notation, E being a constant 6 x 3 matrix, so the stress sigma = C E x is linear and the force f = -div(sigma) is a constant vector. The helper `cube(k)` extrudes `square(k, fe::Shape::quadrangle)` along z into k x k x k hexahedra (section 22) and colours the faces of the cube: 1 on x = 0, 2 on x = 1, 3 on y = 0, 4 on y = 1, 5 on z = 0 and 6 on z = 1. The displacement is given on the face x = 0, and the five other faces carry the traction sigma n, with one term per face. The function `traction(n)` returns the function that writes sigma n at the points of a face of normal n, and `exact` writes u. The assembly uses the elimination and every hardware thread, and the product numbers the three components of a node together:

```cpp
const fe::Mesh<double, 3> solid = cube(k);  // k = 2, 4 and 8
const fe::DerivedMesh<double, 2, 3> skin = fe::boundary(solid);
const fe::FunctionSpace<double, 3> q(solid, fe::Family::Lagrange, order);  // Q1, then Q2
const fe::ProductSpace<double, 3> u({{&q, 3}}, fe::Numbering::by_node);

auto a = fe::bilinear_form<double>(u, u, 2 * order);
a.add(0, fe::Operator::symmetric_gradient, 0, fe::Operator::symmetric_gradient, solid, C);
auto l = fe::linear_form<double>(u, 2 * order);
l.add(0, fe::Operator::value, solid, f)  // f: a constant matrix of 3 rows
    .add(0, fe::Operator::value, skin, traction({1, 0, 0}), {2})
    .add(0, fe::Operator::value, skin, traction({0, -1, 0}), {3})
    .add(0, fe::Operator::value, skin, traction({0, 1, 0}), {4})
    .add(0, fe::Operator::value, skin, traction({0, 0, -1}), {5})
    .add(0, fe::Operator::value, skin, traction({0, 0, 1}), {6});

fe::AffineConstraints<double> constraints(u.num_dofs());
fe::constrain_trace(constraints, u, 0, fe::all_copies, exact, {1});  // u given on x = 0
constraints.close();
fe::AssemblyOptions parallel;
parallel.threads = 0;  // every hardware thread
Eigen::SparseMatrix<double> A;
fe::Matrix<double> B;
fe::assemble(a, l, constraints, fe::ConstraintMethod::elimination, A, B, parallel);
const Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt(A);
fe::Matrix<double> X = ldlt.solve(B);
fe::distribute(constraints, X);
const double error = fe::error_norm(u, X.col(0), 0, fe::Operator::value, solid, exact, 2 * order + 2);
// Q1: orders 1.98 and 1.99 in L2
// Q2 on 2 x 2 x 2 hexahedra: L2 error 5.36e-15
```

The order of Q1 in L2 is 2, and the error on 8 x 8 x 8 hexahedra is 9.04e-03. The displacement is quadratic, so it lies in Q2, which gives it exactly, and its error in L2 is a rounding error. This checks the stiffness in Voigt notation, the strain with its engineering shears and the tractions together, since an error in any of them would show there.

### 38.6 Mixed Poisson

The mixed form of the problem of section 38.2 has the unknowns sigma = -grad u and u, with u given on the whole boundary. That condition is natural in this form: it is the term -<u_D, tau . n> of the linear form on the boundary mesh. The product and the forms are those of section 37.9, with the data of section 38.2. The functions `flux` and `minus_exact` write sigma and -u:

```cpp
fe::SpaceOptions piola;
piola.l2_piola = true;
const fe::FunctionSpace<double, 2> rt(mesh, fe::Family::RT, 1), dg(mesh, fe::Family::DG, 1, piola);
const fe::ProductSpace<double, 2> mixed({{&rt}, {&dg}});  // field 0: sigma; field 1: u

// (sigma, tau) - (u, div tau) = -<u_D, tau . n> and (div sigma, v) = (f, v)
auto a = fe::bilinear_form<double>(mixed, mixed, 6);
a.add(0, fe::Operator::value, 0, fe::Operator::value, mesh)
    .add(0, fe::Operator::div, 1, fe::Operator::value, mesh, -1.0)
    .add(1, fe::Operator::value, 0, fe::Operator::div, mesh);
auto l = fe::linear_form<double>(mixed, 6);
l.add(1, fe::Operator::value, mesh, source).add(0, fe::Operator::normal_component, gamma, minus_exact);

Eigen::SparseMatrix<double> A;
fe::Matrix<double> B;
fe::assemble(a, l, A, B);
const Eigen::SparseLU<Eigen::SparseMatrix<double>> lu(A);
const fe::Vector<double> x = lu.solve(B);

const double sigma_l2 = fe::error_norm(mixed, x, 0, fe::Operator::value, mesh, flux, 8);
const double u_l2 = fe::error_norm(mixed, x, 1, fe::Operator::value, mesh, exact, 8);
// orders 1.95, 1.98 and 1.99 for sigma, and 2.00, 2.00 and 2.00 for u, in L2
```

RT1 holds the vector fields of P1, and DG1 the functions of P1, so both orders are 2. On the finest mesh, the errors are 1.45e-03 for sigma and 3.82e-04 for u. No constraint is needed, since the boundary condition is in the forms.

### 38.7 A multiplier on the boundary

The multiplier problem of section 37.10 imposes u = u_D on the boundary with a multiplier lambda, here in P2 with the trace of P2 for the multiplier. The exact solution is u = x^2 y^2 + sin(pi x) sin(pi y), with f = 2 pi^2 sin(pi x) sin(pi y) - 2 (x^2 + y^2). The equations say that the integral of grad u . grad v plus that of lambda v on the boundary equals the integral of f v, while the integral of grad u . grad v equals that of f v plus that of du/dn v on the boundary. So lambda = -du/dn. The normal derivative of this u is continuous at the four corners, where the outward normal turns. A continuous multiplier can therefore approximate it, while a normal derivative that jumps at a corner would limit the order of lambda. The function `lambda` writes -grad u . n, with the normal of the side of each point:

```cpp
const fe::FunctionSpace<double, 2> V(mesh, fe::Family::Lagrange, 2);
const fe::FunctionSpace<double, 1, 2> M(gamma.mesh, fe::Family::Lagrange, 2);  // the trace of V
fe::System<double, 2> system;
system.add(V);
system.add(M);

// grad u . grad v + <lambda, v> = (f, v) and <mu, u> = <mu, u_D>
auto a = fe::bilinear_form<double>(V, V, 6);
a.add(fe::Operator::grad, fe::Operator::grad, mesh);
auto b = fe::bilinear_form<double>(M, V, 4);
b.add(fe::Operator::value, fe::Operator::value, gamma);
auto bt = fe::bilinear_form<double>(V, M, 4);
bt.add(fe::Operator::value, fe::Operator::value, gamma);
auto f = fe::linear_form<double>(V, 6);
f.add(fe::Operator::value, mesh, source);
auto g = fe::linear_form<double>(M, 6);
g.add(fe::Operator::value, gamma, exact);

Eigen::SparseMatrix<double> A;
fe::Matrix<double> B;
fe::assemble(system, {a, b, bt}, {f, g}, A, B);
const Eigen::SparseLU<Eigen::SparseMatrix<double>> lu(A);
const fe::Vector<double> x = lu.solve(B);

const double u_l2 = fe::error_norm(V, x.segment(system.offset(0), system.size(0)), fe::Operator::value, mesh,
                                   exact, 8);
const double lambda_l2 = fe::error_norm(M, x.segment(system.offset(1), system.size(1)), fe::Operator::value,
                                        gamma.mesh, lambda, 8);  // on the mesh where M lives
// orders 2.98, 3.00 and 3.00 for u, and 1.90, 1.97 and 1.99 for lambda, in L2
```

The order of u is 3, as with constraints in section 38.2. The multiplier is a normal derivative, and it converges one order below u, as the gradient does in section 38.2. On the finest mesh, the errors are 9.07e-06 for u and 8.59e-03 for lambda. Each member is read from x through a block at its offset, without copy. The error of lambda is measured on the boundary mesh, where M lives, so its domain is `gamma.mesh`. The linear form f has the degree of a, so it is assembled in the same pass, while b, bt and g are assembled one after the other (section 37.10).

## 39. Matrix formats and solvers

Module `linalg` stores dense matrices, hierarchical matrices (H-matrices), and block matrices whose blocks have different formats (dense, hierarchical, sparse), in RAM or on disk, of the four scalars `float`, `double`, `std::complex<float>` and `std::complex<double>`, and solves systems with them. It is the module of the matrix formats of project 6, the boundary element method, and module `bem` fills these formats. The module also serves any other matrix, since every format is built from a matrix defined by its entries. Its examples are in `examples/user_guide_linalg_examples.cpp`, which includes the module alone.

### 39.1 The module

```cpp
#include <fe/linalg/linalg.hpp>  // module linalg alone; fe/fe.hpp includes it too
```

```cmake
target_link_libraries(my_target PRIVATE fe::linalg)  # or fe::fe
```

The module needs Eigen and three headers of module 0 only: `fe/reference/config.hpp` (the macros of the precompiled instantiations and the error messages), `fe/reference/types.hpp` (`fe::Index` and `fe::Matrix`) and `fe/reference/warning.hpp` (the warnings of section 13, with `src/warning.cpp`). It can therefore be used without the rest of the framework. To copy it out, take the folder `modules/linalg` and these four files of `modules/reference` with their paths. Its `CMakeLists.txt` then builds alone: it finds Eigen, builds the four files as a small library, and looks for them in the folder `reference` next to `linalg`, or in the folder that the cache variable `FE_REFERENCE_DIR` gives.

The module has ten public headers. `memory.hpp` holds the memory rule of section 39.2, `options.hpp` the options of the builds, `generator.hpp` the matrices defined by their entries, and `dense_matrix.hpp` the dense matrices of section 39.3. `decomposition.hpp`, `files.hpp` and `gmres.hpp` hold the decompositions, the files and the iterative solver of sections 39.4 and 39.7, `block_matrix.hpp` the block matrices of section 39.5, and `cluster_tree.hpp` and `hmatrix.hpp` the H-matrices of section 39.6.

**Threads.** Every function that works in parallel takes a number of threads: 1 by default, 0 for every hardware thread, as in module 5. The threads run on a pool of the module, created at the first parallel call, or on oneTBB when the framework is configured with the option `FE_USE_TBB`. The work is cut into pieces whose size does not depend on the number of threads, so the results do not depend on it either: the same bits on 1 thread or 16, with Eigen's own kernels. A task that itself calls a parallel function runs it on its own thread, and two threads of a program that call the module at the same time do not wait for each other.

**BLAS and LAPACK.** The option `FE_USE_LAPACK` runs Eigen's matrix products and decompositions on a BLAS and LAPACK library, which is faster for large matrices. CMake looks for any library, and `BLA_VENDOR` chooses one. Intel MKL is accepted when it is found, and it is never required. The options define Eigen's macros (`EIGEN_USE_BLAS` and `EIGEN_USE_LAPACKE`, or `EIGEN_USE_MKL_ALL` for MKL) on every module of the framework and on the programs that link them, since every file that includes Eigen must see the same definitions. A BLAS without LAPACK is enough: Eigen's products then run on it, and its decompositions stay Eigen's. With libraries installed by vcpkg, give CMake their folder, for example `-DCMAKE_PREFIX_PATH=D:/Programmes/vcpkg/installed/x64-windows`. Two cautions apply. A BLAS library may change the order of its operations with the number of threads that call it, so the results of different numbers of threads then agree within rounding rather than to the bit. Those of MKL may also change in their last bits from one run to the next, with the place of the matrices in memory, unless the environment variable `MKL_CBWR` asks for its reproducible mode, for example `MKL_CBWR=AVX2,STRICT`: the results are then the same bits again. With more than one thread, the module calls the BLAS from several threads at once, which MKL allows, and OpenBLAS allows only when it is built with its own threads (`USE_THREAD=1`, vcpkg's `openblas[threads]`) or with `USE_LOCKING=1`. vcpkg's default OpenBLAS is built with neither, and with it the threads must stay at 1. CMake prints this reminder when it finds OpenBLAS.

**Errors.** Invalid input throws `std::invalid_argument` with a message that starts with `fe: `, as everywhere in the framework. A matrix that does not fit in the memory budget when it is asked to stay in RAM, a disk that cannot hold an out-of-core file, a file that cannot be read or written, and a decomposition that meets a zero pivot throw `std::runtime_error`.

### 39.2 Memory and out-of-core storage

A dense matrix lives in RAM or on disk, and the program that uses it does not change: the functions of section 39.3 work in both cases. Where a matrix lives is decided once, when it is built, by the rule of the builds. A build is one call that creates storage: the construction of a matrix, a copy, a load, or a decomposition. At its start, it reads its budget, which is the available RAM minus 30 % of the physical RAM by default, and estimates the largest storage that it will hold. If the estimate exceeds the budget, everything that the build creates goes to disk, and the matrix is built piece by piece in RAM before each piece is written. The budget is not read again during the build.

```cpp
const fe::MemoryStatus status = fe::memory_status();  // the RAM of the machine, in bytes

fe::MemoryOptions memory;
memory.budget = 1000000;  // a build may use 1 MB here, instead of 70 % of the available RAM
memory.folder = folder;   // where the out-of-core files go (the user's temporary folder by default)
const fe::DenseMatrix<double> small(300, 300, memory);  // 720 kB: in RAM
const fe::DenseMatrix<double> large(500, 500, memory);  // 2 MB: on disk, in a file of the folder
// small in core: true, large in core: false, files in the folder: 1

memory.residence = fe::Residence::in_core;  // refuse rather than go to disk
const fe::DenseMatrix<double> refused(500, 500, memory);
// throws std::runtime_error: "fe: DenseMatrix: 2 MB do not fit in the memory budget of 1 MB (Residence::in_core);
// use Residence::automatic or out_of_core"
```

`fe::MemoryOptions` has four members:

- `keep_free` is the fraction of the physical RAM that must stay available, 0.3 by default as the spec asks, in [0, 1);
- `residence` is `fe::Residence::automatic` by default, which decides from the budget. `in_core` keeps the storage in RAM and throws `std::runtime_error` when it does not fit, and `out_of_core` puts it on disk whatever the budget;
- `folder` is the folder of the out-of-core files, the user's temporary folder (`std::filesystem::temp_directory_path()`) when it is empty;
- `budget`, when it is positive, replaces the budget read from the RAM, to give a program a share of the machine or to try the out-of-core paths with small matrices.

`fe::memory_status()` returns the physical and the available RAM in bytes, on Windows, Linux and macOS.

An out-of-core matrix is one file, named `fe-scratch-<process>-<number>-<random>.bin`, which holds the matrix in column-major order. The file is removed with its matrix. A program that is killed leaves its files in the folder, and their names say which they are. The builds and the products work on panels of full columns, which are one contiguous read each. Before it creates a file, a build checks that the disk can hold it, and throws `std::runtime_error` otherwise.

### 39.3 Dense matrices and matrices defined by their entries

**Matrices defined by their entries.** Every format of the module is built from a `fe::MatrixGenerator<Scalar>`, which gives the entries of a matrix by blocks. A class of the user derives from it and implements `rows()`, `cols()` and `entries(rows, cols, out)`, which writes out(i, j) = A(rows[i], cols[j]). The lists `rows` and `cols` are vectors of `fe::Index` (`fe::IndexList`), in any order. The builds ask for blocks, never for one entry at a time, and they call `entries` from several threads at once, so it must not modify shared state. For small programs and tests, `fe::generator<Scalar>(rows, cols, f)` makes a generator from a callable. A generator may also give two optional paths, which speed up a construction. `negligible(row_box, col_box, tolerance)` tells that a block is negligible without computing it, for kernels that decay exponentially; the H-matrices of section 39.6 use it. It receives the boxes that contain the supports of the rows and of the columns: a `fe::Box` has two corners, `lower` and `upper`, with one value per dimension. `apply(alpha, X, Y)` computes Y += alpha A X without forming A, for a fast method; its default computes the product through `entries`, by blocks of 256 x 256, on one thread.

**Options of the builds.** `fe::MatrixOptions` is the last argument of every build. Its members are `threads` (1 by default, 0 for every hardware thread), `tile` (2048, the size of the pieces of the dense builds and of the panels of the decompositions), `memory` (section 39.2), and `hierarchical` and `clusters` for the H-matrices (section 39.6).

**Dense matrices.** `fe::DenseMatrix<Scalar>` is built in four ways: empty, as rows x cols zeros where its memory options decide, by adopting an Eigen matrix without copy, or from a generator. A matrix built from a generator in RAM asks for blocks of 256 x 256 on `options.threads` threads. On disk, it is built by blocks of `options.tile` x `options.tile` entries, each computed in RAM and then written.

```cpp
// The matrix A_ij = exp(-|i - j| / 100) of size 1000, defined by its entries: the builds ask for blocks of them.
const auto A = fe::generator<double>(1000, 1000, [](fe::IndexList rows, fe::IndexList cols, fe::MatrixOut<double> out) {
  for (Eigen::Index j = 0; j < cols.size(); ++j)
    for (Eigen::Index i = 0; i < rows.size(); ++i)
      out(i, j) = std::exp(-std::abs(static_cast<double>(rows[i] - cols[j])) / 100);
});

fe::MatrixOptions options;
options.threads = 0;  // every hardware thread
const fe::DenseMatrix<double> in_ram(A, options);
options.memory.residence = fe::Residence::out_of_core;  // on disk, whatever the budget
options.memory.folder = folder;
options.tile = 256;  // built by blocks of 256 x 256, each computed in RAM and then written
const fe::DenseMatrix<double> on_disk(A, options);

// The same functions work in both cases: blocks, products, copies and sums.
fe::Matrix<double> block(2, 3);
on_disk.read(10, 20, block);  // rows 10 and 11, columns 20 to 22
const fe::Vector<double> ones = fe::Vector<double>::Ones(1000);
fe::Vector<double> y(1000), z(1000);
in_ram.multiply(1.0, ones, 0.0, y, 0);  // y = A 1, on every hardware thread
on_disk.multiply(1.0, ones, 0.0, z, 0);
// A(10, 20) = 0.904837, (A 1)_0 = 100.496, (A 1)_500 = 198.654, the products agree within 0

fe::DenseMatrix<double> twice = on_disk.copy();  // an explicit copy, in RAM here (the default budget)
fe::add(1.0, in_ram, twice);                     // twice += 1.0 in_ram
// the copy is in core: true, 2 A(0, 0) = 2
```

The first row of A sums to (1 - exp(-10)) / (1 - exp(-0.01)) = 100.496. The two products agree to the bit here, since the matrix on disk takes 8 MB and is read in one panel, so both products do the same operations; with several panels, they agree within rounding.

The members of a dense matrix are the following.

- `rows()`, `cols()` and `in_core()` give its sizes and where it lives.
- `matrix()` returns the matrix itself as an `Eigen::Map`, in RAM only; it throws `std::invalid_argument` for a matrix on disk.
- `read(row, col, block)` copies the block that starts at (row, col), of the size of `block`, into `block`, and `add(row, col, block)` adds `block` to it, in both cases. `block` may be a block of a larger matrix.
- `multiply(alpha, X, beta, Y, threads)` computes Y = alpha A X + beta Y with any number of columns. With beta = 0, Y is not read, so it may hold anything, NaN included. X and Y must not overlap. On disk, the matrix is read once per product, by panels of at most 64 MB.
- `copy(memory)` makes an explicit copy, in RAM or on disk as its memory options decide. A dense matrix can be moved but not copied otherwise, so that a copy never happens by accident.
- `save(file)` and `DenseMatrix<Scalar>::load(file, memory)` write and read the matrix (section 39.4).

The free function `fe::add(alpha, B, A, options)` computes A += alpha B for two dense matrices of the same size, in RAM or on disk; subtraction is the sum with alpha = -1. The scalar comes from the matrices, so `fe::add(2, B, A)` works for complex matrices too.

### 39.4 Decompositions, files and GMRES

**Decompositions.** `fe::Decomposition<Scalar>` holds the factors of a square matrix: LU with partial pivoting (`fe::Factorization::lu`, any matrix), Cholesky (`cholesky`, A = L L^H, Hermitian positive definite matrices) or LDL^T (`ldlt`, A = L D L^T without pivoting). LDL^T is meant for the complex symmetric matrices (A^T = A, not Hermitian) of the Galerkin methods for Helmholtz and Maxwell, to which Cholesky does not apply, and it serves real symmetric matrices too. Cholesky and LDL^T read the lower triangle only. The matrix is moved into the decomposition, and its storage, in RAM or on disk, becomes that of the factors, so a decomposition takes no memory of its own. To keep the matrix, pass a copy (`A.copy()`).

```cpp
// Two right sides, whose solutions are known: x = 1 and x = (0, 1, 2, ...); a is A of section 39.3 in an Eigen matrix.
fe::MatrixOptions options;
options.threads = 0;
options.tile = 256;  // panels of 256 columns
fe::Decomposition<double> cholesky(fe::DenseMatrix<double>(fe::Matrix<double>(a)), fe::Factorization::cholesky,
                                   options);  // the matrix is moved in, and becomes the factors
fe::Matrix<double> x = b;
cholesky.solve(x, 0);  // both columns at once
// Cholesky: relative error below 1e-10

const fe::Decomposition<double> lu(fe::DenseMatrix<double>(fe::Matrix<double>(general)), fe::Factorization::lu, options);
const fe::Decomposition<C> ldlt(fe::DenseMatrix<C>(fe::Matrix<C>(symmetric)), fe::Factorization::ldlt, options);
// LU and LDL^T: relative errors below 1e-10: true

// On disk: the same algorithm on panels read from the file and written back, with the same bits.
fe::DenseMatrix<double> on_disk(n, n, disk);  // disk: MemoryOptions with Residence::out_of_core
on_disk.add(0, 0, a);
options.memory.budget = 4 * n * 256 * sizeof(double);  // two working panels and two in RAM out of four
const fe::Decomposition<double> from_disk(std::move(on_disk), fe::Factorization::cholesky, options);
fe::Matrix<double> w = b;
from_disk.solve(w, 0);
// on disk, the same bits as in RAM: true
```

The decomposition works on panels of `options.tile` columns. Each panel is updated by the panels on its left and then factorised, by a recursion whose operations are matrix products and triangular solves, run in parallel by pieces of rows or columns. LU pivots over whole columns. The interchanges are applied to the panels on the right as the factorization goes, and kept for the solves; the panels on the left are not rewritten. On disk, the algorithm is the same, on panels read from the file and written back. Two panels of n x tile entries must fit in the budget of `options.memory`, and the first panels that fit in the rest of it stay in RAM, since every later panel reads them. The decomposition of a matrix on disk therefore gives the same bits as the decomposition of the same matrix in RAM with the same tile, and the factors stay where the matrix was.

`solve(B, threads)` replaces B with A^-1 B, in place, with any number of columns, all solved together by matrix-matrix operations. `size()` and `kind()` tell the size and the factorization. A zero pivot (LU and LDL^T) and a pivot that is not positive (Cholesky) throw `std::runtime_error` and name the column; a matrix that is not square throws `std::invalid_argument`. On disk, two panels that do not fit in the budget throw `std::runtime_error` and suggest a smaller tile.

On the machine of the tests (8 cores and 16 hardware threads), the LU of a double matrix of size 4000 takes as long on one thread as Eigen's `PartialPivLU`, 3 to 6 seconds as the laptop is cool or warm, and 1.2 to 1.8 seconds on 8 threads, about three to four times less. On disk, with panels of 512 columns and two of its eight panels kept in RAM besides the two working ones, it takes about twice as long as in RAM.

**Files.** `save(file)` writes everything needed to rebuild a dense matrix or a decomposition to one file: a header (the format version, the kind, the scalar, the sizes and the factorization), the structure (the width of the panels and the interchanges), and the data, out-of-core data included, copied piece by piece. The files are little-endian and readable on Windows, Linux and macOS. `fe::file_info(file)` reads the header, so that a program that does not know what a file holds can call the right `load`.

```cpp
from_disk.save(folder / "cholesky.fe");
const fe::FileInfo info = fe::file_info(folder / "cholesky.fe");
// the file holds a decomposition: true, of doubles: true, 1000 x 1000, Cholesky: true
const fe::Decomposition<double> loaded = fe::Decomposition<double>::load(folder / "cholesky.fe");
```

`fe::FileInfo` has the members `kind` (`fe::StoredKind::dense`, `hierarchical`, `block` or `decomposition`), `scalar` (`fe::ScalarKind::float32`, `float64`, `complex64` or `complex128`), `rows`, `cols`, `factorization` and `version`. `load(file, memory)` rebuilds the object in RAM or on disk as the budget of the reading program decides, and the factors of a decomposition keep their first panels in RAM within it. A file of another kind or scalar, of another program, or of a later version throws `std::invalid_argument`, and a missing or truncated file throws `std::runtime_error`.

**GMRES.** `fe::gmres(A, B, X, M, options)` solves A X = B by restarted GMRES, preconditioned on the right by the decomposition M when it is not null. A is a dense matrix, an H-matrix, a block matrix or a generator (through its `apply`). X holds the initial guesses and receives the solutions. Each column has its own Krylov space, and the columns that have not converged share each product with A and each solve with M, so the products are matrix-matrix ones. A zero column of B gets the solution 0. The function returns one `fe::GmresResult` per column: the iterations, the relative residual |b - A x| / |b| computed at the end, and whether it reached the tolerance. `fe::GmresOptions` has the tolerance (1e-8), the number of Krylov vectors per cycle (`restart`, 50), the largest number of iterations (`max_iterations`, 1000), and the threads of the products and solves (`threads`, 1).

Two uses combine it with a decomposition. In the first, M decomposes an approximation of A that is cheaper to decompose, such as an H-LU at a coarse tolerance (section 39.7), and GMRES reaches the accuracy of A in a few iterations. In the second, M decomposes A itself, and a few iterations refine the solutions of M, which are the initial guesses.

```cpp
// A Helmholtz matrix between 800 points of a circle of radius 1: A_ij = exp(i k r) / (4 pi r), A_ii = 1, k = 10.
const fe::DenseMatrix<C> matrix(A);
fe::Matrix<C> b(n, 3);  // three right sides: plane waves exp(i k x . d) from three directions d
fe::GmresOptions gmres_options;
gmres_options.tolerance = 1e-10;
fe::Matrix<C> x = fe::Matrix<C>::Zero(n, 3);
const std::vector<fe::GmresResult> plain = fe::gmres(matrix, b, x, nullptr, gmres_options);

// Preconditioned by the decomposition of an approximation: the matrix with every entry perturbed by about 0.1 %, as
// a decomposition at a coarse tolerance would be (an H-LU at 1e-3, section 39.7).
const fe::Decomposition<C> M(fe::DenseMatrix<C>(std::move(approximation)), fe::Factorization::ldlt);
fe::Matrix<C> y = fe::Matrix<C>::Zero(n, 3);
const std::vector<fe::GmresResult> preconditioned = fe::gmres(matrix, b, y, &M, gmres_options);
// iterations without preconditioner: 16, with it: 4, converged: true, residual below 1e-10
```

The decomposition of the approximation takes the iterations from 16 to 4, and GMRES still reaches the accuracy of the matrix itself, since its residuals are those of A. The matrix of this example is circulant, since its points are evenly spaced on the circle, so a right side of ones would be one of its eigenvectors, which GMRES solves in one iteration; plane waves have many Fourier modes and make a fair test.

### 39.5 Block matrices

A block matrix is a grid of blocks, each in its own format: the "super-block" matrices of the specification of project 6, such as the blocks of a formulation with several unknowns. `fe::BlockMatrix<Scalar>(row_sizes, col_sizes)` creates a grid of zero blocks of the given sizes. `put(r, c, block)` puts a block, by move for a `DenseMatrix` or an `HMatrix` (section 39.6), in RAM or on disk, and by `std::shared_ptr` for a matrix defined by the user (a `MatrixGenerator`), which is never copied. A sparse matrix, an `Eigen::SparseMatrix<Scalar>`, is put by move too, and stays in RAM. A null pointer makes a block zero again. A block never put stays zero, and nothing is stored for it.

```cpp
// Two unknowns, u (600 rows) and p (200 rows): [A_uu A_up; 0 A_pp], each block in its own format.
fe::BlockMatrix<double> K({600, 200}, {600, 200});            // row blocks and column blocks
K.put(0, 0, fe::DenseMatrix<double>(kernel(600, 50)));          // dense, in RAM
K.put(0, 1, std::make_shared<Coupling>());                      // defined by the user, kept as it is
fe::DenseMatrix<double> pp(200, 200, disk);                     // dense, on disk
pp.add(0, 0, kernel(200, 10));
K.put(1, 1, std::move(pp));                                     // block (1, 0) stays zero
// formats: true true, block (1, 1) in core: false

K.multiply(1.0, ones, 0.0, b);  // b = K 1: the solution of K x = b is x = 1
const fe::Decomposition<double> lu(std::move(K), fe::Factorization::lu, options);  // the blocks become the factors
fe::Vector<double> x = b;
lu.solve(x);
// block LU: error below 1e-10: true
```

`kernel(n, length)` is the matrix exp(-|i - j| / length) of section 39.3, `Coupling` a class derived from `fe::MatrixGenerator<double>` whose entries are 0.01 cos(i + j), and `disk` memory options with `fe::Residence::out_of_core`. The matrix has a condition number of about 45,000, and the error of its block LU, 5e-12, is that of Eigen's `PartialPivLU` of the same matrix.

The members of a block matrix are the following.

- `block_rows()`, `block_cols()`, `rows()` and `cols()` give the numbers of blocks and of entries. `row_offset(r)`, `row_size(r)`, `col_offset(c)` and `col_size(c)` place the blocks: the rows of row block r are `row_offset(r)` to `row_offset(r) + row_size(r) - 1`.
- `format(r, c)` returns `fe::Format::zero`, `dense`, `hierarchical`, `user` or `sparse`. The residence of a block is that of the matrix put there, so a block on disk is not a format of its own.
- `dense(r, c)` returns a dense block, to read it, `hierarchical(r, c)` an H-matrix, and `sparse(r, c)` a sparse matrix. They throw `std::invalid_argument` for a block of another format.
- `set_clusters(k, tree)` gives the clusters of the unknowns k, those of row block k and of column block k, for a decomposition (section 39.7).
- `multiply(alpha, X, beta, Y, threads)` computes Y = alpha K X + beta Y, as for a dense matrix. Zero blocks are skipped, the sparse blocks are used as they are, and the blocks of the user go through their `apply`.
- `copy(memory)` makes an explicit copy, with the clusters. Its dense and hierarchical blocks go on disk together when the blocks do not fit in the budget together, and the blocks of the user are shared, since they are read-only.
- `save(file)` and `BlockMatrix<Scalar>::load(file, memory)` write and read the matrix, as in section 39.4. A block of the user cannot be saved, and `save` then throws `std::invalid_argument` before it writes anything. `load` puts every dense and hierarchical block in RAM or every one on disk, from the budget of the whole matrix. The file holds the clusters of `set_clusters` too.

`fe::add(alpha, B, A, options)` adds two block matrices with the same blocks, block by block: dense blocks are added as dense matrices, hierarchical ones as H-matrices and sparse ones as sparse matrices, a zero block of A receives the block of B, and the zero blocks of B add nothing. A block of the user in either matrix throws `std::invalid_argument`, since its entries are not stored, and so does a block that has different formats in the two matrices, unless one of them is zero. `fe::gmres` accepts a block matrix as its operator.

**Decompositions of block matrices.** `fe::Decomposition<Scalar>(std::move(K), kind, options)` factorises a block matrix whose diagonal blocks are square, by the right-looking block algorithm. For each k, the diagonal block A_kk is factorised as a dense matrix, with the algorithm of section 39.4. The blocks of its row and column are solved against its factors, and the blocks below and to its right receive the products, A_ij -= A_ik A_kj. LU pivots inside each diagonal block, not across blocks. A zero diagonal block therefore throws `std::runtime_error`, and so can a diagonal block that becomes singular, such as the zero block of a saddle point problem: such a system must be ordered so that its diagonal blocks stay invertible. Cholesky and LDL^T read the lower blocks only, and the lower triangle of the diagonal blocks. The sparse blocks and the blocks of the user are built as dense blocks first. A zero block that receives a product becomes a dense block, which is the fill-in.

Every block may be in RAM or on disk, the diagonal ones included. An operation on a block on disk reads it by panels of columns, or by slabs of rows for the solves on its right, and writes it back. The decomposition reads its budget once. The new blocks, which are the fill-in, the sparse blocks and the blocks of the user, go on disk when they do not fit in it with the blocks in RAM. The rest of the budget sizes the panels, and a diagonal block on disk needs two panels of `options.tile` columns in it, as in section 39.4. The solve then applies the factors block by block, with any number of right sides. The factors save to a file and load from it as those of a dense matrix do. A block matrix with a hierarchical block, or with clusters given by `set_clusters`, is factorised in another way, which section 39.7 describes. It is the way to take for large sparse blocks.

### 39.6 H-matrices

In many matrices, the entries between two groups of points that are far from each other vary slowly: the block between these groups is nearly a product U V^H of two thin matrices. A hierarchical matrix, or H-matrix, stores such blocks by their factors, and the other ones, between close groups, as dense blocks. A matrix of n rows then takes about n log n entries instead of n^2, and a product with a vector takes as many operations. The points are those of the problem: the nodes of a mesh, the centres of the supports of functions, or any other position that tells which rows are close to which columns.

**Cluster trees.** `fe::ClusterTree<Real>(points, options)` groups the rows, or the columns, by position. `points` is a d x n matrix with one column per row of the matrix, and d is 1, 2 or 3. The constructor `fe::ClusterTree<Real>(points, radii, options)` takes the half-sizes of the supports too, so that the box of a cluster contains the whole supports of its functions. The tree starts from one cluster with every point, and splits each cluster in two until it has at most `options.leaf_size` points. You choose this size: 64 by default, and any value from 1. A tree does not change once built. The matrices share it through a `std::shared_ptr`, and a square matrix uses the same tree for its rows and its columns. `size()` gives its number of points and `depth()` its number of levels.

```cpp
// The matrix A_ij = exp(i k r_ij) / r_ij between n points of the unit sphere, with A_ii = n / 2.
const fe::Index n = 4000;
const double k = 5;
const auto A = fe::generator<C>(n, n, [&](fe::IndexList rows, fe::IndexList cols, fe::MatrixOut<C> out) {
  for (Eigen::Index j = 0; j < cols.size(); ++j)
    for (Eigen::Index i = 0; i < rows.size(); ++i) {
      const double r = (x.col(rows[i]) - x.col(cols[j])).norm();  // x: the points, 3 x n
      out(i, j) = r == 0 ? C(0.5 * double(n)) : std::polar(1 / r, k * r);
    }
});
fe::MatrixOptions options;
options.threads = 0;
options.hierarchical.tolerance = 1e-5;  // relative accuracy of each block
options.clusters.leaf_size = 32;
const auto tree = std::make_shared<const fe::ClusterTree<double>>(x, options.clusters);
fe::HMatrix<C> H(tree, tree, A, options);
// the H-matrix takes 31 % of the dense matrix

// A product, against the entries themselves.
const fe::Matrix<C> X = fe::Matrix<C>::Ones(n, 1);
fe::Matrix<C> Y(n, 1), exact = fe::Matrix<C>::Zero(n, 1);
H.multiply(1, X, 0, Y, options.threads);
A.apply(1, X, exact);
// product: error below 1e-5: true
```

**The matrix.** `fe::HMatrix<Scalar>(rows, cols, generator, options)` builds the matrix of a generator (section 39.3) on two cluster trees. Row i of the matrix is row i of the generator: the order of the points inside the trees stays internal. The build asks the generator for whole dense blocks, and for a few rows and columns of the others. These requests come from several threads at once.

When the matrix is symmetric (A = A^T, without conjugation), say so with `options.hierarchical.symmetric = true`. The build then asks the generator for the blocks on one side of the diagonal only, and stores their transposes on the other side, which halves its time. The H-matrix code knows nothing of the origin of the entries, so it trusts you: nothing checks that they are symmetric. The rows and the columns must have the same clusters, otherwise the constructor throws `std::invalid_argument`. The memory of the matrix does not change, since both sides are stored.

The members of an H-matrix are the following.

- `rows()`, `cols()` and `in_core()` give its sizes and where its blocks live.
- `multiply(alpha, X, beta, Y, threads)` computes Y = alpha H X + beta Y with any number of columns, as for a dense matrix. The result has the same bits for any number of threads.
- `scale(alpha)` multiplies the matrix by a number, exactly.
- `memory()` gives the bytes of its blocks, and `compression()` the same number divided by the bytes of the dense matrix.
- `copy(memory)` makes an explicit copy, which shares the trees.
- `save(file)` and `HMatrix<Scalar>::load(file, memory)` write and read the matrix with its trees (section 39.4). The trees of a matrix read back are equal to those of the matrix saved, so the two can be added and multiplied.

**The criteria.** `options.hierarchical` holds every criterion of the format, and `options.clusters` those of the trees that module `bem` builds.

| Option | Meaning | Default |
|---|---|---|
| `tolerance` | relative accuracy of each block, in the Frobenius norm | 1e-4 |
| `method` | how the low-rank blocks are built: `LowRank::aca_plus`, `aca` or `svd` | `aca_plus` |
| `recompress` | a QR and an SVD after the approximation, which give each block its smallest rank | true |
| `max_rank` | the largest rank of a block; 0 for no limit | 0 |
| `eta` | a block is low rank when min(diam I, diam J) <= eta dist(I, J) for its two clusters | 2 |
| `admissible` | a function of the two boxes (`fe::Box`, section 39.3) that replaces this rule: true for a low-rank block | none |
| `negligible` | the tolerance given to the `negligible` path of the generator; 0 for `tolerance` | 0 |
| `symmetric` | the matrix is symmetric: half of its blocks are computed | false |
| `clusters.leaf_size` | clusters of at most this size are not split; any value from 1 | 64 |
| `clusters.splitting` | `Splitting::box` cuts the longest side of the box in the middle, `principal` cuts across the principal axis at the mean, and `median` makes two halves of the same size | `box` |
| `clusters.split` | a function that replaces `splitting`: it receives the indices of a cluster, puts those of the first part first and returns their number, or 0 to keep the cluster whole | none |

The three methods differ as follows.

- `aca_plus` (ACA+) builds a block from a few of its rows and columns, chosen with the help of reference rows and columns. A block of rank k asks for about k + 1 rows and k + 1 columns of the matrix, one at a time, then for 8 x 8 entries spread over the block, which check the result. Some blocks have several parts that hardly see each other: the components of a displacement, the directions of a current on flat faces, or the unknowns of a system. ACA+ recognizes them when a row is like none of its references. It then adds references where none of them looks, and checks 16 x 16 entries.
- `aca` (adaptive cross approximation with partial pivoting) chooses each row from the column before. It costs the same, and can stop too early on blocks whose rows are zero in places. For the double layer between the faces of a cube, its error was 2 % for any tolerance, and it was 2 % too in a case of elastostatics. ACA+ was right in both. On the 70,000 blocks of the comparison below, ACA left about 330 of them with more than twice the error asked for.
- `svd` computes every entry and truncates the singular value decomposition. Its ranks are the smallest ones, at a much larger cost: it serves to check the others.

ACA and ACA+ stop when an estimate of the error is below a third of the tolerance, and the recompression truncates the block to the tolerance. The estimate comes from a few rows, columns and entries, so it is not a proof. ACA+ was compared with the exact blocks on 70,000 blocks of the operators of acoustics, electromagnetism, elasticity and Stokes flow, for tolerances from 1e-3 to 1e-6: no block had more than twice the error asked for. Out of 324 artificial blocks made of 2 to 7 separate parts, one did. The memory of the two factors starts with 16 columns and grows by 16 columns when they are full, so it follows the rank of the block, and never its size.

A block that a low rank would not make smaller is stored as a dense block. A block that reaches `max_rank` before the tolerance stays at this rank, and the build gives one warning with the number of such blocks. An entry that is not finite throws `std::invalid_argument`.

**Memory.** The build follows the rule of section 39.2. When the dense matrix would not fit in the budget, the build estimates the memory of the H-matrix from the ranks of a sample of 32 blocks. Beyond the budget, the blocks go to a scratch file, one by one as they are built. Every function works in the same way then. A product reads each block once, and the sums and products of H-matrices keep the blocks that they read several times in a cache of half the budget.

**Arithmetic.** `fe::add(alpha, B, A, options)` computes A += alpha B, and `fe::multiply(alpha, A, B, beta, C, options)` computes C = alpha A B + beta C. Each block of the result is truncated to `options.hierarchical.tolerance`, and the work is parallel. The two matrices of a sum must have the same cluster trees, but may have different blocks. In a product, the column tree of A must be the row tree of B. An empty C gets its trees from the factors and its blocks from the criteria of `options`. C must be neither A nor B, and a matrix cannot be added to itself: `scale` doubles it. Two trees are the same when they group the same points in the same clusters, even if they were built apart.

```cpp
// H-arithmetic: S = H - H H / n.
fe::HMatrix<C> HH;  // empty: it gets the trees of the factors
fe::multiply(1.0 / double(n), H, H, 0.0, HH, options);
fe::HMatrix<C> S = H.copy();
fe::add(-1.0, HH, S, options);
// H - H H / n: error below 1e-4: true

// GMRES on the H-matrix: the solution of A x = A 1 is 1.
fe::Matrix<C> solution = fe::Matrix<C>::Zero(n, 1);
const auto result = fe::gmres(H, exact, solution, nullptr, iterations);  // a tolerance of 1e-8
// GMRES converged: true, error below 1e-4: true

// A file holds the trees and the blocks. On disk, the same matrix works in the same way.
H.save(folder / "sphere.fe");
fe::MemoryOptions disk;
disk.residence = fe::Residence::out_of_core;
disk.folder = folder;
const fe::HMatrix<C> again = fe::HMatrix<C>::load(folder / "sphere.fe", disk);
// read back on disk: in core false, the same product: true
```

The truncations are relative to the blocks of the result, and to the partial sums that lead to them. When two matrices cancel in part, as in A - B with B close to A, the result is accurate relative to A and B, not to their difference. A - A is exactly zero, and stores nothing.

**The dense blocks as a sparse matrix.** `fe::dense_leaves(H, threads)` returns the leaves of H that are stored as dense blocks, in an `Eigen::SparseMatrix<Scalar>` of the size of H. H is this sparse matrix plus its low-rank blocks. Most of these leaves are the blocks between close clusters. The others are the few far blocks that a low rank would not make smaller. The rows and the columns are those of the matrix, not those of the trees, and every entry of these leaves is stored, zeros included. The result is always in RAM, and the leaves of an H-matrix on disk are read one by one. An `Eigen::SparseMatrix` has `int` indices, so the function throws `std::runtime_error` beyond 2^31 - 1 entries. For the EFIE of section 40.11 with 49,152 unknowns and leaves of 64, the result has 62 million entries, or 1,266 per row, and takes 1.2 GB and 0.2 s on 8 threads.

```cpp
// The dense blocks of H, those between close clusters, as a sparse matrix.
const Eigen::SparseMatrix<C> close = fe::dense_leaves(H, options.threads);
// dense leaves: 5 % of the entries
```

**Cost.** The following table gives the time of a build and of a product with 20 vectors, the memory relative to the dense matrix, and the time of H H, for 20,000 points of a sphere and 8 threads of the machine of the tests.

| Matrix | Tolerance | Build | Product | Memory | H H |
|---|---|---|---|---|---|
| 1 / r, real | 1e-3 | 0.2 s | 0.02 s | 5 % | 1.6 s |
| 1 / r, real | 1e-6 | 0.5 s | 0.03 s | 9 % | |
| exp(10 i r) / r | 1e-4 | 1.0 s | 0.09 s | 8 % | |
| exp(5 i r) / r | 1e-3 | 0.6 s | 0.08 s | 6 % | 9.8 s |

Waves have no low rank between clusters that are many wavelengths wide, so the gain of the format falls when the frequency grows with the size of the mesh.

### 39.7 Decompositions of H-matrices

`fe::Decomposition<Scalar>(std::move(H), kind, options)` computes the factors of an H-matrix as an H-matrix: H-LU, H-Cholesky or H-LDL^T. The interface is the one of section 39.4, with the same three factorizations, the same `solve` and the same files. The products between the blocks are truncated during the computation, so the factors are approximate, and `options.hierarchical.tolerance` sets their accuracy. This tolerance is yours to choose, independently of the one of the matrix, and it leads to two uses: a direct solver at a fine tolerance, and a preconditioner of GMRES at a coarse one.

```cpp
// The H-LU of a copy of H (section 39.6), at the tolerance of H itself, 1e-5: a direct solver.
const fe::Decomposition<C> lu(H.copy(), fe::Factorization::lu, options);
solution = exact;  // A 1, whose solution is 1
lu.solve(solution, options.threads);
// H-LU at 1e-5: error below 1e-5: true

// This matrix is complex symmetric: the H-LDL^T is faster than the H-LU. At a coarse tolerance, it preconditions GMRES.
fe::MatrixOptions coarse = options;
coarse.hierarchical.tolerance = 1e-2;
const fe::Decomposition<C> M(H.copy(), fe::Factorization::ldlt, coarse);
solution.setZero();
const auto preconditioned = fe::gmres(H, exact, solution, &M, iterations);
// GMRES to 1e-8: 7 iterations alone, 3 with the H-LDL^T at 1e-2
```

**The matrix.** The rows and the columns must have the same cluster tree, otherwise the constructor throws `std::invalid_argument`. The matrix moves into the decomposition, whose factors take its place, in RAM or on disk. GMRES needs the matrix too, so pass a copy in this case. The decomposition keeps the blocks of the matrix: of `options`, it reads `threads`, the budget of `memory`, and the `tolerance` and `max_rank` of `hierarchical`, which bounds the ranks of the factors. Cholesky and LDL^T read the lower triangle only, in the order of the clusters, and release the blocks above it. They take a little more than half the time of LU.

**The choice of the tolerance.** The error of a solution is at most about the tolerance times the condition number of the matrix. For a direct solver, take the tolerance of the matrix, or a finer one when the matrix is badly conditioned. When GMRES finishes the work, a tolerance between 1e-1 and 1e-2 is usually the fastest for a few right sides. With many right sides, a finer one saves iterations on each of them. Section 40.11 gives measures on boundary operators.

**The pivots.** LU exchanges rows inside the dense blocks of the diagonal only, those of the leaves of the cluster tree, and nothing is exchanged between two leaves. The matrices of the Galerkin methods work well in this way, and so do those with a dominant diagonal. A block of the diagonal that is singular throws `std::runtime_error`, as does one that is not positive definite with Cholesky, and the message names a row of this block. Larger leaves leave more freedom to the pivots.

**The solves.** `solve(B, threads)` takes any number of right sides. One right side goes through the blocks in order, and gains only about 1.5 from 8 threads. Several right sides are shared among the threads, so that 8 of them take 1.5 to 3 times the time of one. The factors have the same bits for any number of threads. The solutions may differ in their last bits with the number of threads, since this number decides how the columns are grouped.

**Block matrices.** A block matrix whose unknowns have clusters is factorised as one H-matrix. The clusters of the unknowns k, those of row block k and of column block k, are those of the hierarchical blocks of this row and this column, which must all have the same cluster tree. Where there is no such block, `set_clusters(k, tree)` gives them, and without clusters the unknowns k stay together. The other blocks are cut along the clusters of their rows and columns. The parts of the dense blocks and of the blocks of the user are dense. A zero block that receives products becomes hierarchical when its rows and its columns both have clusters, and dense otherwise. The blocks of a system often have different units, and then entries of very different sizes. Keep one block per unknown in this case: each block has its own accuracy, whereas a single H-matrix of the whole system truncates the small entries relative to the large ones, where a low-rank block contains both.

```cpp
// 20 more unknowns coupled to those of the surface: [H B^T; B D], with dense blocks beside the H-matrix.
fe::BlockMatrix<C> K({n, 20}, {n, 20});
K.put(0, 0, std::move(H));
K.put(0, 1, fe::DenseMatrix<C>(B.transpose()));  // B: 20 x n random entries
K.put(1, 0, fe::DenseMatrix<C>(std::move(B)));
K.put(1, 1, fe::DenseMatrix<C>(std::move(D)));   // D: n times the identity
const fe::Matrix<C> ones = fe::Matrix<C>::Ones(n + 20, 1);
fe::Matrix<C> b(n + 20, 1);
K.multiply(1, ones, 0, b, options.threads);
const fe::Decomposition<C> blocks(std::move(K), fe::Factorization::ldlt, options);  // one H-matrix for all the blocks
blocks.solve(b, options.threads);
// block matrix: error below 1e-5: true
```

The unknowns without clusters make one dense block on the diagonal, which a single thread factorises. This suits a few unknowns, such as the 20 ones above. From about a thousand, give them clusters, so that all the threads share the work. LU then exchanges rows inside the leaves of these clusters only.

**Sparse blocks.** A sparse block, such as the matrix of finite elements in a volume, needs the clusters of its rows and of its columns. The decomposition then cuts it as an H-matrix: a part without entries takes no memory, the other parts between close clusters are dense copies of their entries, and those between distant clusters, which are rare, are compressed to the tolerance. The points of the clusters are those of the unknowns. `FunctionSpace::dof_points()` gives them for a space of module 3.

```cpp
// The Laplacian L of a grid of 8000 points x, and a kernel between the 400 points of one side: [L B^T; B H], L and B sparse.
const auto grid = std::make_shared<const fe::ClusterTree<double>>(x, options.clusters);
fe::BlockMatrix<double> K({points, side}, {points, side});
K.put(0, 0, std::move(L));                                          // sparse, by move
K.put(0, 1, Eigen::SparseMatrix<double>(B.transpose()));
K.put(1, 0, std::move(B));
K.put(1, 1, fe::HMatrix<double>(square, square, kernel, options));  // brings the clusters of the second unknowns
K.set_clusters(0, grid);                                            // those of the first ones, for the decomposition
K.multiply(1, ones, 0, b, options.threads);                         // the sparse blocks as they are
const fe::Decomposition<double> M(K.copy(), fe::Factorization::ldlt, coarse);  // coarse: a tolerance of 1e-2
const auto result = fe::gmres(K, b, y, &M, iterations);
// GMRES to 1e-8: 295 iterations alone, 3 with the H-LDL^T at 1e-2; error below 1e-6: true
```

Without clusters, a sparse block becomes a dense one, whatever its number of entries. The factors of a sparse matrix are not sparse: they fill the dense blocks between the close clusters, and these blocks count as full when the decomposition decides between RAM and disk. The next table gives the time of H-LDL^T on 8 threads for the Laplacian minus k^2 on a grid of the unit cube, coupled to the kernel exp(i k r) / r between the points of its surface, with k = 3 and leaves of 64. The last column takes a sparse LDL^T of Eigen for the grid, then the Schur complement on the surface.

| Unknowns: grid + surface | 1e-2 | Factors at 1e-2 | 1e-5 | Sparse LDL^T and Schur complement |
|---|---|---|---|---|
| 13,824 + 3,176 | 0.9 s | 0.16 GB | 2.4 s | 4.1 s |
| 46,656 + 7,352 | 3.6 s | 0.58 GB | 14 s | 77 s |
| 110,592 + 13,256 | 11 s | 1.6 GB | 44 s | stopped before its end |

With the decomposition at 1e-2, GMRES reaches 1e-8 in 7 or 8 iterations. At 1e-5, the error of the solution is about 1e-4, and GMRES needs 2 iterations.

Section 40.12 couples finite elements and boundary elements in this way. Some limits remain. A zero block on the diagonal throws `std::runtime_error`, so a saddle point problem needs another form. The clusters come from the points and not from the pattern of the matrix, so a sparse matrix whose entries link distant points loses the gain.

**On disk.** The blocks on disk stay there. The decomposition keeps those that it reads several times in a cache of half the budget, and its factors have the same bits as in RAM. For 16,386 unknowns and 0.56 GB of blocks, a budget of a fifth of this size takes 20 % more time than in RAM, and a budget of a twentieth takes 2.3 times the time in RAM. A solve reads the factors from the file again, for all its right sides together: 8 of them took 0.45 s here, and 0.06 s in RAM.

## 40. Boundary element methods

Module `bem` assembles boundary integral operators by the Galerkin method, in 2D (lines in the plane) and in 3D (surfaces in space), into the storages of module `linalg`. Its examples are in `examples/user_guide_bem_examples.cpp`. It works at three levels, which share the same classes:

- the hand-made operators, where you give a kernel, the spaces of the test and trial functions, the operators applied to them and the product between them (sections 40.2 to 40.5);
- the medium level, where you describe each block of a formulation on several interfaces, and the physical media give the kernels and the coefficients (sections 40.6 and 40.7);
- the ready-made formulations of acoustics and electromagnetism, with their sources (section 40.8).

Sections 40.9 and 40.10 compute the fields everywhere once a problem is solved, section 40.11 compresses the matrices, and section 40.12 couples boundary elements with finite elements. The systems are solved by the decompositions of module `linalg`, dense or hierarchical, or by GMRES. Section 41 solves complete problems and compares them with exact solutions.

### 40.1 The module

```cpp
#include <fe/bem/bem.hpp>  // module bem; fe/fe.hpp includes it too
```

```cmake
target_link_libraries(my_target PRIVATE fe::bem)  # or fe::fe; it needs fe::assembly and fe::linalg
```

The module has ten public headers. `medium.hpp` and `model.hpp` hold the media and the models of section 40.2, `kernels.hpp` the kernels of sections 40.3 and 40.5, `boundary_operator.hpp` and `assemble.hpp` the operators and their assembly of sections 40.4, 40.6 and 40.11, `loop_star.hpp` the decompositions of section 40.7, `sources.hpp`, `acoustic_formulation.hpp` and `maxwell_formulation.hpp` the ready-made formulations of section 40.8, and `potential.hpp` the post-processing of sections 40.9 and 40.10. The option `FE_ENABLE_BEM` (ON) builds it, and needs `FE_ENABLE_ASSEMBLY` and `FE_ENABLE_LINALG`. The option `FE_USE_FFM` (OFF) adds the fast evaluation of section 40.10, which needs the library openffm. Nothing else in the module uses this library.

**Conventions.** The units are those of SI. The time convention is exp(-i omega t), so the outgoing Green function of the Helmholtz equation in 3D is exp(i k r) / (4 pi r), and a lossy medium has Im k > 0. `T` (`float` or `double`) is the type of the geometry and of the spaces, which stay real; `Scalar` is `T` or `std::complex<T>`, the type of the matrices and of the kernels' values, as in module 5. The operators, their assembly and the built-in kernels are precompiled for both values of `T`, both scalars, 2D and 3D, and the built-in media of real and complex coefficients.

**Errors.** Invalid input throws `std::invalid_argument` with a message that starts with `fe: `, before anything is written. An Eigen matrix that does not fit in the memory budget throws `std::runtime_error` before it is allocated, as in module `linalg`.

### 40.2 Media and models

A medium is a small value with a unique id. `fe::Medium<Scalar>` is the built-in medium: its factories take the physical constants and compute the derived ones, and its coefficients are real (`Medium<T>`) or complex (`Medium<std::complex<T>>`), so that a real problem stays real.

```cpp
const fe::Medium<C> water = fe::Medium<C>::acoustic(0, 1500, 1500, 1000);  // id, Hz, m/s, kg/m^3
const fe::Medium<C> glass = fe::Medium<C>::electromagnetic(2, 3e8, 2.25);   // id, Hz, relative permittivity
// water: k = 6.28319, impedance 1.5e+06; glass at 300 MHz: k = 9.4313, impedance 251.154
```

The factories are the following.

- `acoustic(id, frequency, celerity, density)` is a fluid, with k = omega / c and the impedance rho c. A complex celerity makes a lossy fluid, and frequency 0 gives k = 0, the Laplace equation.
- `electromagnetic(id, frequency, relative_permittivity, relative_permeability = 1, conductivity = 0)` computes epsilon = epsilon_0 epsilon_r + i sigma / omega, mu = mu_0 mu_r, k = omega sqrt(mu epsilon) and the impedance sqrt(mu / epsilon), with the principal square roots. A conductivity needs complex coefficients.
- `elastic(id, frequency, lambda, mu, density)` gives the Lame coefficients, and also the pressure and shear wavenumbers when the frequency is positive. `viscous(id, viscosity)` is a Stokes flow, and `screened(id, kappa)` is the modified Helmholtz equation -lap u + kappa^2 u = 0.
- `rigid(id)`, `soft(id)` and `perfect_conductor(id)` are media without field: the interfaces with them carry a boundary condition (dp/dn = 0, p = 0, n x E = 0). `other(id)` is only an id, for the kernels and coefficients of the user.

The accessors `frequency()`, `wavenumber()`, `celerity()`, `impedance()`, `density()`, `permittivity()`, `permeability()`, `conductivity()`, `lame_lambda()`, `lame_mu()`, `pressure_wavenumber()`, `shear_wavenumber()`, `viscosity()` and `screening()` throw `std::invalid_argument` for a kind that has no such coefficient. `kind()`, `id()` and `has_field()` exist for every medium. The kinds are those of `fe::MediumKind`, with the names of the factories, and `fe::name(kind)` gives the name of a kind. The units are those of the SI, and the time convention is exp(-i omega t), so a medium with losses has Im k > 0. `fe::constants::vacuum_permittivity` and `fe::constants::vacuum_permeability` are the constants of the vacuum that the factory uses.

**Models.** `fe::BemModel<T, SpaceDim, M>` holds the media (by value) and the interfaces: each interface is a mesh of dimension SpaceDim - 1 (lines in 2D, surfaces in 3D), closed or open, with the id of its inside medium and the id of its outside medium. The normals of the mesh (`Mesh::normals`) point into the outside medium. The model keeps the addresses of the meshes, which must outlive it.

```cpp
// A rigid sphere in water: the normals of the mesh point out of the ball, into the water, the outside medium.
const fe::BemModel<T, 3> model({water, fe::Medium<C>::rigid(1)}, {{&sphere, 1, 0}});
// interfaces 1, outside medium 0, the ball has a field: false
```

The constructor throws `std::invalid_argument` for two media with the same id, built-in media with a field at different frequencies, an interface with a null mesh or an unknown id, a mesh given twice, and an interface between two media without field. An open mesh is valid: a screen, a plate or a crack. `medium(id)`, `interface(i)`, `num_interfaces()` and `media()` read the model, and `find(mesh)` gives the number of the interface of a mesh, or -1.

The type of the media, M, is `fe::Medium<std::complex<T>>` by default. Any other type works if it has `int id() const` and `bool has_field() const`; the kernels and coefficients then read what they need from it, such as `wavenumber()` for the Helmholtz kernel. A dispersive medium or a metamaterial is thus written as a class of the user.

### 40.3 Kernels

A kernel gives its values at batches of pairs of points. `fe::KernelPoints<T, SpaceDim>` holds the points x (test) and y (trial), the unit normals nx and ny of the term (they point out of the medium of the term, section 40.4), and d = x - y. d is computed without cancellation in the touching pairs, from the Jacobians of the cells along segments through their shared vertex, edge or face, and a kernel should use it for every function of x - y, such as |x - y| or the gradient G'(r) d / r. The difference x - y of two close points loses about eps |x| / |x - y| of its relative accuracy, and the rules of the touching pairs bring points to a hundredth of the size of a cell. Measured on the double layer and on the gradient of the Laplace kernel, on a sphere of radius 1 cut into 128 triangles, the matrix computed with x - y differs from the one computed with d by 2e-13 (relative to its largest entry) when the sphere is centred at a distance 100 from the origin, and by 2e-9 at 1e6, in double precision; in single precision, by 3e-5 at 100 and 2e-4 at 1000, more than the error of the rules. Centred at the origin, the two agree to the precision. The coordinates of the mesh themselves carry a rounding error of eps |x|, so that d keeps the accuracy at that level and x - y would lose a factor 10 to 100 more: the double layer of a tilted plane at a distance 1e4 from the origin, which vanishes, is 1e-12 of the single layer with d, below the rounding of its nodes (4e-12), and 2e-11 with x - y.

A kernel may also use x and y on their own, for the parts that are smooth near the diagonal, such as a coefficient that varies in space or the phase exp(i k . y) of a periodic Green function; x and y are the exact images of the points of the rules, in every class of pairs. A part that is singular elsewhere than at x = y, such as the image term of a half-space, should be written from d too when its point can come close to x, as in the example below, where the image of a point near the plane is as close to x as the point itself.

The built-in kernels are the fundamental solutions of Laplace (`fe::Laplace<T, SpaceDim>`, -log(r) / (2 pi) in 2D and 1 / (4 pi r) in 3D, real) and of Helmholtz (`fe::Helmholtz<T, SpaceDim>`, (i/4) H_0^(1)(k r) in 2D and exp(i k r) / (4 pi r) in 3D, complex, with a complex k if the medium is lossy). Each gives a part (`fe::KernelPart`):

- `value`, G: the single layer;
- `normal_y`, dG/dn_y: the double layer;
- `normal_x`, dG/dn_x: the adjoint double layer;
- `gradient_x`, grad_x G, a vector: with `Product::cross`, the operator K of electromagnetism;
- `normals`, (n_x . n_y) G: the second term of the hypersingular operator in Maue's form.

```cpp
// One pair of points at distance 1, with normals: the parts of the Helmholtz kernel of k = 2.
const fe::KernelPoints<T, 3> p{x, y, nx, ny, d};
fe::Helmholtz<T, 3>{2.0}(p, g);
fe::Helmholtz<T, 3>{2.0, fe::KernelPart::normal_y}(p, dny);
// G = -0.0331159 + 0.0723596 i, dG/dn_y = 0.111603 + 0.138591 i
```

The Hankel functions of complex argument that the 2D Helmholtz kernel needs are the module's own, since the C++ special functions are real only and libc++ has none. Below |z| = 4 they come from the power series of J and Y, up to |z| = 20 from an integral representation evaluated by a generalized Gauss-Laguerre rule, and beyond from the asymptotic expansion of Hankel. They agree with the tables of J, Y and K to 1e-15, and across the bounds of their methods to 1e-12. The Helmholtz kernel throws `std::invalid_argument` for k = 0 in 2D, where the kernel is the Laplace one.

`info()` returns a `fe::KernelInfo<T>`: the singularity (`weak` like log r in 2D and 1/r in 3D, `strong` like the gradients and the tractions, `hyper` like 1/r^3 in 3D, which the boundary operators refuse), the decay rate (Im k for Helmholtz), which lets the assembly skip the pairs where the kernel is below 1e-12 of its value at contact and resolve a fast decay (section 40.5), and whether the kernel is symmetric, K(x, y) = K(y, x)^T with the normals swapped. The last member, `difference_only`, says that the kernel reads d alone: the assembly then leaves x, y and the normals empty, and does not compute them.

The built-in kernels work on blocks of 64 pairs of points, in loops that the compilers vectorize: the Helmholtz kernel takes about 6 ns per pair in 3D on the machine of the tests, and the Laplace kernel 2 ns. In 2D, the Hankel functions take 1 to 3 microseconds.

**Kernels of the user.** A kernel is any class with `using Scalar = ...` (T or `std::complex<T>`), `int rows() const` and `int cols() const` (1 x 1 for a scalar, SpaceDim x 1 for a vector, a x b for a matrix), `fe::KernelInfo<T> info() const`, and `void operator()(const fe::KernelPoints<T, SpaceDim>& p, fe::MatrixOut<Scalar> values) const`, where `values` is (rows() cols()) x n, the matrix of pair j in column j, column-major. It may depend on x, y and the normals in any way, not only on x - y:

```cpp
/// A kernel of the user: the Helmholtz kernel above a sound-soft plane z = 0, G(x, y) - G(x, y*) with y* the image of y.
class SoftHalfSpace {
 public:
  using Scalar = C;
  explicit SoftHalfSpace(C k) : k_(k) {}
  int rows() const { return 1; }
  int cols() const { return 1; }
  fe::KernelInfo<T> info() const { return {fe::Singularity::weak, std::max(0.0, k_.imag()), true}; }
  void operator()(const fe::KernelPoints<T, 3>& p, fe::MatrixOut<C> values) const {
    // x - y* = (x1 - y1, x2 - y2, x3 + y3): its first rows from d, its last one a sum of two heights of the same sign.
    Eigen::Matrix3Xd e = p.d;
    e.row(2) = p.x.row(2) + p.y.row(2);
    const Eigen::ArrayXd r = p.d.colwise().norm().transpose().array();  // |x - y|, without cancellation
    const Eigen::ArrayXd s = e.colwise().norm().transpose().array();     // |x - y*|, without cancellation either
    const C ik = C(0, 1) * k_;
    values.row(0) = ((ik * r.cast<C>()).exp() / (4 * pi * r) - (ik * s.cast<C>()).exp() / (4 * pi * s)).matrix().transpose();
  }
 private:
  C k_;
};
SoftHalfSpace soft(2.0);
soft(p, v);  // y lies on the plane: the kernel vanishes there
// the soft half-space kernel at a source on the plane: 0
```

The kernels are called on whole batches, never point by point, from several threads at once, so they must not modify shared state. A kernel may also have an `operator==`, which says that two kernels have the same values: the assembly then evaluates equal kernels once for all the terms between the same spaces, as it does for the built-in ones (section 40.6).

**Families.** A term takes a kernel or a family: a callable that receives the medium of the term and returns its kernel. `fe::laplace(part)` and `fe::helmholtz(part)` are the families of the kernels of this section, and section 40.5 lists the others; `fe::helmholtz` reads the wavenumber of the medium. A family of the user is a lambda, such as `[](const fe::Medium<C>& m) { return SoftHalfSpace(m.wavenumber()); }`.

### 40.4 Boundary operators and their assembly

One class, `fe::BoundaryOperator<Scalar, Model>`, serves the hand-made operators and the formulations of the medium level. Its test fields are its row blocks and its trial fields its column blocks. A field (`fe::BoundaryField<T, SpaceDim>`) is a space on the mesh of an interface of the model, with a number of copies (a vector field, numbered copy after copy), an optional basis (a sparse matrix whose columns combine the functions of the space; the block of the field then has as many rows as columns of the basis), and the flag `oriented`, for the fields that change sign with the normal (section 40.6). `fe::boundary_operator<Scalar>(model, fields)` makes a Galerkin operator, with the same fields for the rows and the columns, and `fe::boundary_operator<Scalar>(model, tests, trials)` a general one.

**Terms.** `add(test, test_op, trial, trial_op, side, kernel, coefficient = 1, product = dot)` adds to the block (test, trial) c times the double integral of (A_test v)(x) . (K(x, y) product (A_trial u)(y)), x on the interface of the test field and y on that of the trial field. The operators are those of module 5 that apply to functions on lines and surfaces: `value`, `grad` (tangential), `div` (surface divergence), `curl` (the scalar curl of H(curl) fields on surfaces) and `curlS` (the surface curl of scalar fields, grad u x n). The products are `fe::Product::dot` (a scalar kernel times the identity, or a matrix kernel of the sizes of the operators) and `fe::Product::cross` (a vector kernel K, with v . (K x u)).

**Sides and normals.** The side (`fe::Side::inside`, `outside` or `both`) names the medium on that side of the interface of the test field. That medium gives the kernel (a family is called with it) and the coefficient (a callable is called with it), and the normals of the term point out of it: those of the mesh for the inside medium, the opposite ones for the outside medium. `Side::both` adds one term per side. A term in a medium that is not on a side of the interface of the trial field adds nothing. With `Side::both`, a side whose medium has no field adds nothing, and an explicit side whose medium has no field throws. With this rule, every medium is seen as a bounded domain with its outward normal: the double layer from the inside of a medium has the limit (-1/2 I + K), whatever the side.

```cpp
// The single layer of the water (Laplace), the identity, and the operator (1/2 I + K) of the rigid sphere, where K
// is the double layer with the normal out of the water.
auto V = fe::boundary_operator<T>(model, {{&p1}});
V.add(0, fe::Operator::value, 0, fe::Operator::value, fe::Side::outside, fe::laplace());
auto M = fe::boundary_operator<T>(model, {{&p1}});
M.add_local(0, fe::Operator::value, 0, fe::Operator::value);
auto A = fe::boundary_operator<T>(model, {{&p1}});
A.add_local(0, fe::Operator::value, 0, fe::Operator::value, 0.5)
    .add(0, fe::Operator::value, 0, fe::Operator::value, fe::Side::outside, fe::laplace(fe::KernelPart::normal_y));
fe::MatrixOptions options;
options.threads = 0;  // every hardware thread; the same bits on one
fe::Matrix<T> v, m, a;
fe::assemble(V, v, options);
fe::assemble(M, m, options);
fe::assemble(A, a, options);
// <V 1, 1> / <1, 1> = 0.999667 (1 on the unit sphere), <(1/2 I + K) 1, 1> / <1, 1> = 1 (1, Gauss)
```

The sphere is the unit sphere cut into 128 curved triangles of order 2, made by a helper of the examples program; the water is at 500 Hz, so k = 2 pi / 3. The quotients <A 1, 1> / <1, 1> are the eigenvalues of the operators on the constants, 1 for V on the unit sphere, up to the error of the mesh, whose triangles approach the sphere, and 1/2 + 1/2 = 1 for (1/2 I + K) by Gauss's lemma, which holds exactly on any closed surface.

`add_local(test, test_op, trial, trial_op, c)` adds c times the single integral of (A_test v) . (A_trial u) over the common mesh of the two fields: the identity terms of the jump relations. A complex kernel or coefficient in a real operator does not compile, so nothing becomes complex unless the operator is. The members `num_tests()` and `num_trials()` count the fields, `test(i)` and `trial(j)` return them, and `rows()`, `cols()`, `row_offset(i)`, `row_size(i)`, `col_offset(j)` and `col_size(j)` place their blocks. `model()` and `quadrature()` return the arguments of the constructor.

The hypersingular operator of Helmholtz is written in Maue's form, with a coefficient taken from the medium:

```cpp
// <W p, q> = integral of G curlS p . curlS q - k^2 integral of (n_x . n_y) G p q.
auto W = fe::boundary_operator<C>(model, {{&p1}});
W.add(0, fe::Operator::curlS, 0, fe::Operator::curlS, fe::Side::outside, fe::helmholtz())
    .add(0, fe::Operator::value, 0, fe::Operator::value, fe::Side::outside, fe::helmholtz(fe::KernelPart::normals),
         [](const fe::Medium<C>& water) { return -water.wavenumber() * water.wavenumber(); });
fe::DenseMatrix<C> w;  // empty: in RAM or on disk as the budget decides
fe::assemble(W, w, options);
// <W 1, 1> / <1, 1> = -1.20084 + -1.74649 i, exact -1.20015 + -1.74772 i
```

The exact value is -i k^3 j_0'(k) h_0'(k), the eigenvalue of W on the constants of the unit sphere. The surface curl uses the normal of the term, so it changes sign with the side; the products of two of them do not.

**Assembly.** `fe::assemble(op, A, options)` assembles into an Eigen matrix or a `DenseMatrix`, with the rule of module 5: an empty storage is sized and filled, a filled one is added into and must have the size of the operator. An empty Eigen matrix that does not fit in the budget of `options.memory` throws `std::runtime_error` before it is allocated; an empty `DenseMatrix` goes to disk as the budget decides, and is then assembled by panels of columns in RAM. Section 40.6 describes the assembly into a `BlockMatrix`. The assembly runs on `options.threads` threads and gives the same bits for any number of them.

**Integration of the pairs of cells.** The assembly loops over the pairs of cells. The integration rules of a pair never depend on the kernel: they give reference points and weights, the kernel is evaluated at them afterwards, on whole batches. `fe::BemQuadrature`, the last argument of the constructors, sets them:

- the pairs of cells more than `near` (2) times the larger diameter apart use the rules of module 0 of degree `degree` (4) on each cell, which have 6 points on a triangle; the values of the operators on each cell are computed once and reused for every pair, and a test cell meets its distant trial cells in batches of about 512 pairs of points;
- among them, the pairs of cells of a surface more than `far` (4) times the larger diameter apart use the rules of degree `far_degree` (2), which have 3 points on a triangle and make these pairs four times cheaper, on the cells where they are accurate enough (see below);
- the pairs between half a diameter and `near` diameters apart use the rules of degree `near_degree` (8) in the same way;
- the closer pairs that do not touch get a tree of sub-pairs: the pairs of parts of the two cells closer than half their size are split into the pairs of their children (4 triangles or quadrangles, 2 lines), at most `subdivisions` (6) times, and the others get the rules of degree `near_degree`, as whole cells half their diameter apart, so that the cost goes where the distance asks for it;
- the touching pairs (identical cells, a common edge, a common vertex) get relative-coordinate rules of Sauter-Schwab type, built for any pair of shapes and cached per configuration, with `singular_order` (5, 5 and 4) Gauss points per direction: Gauss-Jacobi rules along the rays in 3D, for the 1/r^2 of the double layers, tractions and gradients between two cells that meet at an angle as well as for 1/r, and rules exact for p(s) + q(s) log s for the logarithm of 2D. The rules are the same for every kernel. Their points depend only on the configuration of the pair (the shapes, where the shared vertex, edge or face lies in each cell, the order), so the spaces tabulate their functions and their geometry at them once, as at the points of the rules of module 0, and a touching pair costs only the products of these tables with the nodes of its cells, the kernel and the local matrix.

**The far pairs.** The rule of degree `far_degree` serves the cells on which it integrates the functions as the one of `degree` does, to 1e-4. This is the case on flat cells, and on curved cells that are small for their curvature. The assembly checks each cell. On spheres of 32 cells of order 3 or 4, for example, 3 points would make an error of 2e-3, and these cells keep their 6 points.

The assembly does not compare the cells with the wavelength: the mesh is yours, and so is its size. On a sphere whose wavelength holds 10 cells, this rule makes an error of 2e-5 on the matrix, relative to its norm; with 6 cells, the error is about 1e-4, and with 5 cells 2e-4. Set `far_degree` to 4 for coarser meshes.

Setting `far_degree` to `degree` removes this rule. Lines never use it, and neither do the potentials of section 40.9.

`degree_rule`, a function that returns the degree of the rules of a pair from the distance of its cells, the diameter of the test cell and that of the trial cell, replaces `degree`, `near_degree`, `near` and the rule of the far pairs for the pairs more than half a diameter apart. A kernel that decays faster than these rules can follow takes the path of section 40.5 instead. The rules of the touching pairs, and the point rules of the potentials of section 40.9, come from singint, the library of singular integration of the author of the framework, adapted in `modules/bem/src/singular/`.

These degrees and numbers of points are those for functions of degree up to 2. The assembly raises them for each pair of spaces beyond: with e the mean degree of the two spaces, rounded up, minus 2, it adds e to `singular_order` and 2 e to `degree` and `near_degree`. The numbers of the far pairs and of the common vertices are for functions of degree up to 1, and grow in the same way from there: with functions of degree 2, the far pairs use `degree` like the others, and the common vertices 5 points. The degree of RT_k and of the other vector families counts as k + 1. With the rules left as they are, P4 functions would lose the single layer to 1e-2; with the raised ones, its error is 2e-5 on 32 triangles of order 4.

The accuracy of the rules of the touching pairs is the following, as the distance of the matrix from the one with 13 points per direction, relative to its norm, with P1 functions: on the unit square cut into 8 flat triangles, on the cube cut into 12, whose edges are the hardest case, and on a sphere of 32 curved triangles of order 2.

| `singular_order` | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|
| single layer, square | 6e-5 | 1e-5 | 2e-6 | 3e-7 | 4e-8 |
| single layer, sphere | 8e-6 | 9e-7 | 1e-7 | 1e-8 | 2e-9 |
| double layer, cube | 6e-4 | 1e-4 | 2e-5 | 3e-6 | 5e-7 |
| double layer, sphere | 9e-6 | 1e-6 | 2e-7 | 3e-8 | 5e-9 |
| gradient, cube | 7e-4 | 1e-4 | 2e-5 | 4e-6 | 8e-7 |
| gradient, sphere | 4e-5 | 4e-6 | 3e-7 | 3e-8 | 4e-9 |

The table gives the three numbers of `singular_order` the same value. The cells that only share a vertex are the most frequent neighbours, and the easiest: 4 points for them and 5 for the others, the default, give the same accuracy as 5 points everywhere on the cube and on the square, and at most 3e-6 on the sphere. The only case of the tests where it shows is a whole sphere made of 8 triangles of order 4, with 2e-4 instead of 4e-5 for the single layer. Two lines with a common vertex are as close as two cells with a common edge, so they take the second number.

The cost of a touching pair grows like the fourth power of the order. The integral of 1/|x - y| over the unit square squared is accurate to 2e-5 with triangles and 2e-8 with quadrangles at the default orders, and the integral of -log|x - y| over the unit segment squared is exact on one line and accurate to 4e-9 on ten. The gradient is strongly singular: its integral over two identical cells exists only as a principal value, which the rules give.

Gauss's lemma, (1/2 I + K) 1 = 0, is exact on any closed surface and measures the rules alone. At the default rules its residual is 7e-5 on the cube of 12 triangles, 4e-7 on the same cube of 6 quadrangles, and between 3e-7 and 6e-5 on spheres of only 8 triangles or 6 quadrangles of order 1 to 4. High orders pay on few cells: with functions of the order of the cells, the eigenvalues of V, K and W on a sphere of 32 triangles are accurate to 7e-2, 4e-3, 2e-3 and 2e-4 at orders 1 to 4, which is the error of the geometry.

Between two concentric spheres of radii 1 and 1.02 cut into 128 curved triangles each, whose cells face each other at 5 % of their size, the double layer of the outer sphere tested on the inner one (whose exact value is -1 by Gauss's lemma) is accurate to 1e-6 with the tree of sub-pairs, the accuracy of the rules of degree `near_degree` at half a diameter, and to 1.7 without it (`subdivisions` = 0). On the machine of the tests (8 cores, 16 hardware threads), the single layer of P1 takes 0.2 seconds on one thread and 0.04 seconds on 8 threads for 128 flat triangles, 1.2 and 0.2 seconds for 512 curved triangles of order 2, and 5.6 and 0.9 seconds for 2048 of them. A touching pair takes about 0.14 ms at the default orders, for about 1900 pairs of points.

### 40.5 More kernels, and kernels that decay

Besides Laplace and Helmholtz, the module has the fundamental solutions of five more equations, each with its family:

| Kernel | Equation | Values | Dimensions | Parts | Family, and what it reads from the medium |
|---|---|---|---|---|---|
| `ModifiedHelmholtz<T, SpaceDim>(kappa)` | -lap u + kappa^2 u = 0 | real, scalar | 2, 3 | all five | `modified_helmholtz()`: `screening()` |
| `Lame<T, SpaceDim>(lambda, mu)` | elastostatics | real, SpaceDim x SpaceDim | 2, 3 | value, normal_y, normal_x | `lame()`: `lame_lambda()`, `lame_mu()` |
| `Stokes<T, SpaceDim>(mu)` | Stokes flow | real, SpaceDim x SpaceDim | 2, 3 | value, normal_y, normal_x | `stokes()`: `viscosity()` |
| `Navier<T, SpaceDim>(lambda, mu, rho, f)` | time-harmonic elastodynamics | complex, SpaceDim x SpaceDim | 2, 3 | value, normal_y, normal_x | `navier()`: `lame_lambda()`, `lame_mu()`, `density()`, `frequency()` |
| `Maxwell<T>(k)` | time-harmonic electromagnetism | complex, 3 x 3 | 3 | value, gradient_x | `maxwell()`: `wavenumber()` |

The families of the real kernels take the real part of a coefficient of the medium, and throw `std::invalid_argument` when its imaginary part is not zero, so a damped solid takes Navier and not Lame.

**Modified Helmholtz.** G = K_0(kappa r) / (2 pi) in 2D and exp(-kappa r) / (4 pi r) in 3D, with the five parts of the Laplace kernel. It is the Helmholtz kernel at k = i kappa, real, and kappa = 0 in 3D gives the Laplace kernel; kappa < 0, and kappa = 0 in 2D, throw `std::invalid_argument`. K_0 and K_1 come from the Hankel functions of section 40.3 on the imaginary axis, K_nu(x) = (i pi / 2) i^nu H_nu^(1)(i x).

**Elastostatics and Stokes flow.** The tensor kernels are SpaceDim x SpaceDim matrices, which a term uses with `Product::dot` between fields of SpaceDim copies (a displacement or a velocity, numbered copy after copy). With d = x - y, r = |d|, d^ = d / r and the Poisson ratio nu = lambda / (2 (lambda + mu)) (plane strain in 2D), their parts are:

- `value`: Kelvin's solution U = [(3 - 4 nu) I + d^ d^T] / (16 pi mu (1 - nu) r) in 3D and [-(3 - 4 nu) log(r) I + d^ d^T] / (8 pi mu (1 - nu)) in 2D, the displacement at x of a unit force at y, symmetric;
- `normal_y`: T, whose entry (i, j) is component j of the traction at y, on the normal n_y, of the displacement U(. - x) e_i of a unit force at x: the double layer, as in Somigliana's identity u(x) = integral of U t - integral of T u in a medium whose normal points out of it, the same form as Green's representation of section 40.4;
- `normal_x`: T', whose entry (i, j) is component i of the traction at x, on the normal n_x, of the displacement U(. - y) e_j: the adjoint double layer.

Stokes flow of viscosity mu is the limit nu = 1/2: the Stokeslet [I + d^ d^T] / (8 pi mu r) in 3D and [-log(r) I + d^ d^T] / (4 pi mu) in 2D, and the stresslet 3 (d^ . n_y) d^ d^T / (4 pi r^2) in 3D and (d^ . n_y) d^ d^T / (pi r) in 2D, which includes the pressure. `Lame` throws `std::invalid_argument` for mu <= 0 and a bulk modulus lambda + 2 mu / SpaceDim <= 0, `Stokes` for a viscosity <= 0, and both for the parts `gradient_x` and `normals`.

```cpp
// One pair of points at distance 1 along z, with the normal n_y = z at y.
fe::ModifiedHelmholtz<T, 3>{2.0}(p, g);                       // exp(-2) / (4 pi)
fe::Lame<T, 3>{121e9, 81e9}(p, u);                            // Kelvin's solution in steel, 3 x 3, column-major
fe::Lame<T, 3>{121e9, 81e9, fe::KernelPart::normal_y}(p, t);  // its traction at y on n_y
fe::Stokes<T, 3>{1e-3, fe::KernelPart::normal_y}(p, s);       // the stresslet: 3 / (4 pi) d^ d^T here
// modified Helmholtz 0.0107696, Kelvin U_zz 9.82438e-13 and U_xx 6.31815e-13, traction T_zz 0.193179, stresslet T_zz 0.238732
```

A rigid motion strains nothing, so it has no traction, and Somigliana's identity on the boundary gives (1/2 I + K) u = 0 inside a body. On the steel ball, with the displacement as 3 copies of P1:

```cpp
using RealModel = fe::BemModel<T, 3, fe::Medium<T>>;  // real media: the operators are real
const RealModel solid({fe::Medium<T>::elastic(0, 0, 121e9, 81e9, 7850), fe::Medium<T>::other(1)}, {{&sphere, 0, 1}});
const fe::FunctionSpace<T, 2, 3> p1(sphere, fe::Family::Lagrange, 1);
auto A = fe::boundary_operator<T>(solid, {{&p1, 3}});
A.add_local(0, fe::Operator::value, 0, fe::Operator::value, 0.5)
    .add(0, fe::Operator::value, 0, fe::Operator::value, fe::Side::inside, fe::lame(fe::KernelPart::normal_y));
// ... assembled with the mass matrix M of the 3 copies, and applied to the translation u = (1, 0, 0):
// rigid translation of the steel ball: |(1/2 I + K) u| / |u / 2| = 5.6e-06
```

Like Gauss's lemma, this holds on any closed surface, and what is left is the error of the rules. The tests check the same for the rotations and for Stokes flow, on a cube and on spheres of order 2 to 4, and the identity (1/2 I + K) u = V t for the field of a force outside the ball, with Lame, Stokes, Navier and modified Helmholtz in 2D and 3D: the residuals converge like the interpolation of the fields.

**Elastodynamics.** `Navier<T, SpaceDim>(lambda, mu, rho, frequency, part)` is the Green tensor of time-harmonic elastodynamics, U = [G_s I + grad grad (G_s - G_p) / k_s^2] / mu, with G_s and G_p the Helmholtz kernels of the shear wavenumber k_s = omega sqrt(rho / mu) and of the pressure wavenumber k_p = omega sqrt(rho / (lambda + 2 mu)), the principal square roots, as in `Medium::elastic`. Its parts are those of Lame, to which it tends at low frequency. The coefficients may be complex, for a damped solid, and the decay of the kernel is the smaller imaginary part of the two wavenumbers. It throws `std::invalid_argument` for a frequency <= 0 (Lame is the static case), for mu, lambda + 2 mu or the density equal to 0, and for the parts `gradient_x` and `normals`. Near r = 0 the terms of the two waves cancel down to Kelvin's solution, so below |k_s r| = 1 in 3D and 2 in 2D the kernel takes their difference from series in which the cancelling terms are removed exactly (the regular parts of the Hankel functions H_1 to H_3 in 2D): its values keep their accuracy at every distance, and agree across that bound to 1e-11.

```cpp
fe::Navier<T, 3>{121e9, 81e9, 7850, 1e-3}(p, navier);  // 1 mHz
// Navier at 1 mHz against Lame: 1.4e-06
```

The difference is of the order of k_s r, 2e-6 for the shear waves of steel at 1 mHz.

**Maxwell.** `Maxwell<T>(k, part)` is the dyadic Green function (I + grad grad / k^2) G, with G = exp(i k r) / (4 pi r): the electric field at x of a unit current element at y is i omega mu times it. The part `gradient_x` gives its curl, the matrix of the cross product with grad_x G, which is the magnetic field of the current element. The dyadic function goes like 1/r^3, so its information declares it `Singularity::hyper`, and the boundary operators refuse it with `std::invalid_argument`: it serves the potentials of section 40.9, away from the interfaces. The operators of electromagnetism on the interfaces use the scalar Helmholtz kernel with surface divergences and curls instead.

```cpp
fe::Maxwell<T>{2.0, fe::KernelPart::gradient_x}(p, curl);
// curl of Maxwell (x, y) 0.111603 = -dG/dz 0.111603
E.add(0, fe::Operator::value, 0, fe::Operator::value, fe::Side::outside, fe::maxwell());
// throws "fe: BoundaryOperator::add: a hypersingular kernel has no Galerkin integral on..."
```

**Kernels that decay.** A kernel that declares a positive decay, `info().decay`, decays like exp(-decay r): the modified Helmholtz kernel (kappa), the Helmholtz kernel in a lossy medium (Im k), and Navier in a damped solid. When the decay is fast compared with the cells, such as a skin depth smaller than the cells, the rules of the touching pairs of section 40.4 cannot follow the kernel. The assembly then does two things, which use the declared decay and nothing else of the kernel:

- the pairs of cells where every kernel of the operator is below 1e-12 of its value at contact are skipped, and so are the sub-pairs of the tree of section 40.4;
- the touching pairs get radial pieces along the rays of their relative coordinates, 1 + ceil(log2(decay h)) of them for cells of size h: the first, of length about 1 / (decay h), keeps the singular rule, and the others, each twice as long as the one before up to [1/2, 1], get Gauss-Legendre rules, so that the cost grows like the logarithm of decay h.

The other pairs need nothing more. Their rules cannot follow the kernel across a cell, but a part of a cell at least half its size away from the other part, which the tree of sub-pairs ensures, is damped there by exp(-decay size / 2). Requiring in addition parts of at most 2 / decay changed the matrices below by at most 1e-7, and made the assembly of the close spheres below 20 times slower.

```cpp
// A screened medium with kappa = 40 around cells of about 0.45: the kernel decays 18 times over a cell.
const RealModel screened({fe::Medium<T>::screened(0, 40), fe::Medium<T>::other(1)}, {{&sphere, 0, 1}});
auto V = fe::boundary_operator<T>(screened, {{&p1}});
V.add(0, fe::Operator::value, 0, fe::Operator::value, fe::Side::inside, fe::modified_helmholtz());
// modified Helmholtz, kappa = 40: <V 1, 1> / <1, 1> = 0.0125003, error 2.1e-05
```

On the unit sphere, V 1 = (1 - exp(-2 kappa)) / (2 kappa). The table gives, on the sphere of 128 curved triangles of order 2 (about 0.45 across) and on 8 threads of the machine of the tests, the error of this quotient, and the distance of the whole matrix from the one assembled with finer rules (orders 7, `near_degree` 12), relative to its norm, with the path of decaying kernels and without it:

| kappa h | 0.5 | 4.5 | 18 | 45 |
|---|---|---|---|---|
| error of <V 1, 1> / <1, 1> | 8e-5 (the mesh) | 1.9e-5 | 2.1e-5 | 2.3e-5 |
| distance from the finer rules | 3e-6 | 9e-6 | 2e-5 | 2e-5 |
| the same without the path | 3e-6 | 6e-4 | 1e-2 | 0.4 |
| time of the assembly | 0.07 s | 0.30 s | 0.47 s | 0.56 s |
| the same without the path | 0.07 s | 0.08 s | 0.09 s | 0.08 s |

At kappa h = 0.5 the path does not start, since the rules of the cells resolve the decay.

The Helmholtz kernel in a conductor, with k = 30 (1 + i) on the same sphere, gives the eigenvalue (exp(2 i k) - 1) / (2 i k) to 2e-5, and the modified Helmholtz kernel on a circle of 64 lines, at kappa h = 4 and 40, gives I_0(kappa) K_0(kappa) to 2e-8 and 4e-8. Between two concentric spheres of radii 1 and 1.05 with kappa = 20, a gap of 1 / kappa and cells of 0.45, which interact through pairs that do not touch only, the single layer of the outer sphere on the inner one gives (R / kappa) exp(-kappa R) sinh(kappa) to 4e-4 with 128 cells per sphere and 2e-5 with 512, the error of the geometry across the gap; finer rules change it in the fourth digit only.

### 40.6 Several interfaces, and the formulations of the medium level

An operator may have several fields, on the meshes of several interfaces. Each pair of a test field and a trial field is a block, and each term goes to one block. The medium level of the module is this: the terms of a formulation are written once for a pair of fields, with the side of the interface, the family of the kernel and a callable for the coefficient, and the media of the model give the rest.

**The media that two interfaces share.** A term of the block (test, trial) is evaluated in a medium on a side of the interface of the test field, and adds nothing when this medium is not on a side of the interface of the trial field. With `Side::both`, a block is therefore the sum of the operators of the media that its two interfaces share: both media on the same interface, the medium between two interfaces, or none, in which case the block stays zero. The same terms in a double loop over the interfaces give the whole operator, whether the interfaces are nested, side by side, or meet.

**Oriented fields.** Some unknowns are defined with the normal of their mesh, such as the currents n x H and E x n of electromagnetism or a normal derivative, while the equations of a medium are written with the normal that points out of it. Such a field has its flag `oriented` set. It then enters a term with the sign s = +1 when the medium of the term is inside its interface, behind the normals, and s = -1 when it is outside, so a block between two oriented fields i and j is multiplied by s_i s_j. On a single interface, s_i s_j = 1 in both media. Between two nested interfaces it is -1 in the medium that separates them, which is inside the outer interface and outside the inner one. A right side follows the same rule: a source in a medium m enters the equation of an oriented test field with the sign s_i of m.

**An example: the PMCHWT formulation.** A core of radius 0.6 in a lossy shell of radius 1 is lit by a plane wave in vacuum. Each interface has two unknown currents, in the same space of Raviart-Thomas functions:

```cpp
// A core of radius 0.6 in a lossy shell of radius 1, in vacuum, where the wavenumber is 1.
const fe::Mesh<T, 2, 3> outer = unit_sphere(2), inner = unit_sphere(2, 0.6);
const T frequency = 299792458 / (2 * pi);
const fe::BemModel<T, 3> optics({fe::Medium<C>::electromagnetic(0, frequency, 1),
                                 fe::Medium<C>::electromagnetic(1, frequency, C(2, 0.1)),
                                 fe::Medium<C>::electromagnetic(2, frequency, 4)},
                                {{&outer, 1, 0}, {&inner, 2, 1}});
// On each interface, J = n x H and M = E x n in the same RT_0 space. They change sign with the normal: oriented.
const fe::FunctionSpace<T, 2, 3> rt_outer(outer, fe::Family::RT, 0), rt_inner(inner, fe::Family::RT, 0);
std::vector<fe::BoundaryField<T, 3>> currents;
for (const auto* rt : {&rt_outer, &rt_inner}) {
  currents.push_back({rt, 1, nullptr, true});  // J
  currents.push_back({rt, 1, nullptr, true});  // M
}
auto pmchwt = fe::boundary_operator<C>(optics, currents);
```

In a medium m, the tangential traces of the fields are those of the incident wave, if its source is in m, plus those of the currents: E = E_inc - eta T (sum of s_j J_j) + K (sum of s_j M_j) and H = H_inc - (1 / eta) T (sum of s_j M_j) - K (sum of s_j J_j), where <T u, v> = i k integral of G u . v + 1 / (i k) integral of G div u div v and <K u, v> = integral of v(x) . (grad_x G x u(y)). Multiplying by s_i and adding the two media of interface i cancels the traces, which are the same on both sides. What remains is the system [eta T, -K; K, T / eta], summed over the media, for a right side s_i E_inc, s_i H_inc:

```cpp
constexpr auto val = fe::Operator::value, div = fe::Operator::div;
const auto ik = [](const fe::Medium<C>& m) { return C(0, 1) * m.wavenumber(); };
const auto eta = [](const fe::Medium<C>& m) { return m.impedance(); };
const auto grad = fe::helmholtz(fe::KernelPart::gradient_x);
// The blocks [eta T, -K; K, T / eta] of every pair of interfaces, summed over the media that they share.
for (int i = 0; i < 2; ++i)
  for (int j = 0; j < 2; ++j) {
    const int J = 2 * i, M = 2 * i + 1, Jt = 2 * j, Mt = 2 * j + 1;  // test fields J, M; trial fields Jt, Mt
    pmchwt.add(J, val, Jt, val, fe::Side::both, fe::helmholtz(), [&](const auto& m) { return eta(m) * ik(m); })
        .add(J, div, Jt, div, fe::Side::both, fe::helmholtz(), [&](const auto& m) { return eta(m) / ik(m); })
        .add(M, val, Mt, val, fe::Side::both, fe::helmholtz(), [&](const auto& m) { return ik(m) / eta(m); })
        .add(M, div, Mt, div, fe::Side::both, fe::helmholtz(), [&](const auto& m) { return C(1) / (ik(m) * eta(m)); })
        .add(J, val, Mt, val, fe::Side::both, grad, C(-1), fe::Product::cross)
        .add(M, val, Jt, val, fe::Side::both, grad, C(1), fe::Product::cross);
  }
```

`fe::assemble(op, A, formats, options)` assembles into a `BlockMatrix` of module `linalg` (section 39.5), with one block per pair of fields:

```cpp
fe::BlockMatrix<C> Z;  // 4 x 4 blocks
fe::assemble(pmchwt, Z, {fe::Format::dense}, options);
// 4 x 4 blocks, 768 unknowns
```

The right sides are linear forms of module 5 on the spaces of the fields, placed at `row_offset`. The wave is in the vacuum, outside the outer sphere, hence the sign -1. The decomposition is the block LU of section 39.5, which takes the blocks by move:

```cpp
// The incident wave E = e_x exp(i z), H = e_y exp(i z) / eta_0: the linear forms <E, v> and <H, v> of module 5.
const T eta0 = optics.medium(0).impedance().real();
const auto wave = [](int axis, T amplitude) {
  return [=](const fe::PointsIn<T, 3>& x, fe::MatrixOut<C> values) {
    values.setZero();
    values.row(axis) = (C(0, 1) * x.row(2).cast<C>()).array().exp().matrix() * amplitude;
  };
};
auto traces = fe::linear_form<C>(rt_outer, 8, 2);
traces.add(val, outer, wave(0, 1), {}, 0).add(val, outer, wave(1, 1 / eta0), {}, 1);
fe::Matrix<C> incident;
fe::assemble(traces, incident);
// The wave is in medium 0, outside the outer sphere: the sign -1 of its oriented test fields. No source elsewhere.
fe::Matrix<C> x = fe::Matrix<C>::Zero(pmchwt.rows(), 1);
x.middleRows(pmchwt.row_offset(0), pmchwt.row_size(0)) = -incident.col(0);
x.middleRows(pmchwt.row_offset(1), pmchwt.row_size(1)) = -incident.col(1);
const fe::Decomposition<C> lu(std::move(Z), fe::Factorization::lu, options);
lu.solve(x, options.threads);
```

The incident forms also give the extinction cross-section, from the currents:

```cpp
// The extinction cross-section: eta_0 Re of the integral of E . conj(J) + conj(H) . M on the outer sphere.
const auto J = x.col(0).segment(pmchwt.row_offset(0), pmchwt.row_size(0));
const auto M = x.col(0).segment(pmchwt.row_offset(1), pmchwt.row_size(1));
const double extinction = eta0 * (J.dot(incident.col(0)) + incident.col(1).dot(M)).real();
// extinction 1.11787, exact 1.12489
```

The exact value is the Mie series of a coated sphere, for 128 curved triangles on each sphere. The tests compare the extinction with the series for a lossy magnetic sphere, a coated sphere, and a sphere next to an invisible one: the error falls from about 5 % with 32 cells per sphere to 0.5 % with 128. On a coated sphere, 32 triangles of order 4 with RT_2 currents bring it to 0.08 %.

**Formats and storage.** `formats` holds the format of each block, formats[test x num_trials() + trial], or a single one for every block. The format of a block with terms is dense or hierarchical (section 40.11). A block without term is zero and stores nothing. The new dense blocks are in RAM or on disk as the budget of `options.memory` decides for all of them together, and those on disk are assembled by panels of columns. A filled block matrix must have the blocks of the operator. Its blocks are added into in their own format, and its zero blocks are created where the operator has terms. The function throws `std::invalid_argument`, before it writes anything, for another number of formats, for blocks of other sizes, for a block with terms whose format is neither dense nor hierarchical, and for a sparse block or a block of the user where the operator has terms.

**What the blocks share.** The blocks whose fields have the same spaces and numbers of copies are assembled together, for every storage. They visit the pairs of cells once, with the same points and the same values of the functions. Equal kernels with the same normals are evaluated once, equal integrals are computed once, and each block is a combination of these integrals. On one interface, the PMCHWT operator has 12 terms, counting each medium, for 4 distinct kernels, G and grad G in each medium. On the machine of the tests, it takes 1.9 seconds on one thread for 128 curved triangles and 0.35 seconds on 8 threads, and 8.6 and 1.5 seconds for 512 triangles, about 3 times less than with each block assembled on its own. Fields that differ only by their bases share in the same way.

**Open interfaces and bases.** An interface may be open, such as a screen, with the same medium on both sides or two different ones. A jump across it, such as that of a potential, vanishes on its edge. The basis of a field removes the functions that do not: its columns are the combinations of the functions of the space that the field keeps, and the block is B_test^T A B_trial, computed without storing A when it does not fit in the memory. Here is a rigid screen in a flow of unit speed, the segment [-1, 1] of the plane cut into 64 lines:

```cpp
const fe::BemModel<T, 2, fe::Medium<T>> plane({fe::Medium<T>::other(0)}, {{&segment, 0, 0}});
// The jump p of the potential vanishes at the ends: P1 in the basis of the functions that are not on the edge.
const fe::FunctionSpace<T, 1, 2> p1(segment, fe::Family::Lagrange, 1);
const std::vector<fe::Index> edge = p1.boundary_dofs();  // sorted
std::vector<Eigen::Triplet<T>> entries;
for (fe::Index dof = 0; dof < p1.num_dofs(); ++dof)
  if (!std::binary_search(edge.begin(), edge.end(), dof)) entries.emplace_back(int(dof), int(entries.size()), 1);
Eigen::SparseMatrix<T> inside(p1.num_dofs(), static_cast<fe::Index>(entries.size()));
inside.setFromTriplets(entries.begin(), entries.end());

auto W = fe::boundary_operator<T>(plane, {{&p1, 1, &inside}});  // 63 x 63
W.add(0, fe::Operator::curlS, 0, fe::Operator::curlS, fe::Side::inside, fe::laplace());
fe::Matrix<T> w, load;
fe::assemble(W, w);
auto l = fe::linear_form<T>(p1, 1);
l.add(fe::Operator::value, segment, 1.0);
fe::assemble(l, load);
const fe::Vector<T> g = inside.transpose() * load.col(0);  // the right side in the basis
const fe::Vector<T> p = w.ldlt().solve(g);                 // inside * p: the values at the nodes
// 63 unknowns, integral of the jump 3.11885, exact 3.14159
```

The jump is 2 sqrt(1 - x^2), so its integral is pi. P1 functions approach its square root at the ends slowly, and the error, 0.7 %, is halved with the size of the lines. With the same medium on both sides of an interface, `Side::inside` gives the term once, while `Side::both` would add it twice, with opposite normals.

**Interfaces that meet.** Two interfaces may share an edge or a vertex, or even coincide. Their cells touch when their vertices are the same points, up to sqrt(epsilon) times the size of the cells, where epsilon is the precision of `T`, and such pairs get the same rules as the touching cells of one mesh. The meshes must match along the common line: the assembly does not detect cells that cross, or an edge that lies along a longer one. Cut into two meshes along its equator, a sphere gives the same single and double layers as in one mesh, to 1e-15 in double precision and 1e-6 in single precision.

### 40.7 Loop-star decompositions, for low frequencies

The operator T of electromagnetism has two parts, i k integral of G J . v and 1 / (i k) integral of G div J div v. When k tends to zero, the second part dominates by a factor 1 / k^2, but it does not see the currents without divergence. In the RT_0 functions, which mix both kinds of currents, the condition number therefore grows like 1 / k^2, and the part of the solution that has no divergence is lost in the rounding errors: this is the low-frequency breakdown. The remedy is a basis that keeps the two kinds of currents apart. `fe::loop_star` builds it.

```cpp
const fe::FunctionSpace<T, 2, 3> rt(sphere, fe::Family::RT, 0);
const fe::LoopStar<T> ls = fe::loop_star(rt);
// 192 functions: 65 loops, 127 stars, 0 global loops
```

The result holds three sparse matrices, `loops`, `stars` and `globals`. Their columns write the new functions in the RT_0 functions, with the coefficients +1 and -1.

- A loop is a current that turns around a vertex inside the surface. It is the surface curl of the hat function of the vertex, so it has no divergence. The loops of a closed part add up to zero, and one of them is left out.
- A star is a current that leaves a cell through its edges. The stars of a part add up to zero, and one of them is left out.
- A global loop is a current along a closed chain of cells that goes around a handle or a hole of the surface. It has no divergence either, and no combination of loops replaces it: the global loops complete the loops with the harmonic currents of the surface. There are 2 g of them on a part of genus g, plus b - 1 on a part with b boundary curves. A sphere and a disk have none, a torus has two, and a plate with three holes has three.

```cpp
// ring: a torus, as a closed grid of 12 x 6 quadrangles
const fe::FunctionSpace<T, 2, 3> rt_ring(ring, fe::Family::RT, 0);
const fe::LoopStar<T> on_ring = fe::loop_star(rt_ring);
// 144 functions: 71 loops, 71 stars, 2 global loops
```

Together, the three families are a basis of the space, so the solution is the same as in the RT_0 functions as long as these can give it. On an open part, they are a basis of the functions without flux through the boundary edges, which is the condition on the current of an open conductor, and no other basis is needed there. Where parts of a surface touch at a vertex only, each of them has its own loop around this vertex.

**In an operator.** Each family is the basis of a field (section 40.6). The current becomes two fields on the same space, or three when there are global loops, and the fields share their integrals, since they differ only by their bases. Here is the electric field integral equation (EFIE) of a perfectly conducting sphere of radius 1 m at 1 MHz:

```cpp
// A perfectly conducting sphere of radius 1 m at 1 MHz: k = 0.021.
const fe::BemModel<T, 3> radio({fe::Medium<C>::electromagnetic(0, 1e6, 1), fe::Medium<C>::perfect_conductor(1)},
                               {{&sphere, 1, 0}});
auto efie = fe::boundary_operator<C>(radio, {{&rt, 1, &ls.loops, true}, {&rt, 1, &ls.stars, true}});
const T k = radio.medium(0).wavenumber().real(), eta = radio.medium(0).impedance().real();
const T scale[2] = {1 / std::sqrt(k), std::sqrt(k)};  // of the loops, of the stars
constexpr auto val = fe::Operator::value, div = fe::Operator::div;
for (const int a : {0, 1})
  for (const int b : {0, 1})
    efie.add(a, val, b, val, fe::Side::outside, fe::helmholtz(), C(0, 1) * k * eta * scale[a] * scale[b]);
// The loops have no divergence: only the block of the stars has this term.
efie.add(1, div, 1, div, fe::Side::outside, fe::helmholtz(), eta / (C(0, 1) * k) * scale[1] * scale[1]);
fe::BlockMatrix<C> Z;
fe::assemble(efie, Z, {fe::Format::dense}, options);
```

Two points matter here. First, the term of the divergence is added to the block of the stars only. It is zero in the other blocks, and adding it there would bring back the rounding errors that the decomposition avoids. Second, the loops are divided by sqrt(k) and the stars multiplied by sqrt(k). The diagonal blocks then have limits when k tends to zero, the blocks between them vanish, and the condition number stays bounded. On a surface with global loops, a third field {&rt, 1, &ls.globals, true} gets the same terms and the same scale as the loops.

The right side and the solution go through the same bases and scales. `incident` holds the integrals of E_inc . v for the RT_0 functions v, a linear form of module 5 like the one of section 40.6:

```cpp
fe::Matrix<C> x(efie.rows(), 1);
x.middleRows(efie.row_offset(0), efie.row_size(0)) = -scale[0] * (ls.loops.transpose() * incident);
x.middleRows(efie.row_offset(1), efie.row_size(1)) = -scale[1] * (ls.stars.transpose() * incident);
const fe::Decomposition<C> lu(std::move(Z), fe::Factorization::lu, options);
lu.solve(x, options.threads);
// The current J = n x H, back in the RT_0 functions.
const fe::Matrix<C> J = scale[0] * (ls.loops * x.middleRows(efie.row_offset(0), efie.row_size(0))) +
                        scale[1] * (ls.stars * x.middleRows(efie.row_offset(1), efie.row_size(1)));
// k = 0.0209585, magnetic dipole -6.26882, static -6.28319
```

The magnetic dipole is half the integral of x ^ J, along y and for an incident field H of unit amplitude. A small sphere has the static dipole -2 pi, up to a relative error of the order of k^2. This right side is accurate at any frequency for a plane wave, whose static part is uniform and integrated exactly. For a source whose static E field is not, such as an electric dipole, the integration error of L^T b grows like 1 / k^2 compared with its value, and the rows of the loops must come from H instead, by the theorem of Stokes: the ready-made formulation of section 40.8 does this. The tests also go down to k = 1e-9. With 128 triangles, both the electric and the magnetic dipole keep their errors of 0.3 % and 0.2 %, while the magnetic dipole computed in the RT_0 functions is wrong by 97 %. On a sphere, a torus and a plate with a hole, the condition numbers are 220, 850 and 64 at k = 1e-2 and at k = 1e-5. In the RT_0 functions, they are about 2e5 at k = 1e-2 and 2e11 at k = 1e-5.

**Limits.** The decomposition exists for the family RT of order 0, on triangles, quadrangles and meshes of both, with cells of any order. Another family or order, a broken space and a mesh with hanging edges throw `std::invalid_argument`. Junctions, where three cells or more share an edge, and surfaces with one side only are refused before that, by the constructor of the space. `fe::loop_star` only looks at how the cells are joined, and takes about 15 ms for 25 000 cells. The decomposition removes the effect of the frequency, not that of the mesh: the condition number of the scaled matrix is 22, 230 and 2500 on spheres of 8, 32 and 128 triangles. This is harmless for an LU decomposition, but an iterative solver needs a preconditioner.

### 40.8 Sources and ready-made formulations

The high level chooses the equations from the media of the model. `fe::AcousticFormulation` treats fluids, rigid and soft bodies in 2D and 3D, and `fe::MaxwellFormulation` treats dielectric, lossy, magnetic and perfectly conducting media in 3D. A formulation is built on the medium level: it makes the spaces on the meshes of the model, fills a `BoundaryOperator`, which the user assembles into any storage, and computes the right sides of its sources.

**Sources.** A source has an id, unique among the sources of a formulation, and the id of the medium it radiates in. The standard sources are the following.

- `AcousticPlaneWave<T, SpaceDim>(id, medium, direction, amplitude = 1)` is p = amplitude exp(i k d . x), where d is the unit vector of the direction.
- `AcousticPointSource<T, SpaceDim>(id, medium, position, amplitude = 1)` is a monopole: p is the amplitude times the fundamental solution, exp(i k r) / (4 pi r) in 3D and (i / 4) H_0(k r) in 2D.
- `ElectromagneticPlaneWave<T>(id, medium, direction, polarization)` is E = polarization exp(i k d . x) with H = d ^ E / eta. The polarization is orthogonal to the direction, gives the amplitude, and may be complex.
- `ElectricDipole<T>(id, medium, position, moment)` is an electric dipole. Its moment is that of its current, in A m, which is -i omega times the dipole moment.

**A source of the user** derives from `AcousticSource` or `ElectromagneticSource` and writes one function, `incident`, which gives the incident fields at a batch of points. It receives the wavenumber of the medium, and also the impedance in electromagnetism. Its values are p and grad p in acoustics, E and H in electromagnetism. Here are two monopoles out of phase:

```cpp
/// Two monopoles out of phase: an acoustic dipole along z at x0, of spacing d.
class AcousticDipole final : public fe::AcousticSource<T, 3> {
 public:
  AcousticDipole(int id, int medium, const Eigen::Vector3d& x0, double d)
      : fe::AcousticSource<T, 3>(id, medium), x0_(x0), d_(d) {}
  void incident(C k, fe::PointsIn<T, 3> x, fe::MatrixOut<C> values) const override {
    values.setZero();
    for (const double sign : {1.0, -1.0}) {
      const Eigen::Vector3d s = x0_ + sign * d_ / 2 * Eigen::Vector3d::UnitZ();
      for (Eigen::Index j = 0; j < x.cols(); ++j) {
        const Eigen::Vector3d r = x.col(j) - s;
        const double n = r.norm();
        const C g = std::exp(C(0, 1) * k * n) / (4 * pi * n);
        values(0, j) += sign * g;                                                       // p
        values.col(j).tail<3>() += sign * g * (C(0, 1) * k - 1 / n) / n * r.cast<C>();  // grad p
      }
    }
  }

 private:
  Eigen::Vector3d x0_;
  double d_;
};
```

The formulations integrate the incident fields over the cells, with the degree `near_degree` of `BemQuadrature` plus twice that of the functions. A source closer to an interface than the size of its cells needs a larger `near_degree`.

**Acoustics.** A rigid sphere in water receives three sources. The right sides have one column per source, in the order of the list, and `column(id)` finds the column of a source:

```cpp
// A rigid sphere in water at 500 Hz, lit by a plane wave, by a monopole and by the dipole of the user.
const fe::BemModel<T, 3> model({fe::Medium<C>::acoustic(0, 500, 1500, 1000), fe::Medium<C>::rigid(1)}, {{&sphere, 1, 0}});
const fe::AcousticPlaneWave<T, 3> wave(1, 0, {0, 0, 1});          // id, medium, direction, amplitude = 1
const fe::AcousticPointSource<T, 3> monopole(2, 0, {0, 0, 3});    // id, medium, position, amplitude = 1
const AcousticDipole dipole(3, 0, {0, 0, 3}, 0.05);               // the class of the user above
fe::AcousticOptions acoustic_options;
acoustic_options.order = 2;  // P2 for p, DG of order 1 for dp/dn
const fe::AcousticFormulation acoustics(model, {&wave, &monopole, &dipole}, acoustic_options);

fe::DenseMatrix<C> A;
fe::assemble(acoustics.op(), A, options);
fe::Matrix<C> x;
acoustics.right_sides(x);  // one column per source
const fe::Decomposition<C> lu(std::move(A), fe::Factorization::lu, options);
lu.solve(x, options.threads);
// 258 unknowns, |p| = 1.68261 where the wave meets the sphere, exact 1.68624
```

The unknowns of each interface depend on its two media. They follow the order of the interfaces in the model, and `op().trial(j)` gives the space and the basis of unknown j.

| Interface | Unknowns | Equations |
|---|---|---|
| between two fluids | p, then dp/dn seen from the outside medium | the sums of the equations of the two media, a first-kind system of PMCHWT type |
| a fluid and a rigid medium | p | Burton-Miller, or the direct second-kind equation |
| a fluid and a soft medium | dp/dn | Burton-Miller, or the single layer |
| an open interface with a rigid side | the jump of p | the hypersingular operator |
| an open interface with a soft side | the jump of dp/dn | the single layer |

- p and (1 / rho) dp/dn are continuous between two fluids, and n is the normal of the mesh. p is in the Lagrange space of order `AcousticOptions::order`, and dp/dn in the DG space one order below.
- An open interface with a rigid or a soft side is a screen: the fluid is on both of its sides. The jump is the value on the side of the fluid that the model gives, minus the value on the other side. The jump of p vanishes on the edge, so the functions of the edge are left out, through the basis of the field.
- The equations of Burton and Miller (`burton_miller`, on by default) combine the equation of p with that of its normal derivative. Without them, the exterior problem has no unique solution at the frequencies where the inside of the body resonates. On a sphere of radius 1 at k = pi, the first of these frequencies, the condition number is 15 900 without the combination and 9 with it for a rigid sphere, 11 900 and 3 for a soft one. The combination also stays well conditioned down to the frequency 0 in 3D, and its eigenvalues stay on the right of the origin, which helps the iterative solvers.
- When all the fluids share their outside medium, the operator between fluids is symmetric, and `Factorization::ldlt` applies.

Compared with the exact series for rigid, soft and fluid spheres and cylinders, alone or as the core of another fluid, the error of p in the L2 norm is within 10 % of that of its best approximation in its space, and that of dp/dn within 20 % in most cases.

**The rules and the wavelength.** The default rules of `BemQuadrature` suit cells shorter than about a third of the wavelength. With functions of order 3 and 4 on longer cells, they limit the accuracy: on a fluid cylinder of radius 1 cut into 8 lines, with k = 3 inside and 2 outside, dp/dn has an error of 7.7e-3 with the default rules, and 2.1e-3 with 4 more in `singular_order` and 8 more in the two degrees, for a best approximation at 1.9e-3. The field `quadrature` of the options takes richer rules.

**Electromagnetism.** `fe::MaxwellFormulation` is the PMCHWT formulation of section 40.6 on every interface. Its unknowns are the currents J = n x H, then M = E x n. By default they are the classical ones: both currents in the Raviart-Thomas space RT_k of order `MaxwellOptions::order`, 0 by default and any order on request.

```cpp
// A sphere of lossy glass, of radius 1, in the vacuum where k = 1, lit by a plane wave.
const T frequency = 299792458 / (2 * pi);
const fe::BemModel<T, 3> model({fe::Medium<C>::electromagnetic(0, frequency, 1),
                                fe::Medium<C>::electromagnetic(1, frequency, C(2.25, 0.3))},
                               {{&sphere, 1, 0}});
const fe::ElectromagneticPlaneWave<T> wave(1, 0, {0, 0, 1}, {1, 0, 0});  // id, medium, direction, polarization of E
// PMCHWT with the classical currents: J and M in RT_0.
const fe::MaxwellFormulation classical(model, {&wave});
fe::BlockMatrix<C> Z;
fe::assemble(classical.op(), Z, {fe::Format::dense}, options);
fe::Matrix<C> b;
classical.right_sides(b);
fe::Matrix<C> x = b;
const fe::Decomposition<C> lu(std::move(Z), fe::Factorization::lu, options);
lu.solve(x, options.threads);
const T eta0 = model.medium(0).impedance().real();
const double extinction = -eta0 * x.col(0).dot(b.col(0)).real();  // the extinction cross-section
// 2 unknowns of 192 functions, extinction 1.51508, exact 1.52206
```

On an interface with a perfect conductor, M vanishes, and the equations reduce to that of E on the other side, the EFIE. On an open interface, such as a conducting plate, the currents have no flux through the edge. Any medium with `wavenumber()` and `impedance()` is accepted, including a medium type of the user. Higher orders pay: on 24 quadrangles of order 4, RT_2 currents give the extinction of a glass sphere and of a conducting sphere to 2e-5.

**The loop-star option.** The classical currents suit the frequencies where the cells are not very small compared with the wavelength. For low frequencies, `MaxwellOptions::loop_star` splits each current into its loops, its stars and its global loops (section 40.7), one unknown each, without the empty ones. It is off by default, and it needs RT_0.

```cpp
// The same with the loop-star decomposition, for low frequencies.
fe::MaxwellOptions with_loops;
with_loops.loop_star = true;
const fe::MaxwellFormulation split(model, {&wave}, with_loops);
// 4 unknowns: 65 loops and 127 stars of J, then of M, extinction 1.51508
```

The rest of the program does not change. The functions of each part are scaled, so that nothing else is needed for the condition number to stay bounded: on a sphere and a torus, of glass or conducting, it is between 94 and 667 at k = 1e-3 and at k = 1e-5, while that of the classical currents goes from 1e7 to 1e11 on the conductors and exceeds 1e11 on the glass. The option also takes care of two losses of accuracy. The static field of a loop has no circulation along another loop, and the kernel of these blocks leaves it out. The right sides of the loops come from the theorem of Stokes, <E, curlS h> = i k eta <n . H, h>, so that a source with a large static field, such as an electric dipole, does not hide its magnetic part. The dipoles induced in a small sphere have the same errors at k = 1e-3 and at k = 1e-8, 0.2 % to 0.3 % with 128 triangles.

The current in the RT functions is the sum of its parts, each the basis of its unknown times the solution. The first half of the unknowns of an interface are the parts of J, and the second half those of M:

```cpp
// The currents in the RT_0 functions: the parts of J are the first half of the unknowns of an interface.
fe::Vector<C> J = fe::Vector<C>::Zero(classical.op().col_size(0));
for (int j = 0; j < split.op().num_trials() / 2; ++j)
  J += *split.op().trial(j).basis * y.col(0).segment(split.op().col_offset(j), split.op().col_size(j));
// difference between the two J: 1.3e-05
```

The two solutions are the same up to the integration rules. The assembly takes 3.2 seconds with the option and 1.9 without it on one thread, and 0.6 and 0.35 on 8 threads, for 128 curved triangles.

**Limits.** Two interfaces that meet along an edge (in 2D, at a vertex) throw `std::invalid_argument`: the junctions of three media are not handled, and an interface between two media must be one mesh. Interfaces that touch at a vertex in 3D are accepted. An interface with the same medium on both sides, a medium of another kind, two sources with the same id, and a source in a medium without field throw too. An open interface between two fluids gives a warning. The formulations keep the addresses of the model and of the sources, which must outlive them.

### 40.9 Post-processing: potentials, fields and media

Once the traces or the currents are known, the fields follow everywhere from the representation formulas. The ready-made formulations give them directly. The class `fe::Potential` lets the user write any other formula, term by term, like an operator with one integral instead of two.

**The fields of the formulations.** `pressure` gives the total pressure of an acoustic formulation at any points, and `fields` the total E and H of an electromagnetic one. They find the medium of each point, evaluate what its interfaces radiate into it, and add the incident waves of the sources of this medium. They take the solutions with one column per source, and write one column per source too. `far_field` gives the radiated field in the far zone.

```cpp
// The rigid sphere of section 40.8 in a plane wave; x is the solution of the formulation `acoustics`.
// In front of the ball, behind it, inside it, and on its surface.
fe::PointMatrix<T, 3> points(3, 4);
points.col(0) << 0, 0, -1.5;
points.col(1) << 0, 0, 3;
points.col(2) << 0, 0, 0.5;
points.col(3) << 0, 0, -1;
fe::EvaluationOptions evaluation;
evaluation.threads = 0;
fe::Matrix<C> p(points.cols(), 1);  // one row per point, one column per source
acoustics.pressure(x, points, p, evaluation);
// |p| = 1.12493 in front, exact 1.12571; 1.11129 behind, exact 1.11137; 0 inside; 1.68395 on the surface, exact 1.68624
fe::PointMatrix<T, 3> directions(3, 2);
directions << 0, 0, 0, 0, -1, 1;
fe::Matrix<C> far(2, 1);
acoustics.far_field(x, directions, far, evaluation);
// |p_far| = 0.427973 backwards, exact 0.428816; 0.585166 forwards, exact 0.585977
```

- The fields are 0 in a medium without field, such as a rigid ball or a perfect conductor.
- On an interface, the fields are the limits from its outside medium, or from the inside one when the outside one has no field. So the pressure on a rigid ball is that of the water.
- The far field in the direction e is defined by p(r e) = p_incident + exp(i k r) / r p_far(e) when r tends to infinity, with sqrt(r) in the place of r in 2D. It is that of the medium which extends to infinity, and the function throws `std::invalid_argument` when this medium has no field. The directions need not be unit vectors.

In electromagnetism, each point has three rows, its three components, in E and in H:

```cpp
// The sphere of lossy glass of section 40.8 in a plane wave; x is the solution of the formulation `maxwell`.
const fe::PointMatrix<T, 3> centre = Eigen::Vector3d(0, 0, 0);
fe::Matrix<C> E(3, 1), H(3, 1);  // 3 rows per point, one column per source
maxwell.fields(x, centre, E, H);
// The optical theorem: the extinction from the far field in the direction of the wave.
fe::Matrix<C> far(3, 1);
maxwell.far_field(x, fe::PointMatrix<T, 3>(Eigen::Vector3d(0, 0, 1)), far);
const double extinction = 4 * pi * far(0).imag();  // times |E|^2 / k = 1
// |E| = 0.896167 at the centre, exact 0.897587; extinction 1.51508, exact 1.52206
```

The formulations work in the same way with the classical currents and with the loop-star option. With the option, the fields inside a small glass sphere are accurate to 0.4 % at k = 1e-3 and at k = 1e-7, with 128 triangles.

**Potentials of the user.** `fe::potential<Scalar>(model, fields, components)` makes a potential with a number of values per point. `add(field, op, side, kernel, coefficient = 1, product = dot, row = 0)` adds the integral over the interface of K(x, y) product (A u)(y). The medium on the given side gives the kernel and the coefficient, the normal points out of this medium, and an oriented field takes its sign, as in the operators. The result goes to the components from `row` on, so that one potential can hold E and H. The same pressure as above, by hand, is p = p_inc - K p:

```cpp
const auto& p2 = *acoustics.op().trial(0).space;
auto scattered = fe::potential<C>(model, {{&p2}}, 1);
scattered.add(0, fe::Operator::value, fe::Side::outside, fe::helmholtz(fe::KernelPart::normal_y), C(-1));
fe::Matrix<C> values = (C(0, 1) * model.medium(0).wavenumber() * points.row(2).cast<C>()).array().exp().matrix().transpose();
fe::evaluate(scattered, points, x, values, evaluation);  // added to the incident wave
// |p| = 1.12493, 1.11129 by hand, 5e-05 inside
```

`fe::evaluate` adds the potentials to `values`: component a of point j is at the row components x j + a, with one column per column of the coefficients. It does not look for the medium of the points, and the formula gives its value everywhere: here the total pressure in the water, and 0 in the ball. The coefficients of the fields follow each other as the columns of an operator with the same trial fields: `size()` is their number, `offset(i)` the place of those of field i, and `components()`, `num_fields()`, `field(i)`, `model()` and `quadrature()` return what the potential was made with.

Every kernel is accepted, those of the user and the hypersingular ones included, such as the dyadic function of Maxwell. There is no normal at the point x: a kernel that reads it gets NaN.

**Accuracy near the interfaces.** The cells far from a point use the rules of degree `degree`, those closer than `near` diameters the rules of degree `near_degree`, as in the operators. The cells closer than half their size get a polar rule around their closest point, which follows the peak of the kernel at any distance. On an interface, a potential has a different limit on each side. Each term gets the limit from the side of its medium, whatever its kernel: the close cells are evaluated at three points inside the medium, at 1 to 3 times 1e-4 of a cell, and extrapolated. The points closer than that to the interface are extrapolated too.

The following table gives the errors of Green's formula for a harmonic function and for its gradient, which is exact on any closed surface and so measures the evaluation alone. They are the largest ones over points in a cell, near its edge and at a vertex, from both sides, with the default rules. The distances are relative to the size of the cells.

| Distance | 0.3 | 0.05 | 1e-3 | 1e-7 | 0 |
|---|---|---|---|---|---|
| sphere of 32 triangles of order 3 | 3e-5 | 3e-5 | 2e-5 | 2e-5 | 2e-5 |
| its gradient (hypersingular kernel) | 1e-4 | 3e-4 | 2e-4 | 3e-4 | 3e-4 |
| cube of 12 triangles | 6e-6 | 9e-6 | 5e-6 | 5e-6 | 5e-6 |
| its gradient | 3e-5 | 5e-5 | 5e-5 | 1e-4 | 4e-5 |

The gradient is the hardest case: its kernel goes like 1 / r^3, and loses its digits next to an interface in single precision. The functions u and the double layers do not.

**Cost.** By default, the evaluation has no matrix: every point meets every cell, in parallel over the points, with the same bits for any number of threads. The densities are computed once, and the kernels are evaluated once for up to 32 right sides. On the machine of the tests, with the Helmholtz double layer, a point costs about 15 ns per point of the rules on one thread: 0.19 ms for 2048 triangles. A point close to the surface takes 0.5 to 2 ms, and a limit on the surface 5 to 10 ms, on one thread. Eight threads divide these times by 4 to 6. For many points and many cells, section 40.10 gives a faster method.

**The medium of a point.** `fe::locate_media(model, points, options)` gives the id of the medium of each point, and -1 on an interface:

```cpp
const std::vector<int> media = fe::locate_media(model, points);
// media 0 0 1 -1
```

It computes the winding number of each closed interface around the points, which is the double layer of the constant 1, so that it needs no ray and has no special case at the edges. The interfaces may be nested, have several parts, or have their normals pointing into the enclosed medium. The open interfaces do not separate media. A model without closed interface has a single medium around them, and every point gets the medium with a field of the first interface, the outside one if both have a field. Closed interfaces that cross have no consistent answer: the function throws `std::invalid_argument` when it meets a point where they disagree.

### 40.10 Fast evaluation with the FFM

The dense evaluation of section 40.9 costs (number of points) x (number of cells), which becomes long for a fine cut through a fine mesh. The Fast Free Memory method (FFM) groups the points and the cells in boxes, computes the interactions of the boxes that are far from each other with few operations, and stores almost nothing. Its cost is nearly proportional to the number of points plus the number of cells. The framework runs it with the library openffm.

**Configuration.** The method is an option of the framework, OFF by default. It needs a folder of openffm, whose headers are in `include/openffm`:

```powershell
cmake -S . -B build -DFE_USE_FFM=ON -DFE_FFM_DIR=D:/path/to/openffm
```

Without the option, CMake does not look for openffm, and nothing of it is compiled or linked. With the option, one source file of module `bem` includes its headers, so the programs that use the framework do not need openffm, even with an installed copy of the framework. They need OpenMP, on which openffm runs its threads, and `find_package(FE)` looks for it. When OpenMP is missing, openffm runs on one thread, and CMake gives a warning.

**Use.** The dense sums remain the default, also in a framework built with the option. The method is chosen in each call by the options of the evaluation:

```cpp
// The rigid sphere of section 40.9. A cut of 201 x 201 points through the ball and the water around it.
fe::PointMatrix<T, 3> cut(3, 201 * 201);
for (fe::Index j = 0; j < cut.cols(); ++j) cut.col(j) << 0.02 * double(j % 201) - 2, 0, 0.02 * double(j / 201) - 2;
fe::Matrix<C> dense(cut.cols(), 1), fast(cut.cols(), 1);
acoustics.pressure(x, cut, dense, evaluation);
evaluation.method = fe::Evaluation::ffm;  // to a tolerance of 1e-4
acoustics.pressure(x, cut, fast, evaluation);
// difference between the dense and the fast pressure: 2e-06 of the largest one
```

`fe::evaluate`, `fe::locate_media`, and the functions `pressure`, `fields` and `far_field` of the formulations take the same options. In a framework built without `FE_USE_FFM`, they throw `std::invalid_argument` with a message that names the option. They throw it too for a tolerance that is not between 0 and 1.

**What it computes.** The method replaces the sums over the cells that are far from a point. The near and close cells keep the rules of section 40.9, so the values next to the interfaces and on them have the same accuracy as with the dense method. It knows the kernels of Laplace, Helmholtz and modified Helmholtz: their values, their double layers and their gradients. These kernels make the fields of all the ready-made formulations, for any orientation of the interfaces, any product and any kind of finite element, in 2D and in 3D, and the winding numbers of `locate_media`. The following cases stay dense, without a message, and give exactly the values of the dense method:

- The other kernels stay dense, such as those of elasticity and of Stokes flow, the dyadic function of Maxwell, the kernels of the user, and those of the far field. A potential may mix both kinds of kernels.
- The waves stay dense when the points and the cells together extend over more than about 3 wavelengths, or 18 times the decay length of a lossy or screened medium. Over such distances, openffm would interpolate the kernel with so many nodes that the dense sums are faster. The waves of a medium without losses in 3D are the exception: for a tolerance of 1e-4 or more, openffm expands them in plane waves, and they are fast at any frequency.
- The potentials with a rule of the user (`BemQuadrature::degree_rule`) stay dense.

**Tolerance.** `tolerance` is the relative accuracy of each sum over all the points, 1e-4 by default. In the tests, the largest difference with the dense values, relative to the largest value, is usually 10 times below the tolerance. A field made of several sums that cancel in part can lose this margin: the difference reached 1.1e-4 for the magnetic field of a smooth current, for a tolerance of 1e-4. The default rules of the cells have an accuracy of about 1e-4 (see the table of section 40.9), so the default tolerance is enough with them. For waves, a tolerance of 1e-6 is several times slower, and any tolerance below 1e-4 leaves the waves over more than 3 wavelengths to the dense sums. The function `locate_media` does not use the tolerance of the user, since it only has to tell 0 from 1.

**Cost.** The following table gives the times, in seconds, for a cut of 202,500 points through a sphere of 32,768 triangles of order 2, on the machine of the tests with 8 threads. The sphere has a radius of 1, and the cut a side of 4.

| | Dense | FFM, 1e-4 | FFM, 1e-6 |
|---|---|---|---|
| double layer, k = 4 | 103 | 4.9 | 15 |
| double layer, k = 30 (19 wavelengths) | 106 | 20 | dense |
| E and H of a current, k = 4 | 294 | 14 | |
| `locate_media` | 61 | 2.4 | |

The method first prepares its boxes and their interactions, which takes about 1 s for a wave at 1e-4 and several seconds at 1e-6, whatever the number of points. So the dense method is faster for a few thousand points or a few hundred cells. This preparation is done once for all the right sides of a call. The results do not have the same bits for different numbers of threads, but agree within rounding.

### 40.11 H-matrices of operators

A dense matrix of 50,000 complex unknowns takes 40 GB. The H-matrix of the same operator (section 39.6) takes 1 to 3 GB, and its assembly time grows almost like the number of unknowns. `fe::assemble` fills an `fe::HMatrix` like any other storage:

```cpp
// The rigid sphere of section 40.9: the same system in an H-matrix, solved by GMRES.
options.hierarchical.tolerance = 1e-5;
options.clusters.leaf_size = 32;
fe::HMatrix<C> H;  // empty: the operator builds its cluster tree
fe::assemble(acoustics.op(), H, options);
fe::Matrix<C> b, y;
acoustics.right_sides(b);
y.setZero(b.rows(), b.cols());
fe::GmresOptions iterations;
iterations.tolerance = 1e-6;
iterations.threads = 0;
const auto results = fe::gmres(H, b, y, nullptr, iterations);
// GMRES converged: true, difference with the dense LU below 1e-4: true
```

**The trees.** The whole operator goes into one H-matrix, with every field in one cluster tree. The point of a function is the centre of its support, and its radius the half-size of this support, so every field works in this way: any finite element, several copies, the currents of several interfaces, and the functions of a basis such as the loops and stars. `options.clusters` holds the criteria of the trees, and `options.clusters.leaf_size` the largest size of their leaves, which you choose. The default of 64 gives the fastest assembly, and leaves of 32 take up to a fifth less memory for a tenth more time. A filled H-matrix must have the trees that the operator builds with the same options, and the sum is truncated to the tolerance. A function whose support spreads over the whole surface, such as a global loop, keeps its leaf dense, which only matters when there are many of them.

**The assembly.** The entries of the H-matrix are those of the dense matrix, with the same rules for every pair of cells. The dense blocks are computed whole. The low-rank blocks come from ACA+ on these entries, which asks the operator for one row or one column of the block at a time, and for a few entries that check them. So every operator works in this way, whatever its kernel, its product, its fields and their bases, and the blocks of a kernel of the user too. The tests compare the H-matrices with the dense matrices for the operators of acoustics, electromagnetism and elastostatics, in 2D and 3D, on meshes of orders 1 to 4. They also compare each low-rank block with the exact one. Every block is within the tolerance, and the error of the whole matrices is 3 to 100 times below it.

**Symmetric operators.** The single layer, the hypersingular operator, the operators T and K of electromagnetism and the displacements of elastostatics have symmetric matrices. The assembly recognizes them from their terms: the same fields on both sides, and terms that are the transposes of each other, such as dG/dn_x in a block and dG/dn_y in the block across the diagonal. It then computes half of the blocks, and half of the integrals of the close cells. You have nothing to ask for, and the assembly does not read `options.hierarchical.symmetric`. A double layer alone, or a combination such as K + i V, is not symmetric and takes about twice as long. In a block matrix, each block between the same fields has its own symmetry: the four blocks of PMCHWT are symmetric one by one, while the whole system is not.

The default rules of the cells have an accuracy of about 1e-4, so a tolerance below 1e-5 costs memory without making the solution better. `LowRank::svd` computes every entry of the blocks, for checks.

**Kernels that decay.** When every kernel of the operator decays, in a conductor for example, the blocks between two clusters are zero as soon as exp(-decay x distance) is below the tolerance, and nothing is computed for them. `options.hierarchical.negligible` gives them a tolerance of their own.

**Hierarchical blocks.** A block matrix may mix the formats, one per block. Each field then has its own cluster tree. `fe::block_generator(op, test, trial)` gives a block of an operator as a generator of module `linalg`, or the whole operator without its last arguments. It serves to build an H-matrix on trees of the user, or to keep a block in a block matrix without storing it, which computes its entries again at each product.

```cpp
// One block per field, each in its format, and a block kept as a generator.
fe::BlockMatrix<C> blocks;
fe::assemble(acoustics.op(), blocks, {fe::Format::hierarchical}, options);
fe::BlockMatrix<C> kept({blocks.rows()}, {blocks.cols()});
kept.put(0, 0, fe::block_generator(acoustics.op(), 0, 0));
// hierarchical block: true, the products agree to 1e-5: true
```

The new hierarchical blocks are built one after the other, and each goes to RAM or to disk with what the others left of the budget.

**Solving.** The decompositions of H-matrices (section 39.7) solve these systems directly, or precondition GMRES. The matrix of a first-kind equation such as the EFIE is badly conditioned, and GMRES alone needs hundreds of iterations.

```cpp
// A coarse H-LU as a preconditioner.
fe::MatrixOptions coarse = options;
coarse.hierarchical.tolerance = 1e-2;
const fe::Decomposition<C> M(H.copy(), fe::Factorization::lu, coarse);
y.setZero();
const auto preconditioned = fe::gmres(H, b, y, &M, iterations);
// GMRES: 15 iterations alone, 1 with an H-LU at 1e-2
```

Symmetric operators have an H-LDL^T, which takes 0.5 to 0.7 times the time of the H-LU. The single layer of Laplace and the displacements of elastostatics are positive definite in 3D, and have an H-Cholesky.

For PMCHWT, assemble into a block matrix with hierarchical blocks rather than into one H-matrix. The electric and magnetic currents have different units, and the norms of their blocks go from 1e4 down to 1e-1. On five spheres of glass, with a tolerance of 1e-3, the error was 2.5 % with one H-matrix, and 0.01 % with a block matrix.

The following table gives the time of the decomposition, the error of its solution relative to the exact one, the time of a solve with 1 and 8 right sides, and the number of iterations of GMRES to 1e-6 for 8 right sides, with their total time. The operators are those of waves on the unit sphere, with about 6 cells per wavelength, an H-matrix at 1e-4, leaves of 64 and 8 threads.

| Operator | Tolerance | Decomposition | Error | Solve: 1, 8 | GMRES |
|---|---|---|---|---|---|
| EFIE, RT_0, 49,152 unknowns, LDL^T | 1e-1 | 6.6 s | 1e-1 | 0.12 s, 0.20 s | 13, 7.2 s |
| | 1e-2 | 12 s | 2e-2 | 0.13 s, 0.30 s | 4, 3.0 s |
| | 1e-3 | 20 s | 3e-3 | 0.15 s, 0.36 s | 2, 2.1 s |
| | 1e-4 | 33 s | 3e-4 | 0.18 s, 0.51 s | 2, 2.4 s |
| the same, LU | 1e-1 | 9.9 s | 1e-1 | 0.13 s, 0.20 s | 13, 7.1 s |
| | 1e-4 | 62 s | 3e-4 | 0.18 s, 0.52 s | 2, 2.4 s |
| 1/2 + K - i k V, P1, 16,386 unknowns, LU | 1e-1 | 1.7 s | 2e-2 | 0.04 s, 0.05 s | 7, 0.9 s |
| | 1e-2 | 2.8 s | 2e-3 | 0.04 s, 0.06 s | 3, 0.6 s |
| | 1e-4 | 6.5 s | 4e-5 | 0.05 s, 0.07 s | 2, 0.4 s |

For comparison, the dense LU of 12,288 complex unknowns takes 80 s on the same machine, and that of 49,152 unknowns would need 39 GB. The decomposition takes less time than the assembly of the matrix, except the LU at 1e-4.

**Cost.** The following table compares the two formats for the Helmholtz kernel with k = 4 on the unit sphere, with curved triangles of order 2, a tolerance of 1e-4, leaves of 32, and 8 threads on the machine of the tests.

| Operator | Unknowns | Dense: time, memory | H-matrix: time, memory | Product |
|---|---|---|---|---|
| single layer, P0 | 2,048 | 1.0 s, 0.07 GB | 0.6 s, 0.03 GB | 1 ms |
| | 8,192 | 6.2 s, 1.1 GB | 2.6 s, 0.18 GB | 7 ms |
| | 32,768 | 17 GB | 11 s, 0.87 GB | 35 ms |
| single layer, P1 | 4,098 | 7.5 s, 0.27 GB | 5.6 s, 0.08 GB | 4 ms |
| | 16,386 | 4.3 GB | 25 s, 0.43 GB | 19 ms |
| operator T of the EFIE, RT_0 | 12,288 | 15 s, 2.4 GB | 11 s, 0.55 GB | 21 ms |
| | 49,152 | 39 GB | 49 s, 2.7 GB | 0.1 s |

The assembly is 5 to 6 times slower on one thread. For these symmetric operators, the H-matrix is faster than the dense matrix from about 1,000 unknowns. The double layer of P1 with 4,098 unknowns, which is not symmetric, takes 13 s as an H-matrix and 9 s as a dense one. A row of P1 functions needs the six cells around its function, and each of them serves three functions, of which the row uses one. The close pairs of cells take a large part of the time. Their integrals are kept during the assembly, since the pairs of functions of one pair of cells often fall into different blocks. This takes about 10 kB per cell, which is released at the end. On this machine of 8 cores, 16 threads are not faster than 8.

### 40.12 Coupling with finite elements

Boundary elements need a constant medium. Where the medium varies, finite elements in its volume (module 5) and boundary elements on its surface solve the problem together, in one block matrix of module `linalg` whose blocks are sparse or hierarchical. The example is a transparent cube in a fluid, lit by the plane wave exp(i k z). The square of its index of refraction, m(x), grows from 1 on its surface to 2 at its centre. The three unknowns are u in the volume, its trace w on the surface, and the normal derivative l of the field on the surface, with the normal out of the cube. The equations are those of C. Johnson and J.-C. Nedelec:

- (grad u, grad v) - k^2 (m u, v) - <l, v> = 0, the finite elements in the cube;
- <w, q> - <u, q> = 0, which makes w the trace of u;
- <(1/2 + K) w, p> + <V l, p> = <incident wave, p>, the boundary elements for the fluid outside, whose normal points into the cube (section 40.4).

The parentheses are integrals over the cube, and the brackets are integrals over its surface. Module 5 gives the first two lines as sparse matrices, with a `System` of the three spaces (section 37.10), and module `bem` gives the last one as H-matrices.

```cpp
const fe::DerivedMesh<T, 2, 3> surface = fe::boundary(body);                // body: a cube of 216 hexahedra
const fe::FunctionSpace<T, 3> U(body, fe::Family::Lagrange, 2);             // u
const fe::FunctionSpace<T, 2, 3> W(surface.mesh, fe::Family::Lagrange, 2);  // w
const fe::FunctionSpace<T, 2, 3> L(surface.mesh, fe::Family::DG, 1);        // l
fe::System<T, 3> system;
system.add(U), system.add(W), system.add(L);

// The finite elements, and what couples the spaces on the surface.
const auto value = fe::Operator::value, grad = fe::Operator::grad;
auto a = fe::bilinear_form<C>(U, U, 6);
a.add(grad, grad, body).add(value, value, body, [=](fe::PointsIn<T, 3> x, fe::MatrixOut<C> out) {
  for (fe::Index q = 0; q < x.cols(); ++q)
    out(0, q) = -k * k * (1 + contrast * (1 - 2 * x.col(q).cwiseAbs().maxCoeff()));  // contrast = 1
});
auto c = fe::bilinear_form<C>(U, L, 6);
c.add(value, value, surface, C(-1));
auto t = fe::bilinear_form<C>(W, U, 6);
t.add(value, value, surface, C(-1));
auto m = fe::bilinear_form<C>(W, W, 6);
m.add(value, value, surface.mesh);
auto incident = fe::linear_form<C>(L, 6);
incident.add(value, surface.mesh, [k](fe::PointsIn<T, 3> x, fe::MatrixOut<C> out) {
  for (fe::Index q = 0; q < x.cols(); ++q) out(0, q) = std::polar(1.0, k * x(2, q));
});
std::vector<Eigen::SparseMatrix<C>> sparse;  // 3 x 3 blocks
fe::Matrix<C> b;
fe::assemble(system, {a, c, t, m}, {incident}, sparse, b);

// The boundary elements: the model has the fluid outside (0) and the cube inside (1).
auto K = fe::boundary_operator<C>(model, {{&L}}, {{&W}}), V = fe::boundary_operator<C>(model, {{&L}});
K.add_local(0, value, 0, value, 0.5)
    .add(0, value, 0, value, fe::Side::outside, fe::helmholtz(fe::KernelPart::normal_y));
V.add(0, value, 0, value, fe::Side::outside, fe::helmholtz());
fe::HMatrix<C> HK, HV;
fe::assemble(K, HK, options);
fe::assemble(V, HV, options);

// One block matrix: six blocks are not zero, four of them sparse.
const std::vector<fe::Index> sizes = {U.num_dofs(), W.num_dofs(), L.num_dofs()};
fe::BlockMatrix<C> A(sizes, sizes);
A.put(0, 0, std::move(sparse[0]));
A.put(0, 2, std::move(sparse[2]));
A.put(1, 0, std::move(sparse[3]));
A.put(1, 1, std::move(sparse[4]));
A.put(2, 1, std::move(HK));  // brings the clusters of w and of l
A.put(2, 2, std::move(HV));
A.set_clusters(0, std::make_shared<const fe::ClusterTree<T>>(U.dof_points(), options.clusters));

fe::MatrixOptions coarse = options;
coarse.hierarchical.tolerance = 1e-2;
const fe::Decomposition<C> M(A.copy(), fe::Factorization::lu, coarse);
fe::Matrix<C> x = fe::Matrix<C>::Zero(A.rows(), 1);  // u, then w, then l
const auto result = fe::gmres(A, b, x, &M, iterations);
// 2197 + 866 + 864 unknowns, 10 iterations to 1e-8; the wave changes by 31 % in the cube
```

A cube without contrast, m = 1, checks the coupling: the wave must cross it unchanged, and it does within 3.1e-4, in the norm of the vector of its values. The unknowns of each field are those of its block, so `x.col(0).head(U.num_dofs())` is the field in the cube.

Four points matter.

- The order of the blocks is that of the elimination, and no row is exchanged between blocks. The three diagonal blocks must stay invertible. The finite element matrix alone is singular at the frequencies where the cube resonates with a rigid wall, such as k = pi without contrast. GMRES makes up for it here: it needs 5 to 15 iterations for every k tried from 3.1 to 5.6, the resonances included.
- The equation of the fluid has no unique solution at the resonances of the inside with u = 0 on the surface, as the direct equations of section 40.8. At the first of them, k = 5.44, the error of the cube without contrast is 5.6e-3, against 1.5e-3 around it. A large body has many of these frequencies, and needs the combination of Burton and Miller with the normal derivative of the equation.
- The right side of `fe::assemble` has the rows of the whole system, so the loads of every field go into the same matrix.
- `fe::assemble(op, A, formats, options)` adds into the blocks that an operator reaches and leaves the others, sparse ones included. It throws `std::invalid_argument` where the operator has terms on a sparse block.

## 41. Complete scattering problems

This section solves four scattering problems with the functions of sections 39 and 40, each on a sequence of meshes, and compares the results with exact series. The problems are a rigid sphere in water, a coated rod in 2D, a sphere of glass, and a conductor with an absorbing coat, lit by 16 waves. The spheres are those of section 40, made of curved triangles of order 2, and the rod is made of curved lines of order 3. Each refinement divides the size h of the cells by 2, so the order of convergence between two meshes is log2 of the ratio of their errors. The examples are in `examples/user_guide_scattering_examples.cpp`, run by ctest as `UserGuideScatteringExamples`, which checks the orders. The whole program takes about 20 seconds in Release on 8 threads.

The errors on the interfaces are norms in L2, computed by `fe::error_norm` (section 37.11), which takes a space on a surface as it takes a space in a volume. The norms of the exact solutions are given next to the tables. The errors of the far fields are the largest ones over 37 directions, from that of the wave to the opposite one. The exact solutions are series of Bessel functions and of spherical harmonics, the Mie series in electromagnetism. They are those of the tests of module `bem`, in the headers `layered_acoustics.hpp` and `layered_sphere.hpp` of `modules/bem/tests`. The objects `series` below hold them. `max_threads` is the number of threads of the program, the number of hardware threads of the machine and at most 8.

### 41.1 What to expect

The matrices of the Galerkin method give the traces on the interfaces with the accuracy of the best approximation in their spaces, up to a constant: the order is p + 1 for the pressure in P_p, p for its normal derivative in DG of order p - 1, and k + 1 for the currents in RT_k. The fields away from the interfaces, and the far fields, are integrals of these traces against smooth functions. They converge twice as fast as the error in the norm of the energy: the order is 2 p + 1 for P_p and 2 k + 3 for RT_k, as long as the cells follow the surface well enough. The measures below give 3 for P1 and for RT_0, and 4 for P2 and RT_1, whose order is limited by the cells of order 2. On cells of order 4, with finer rules, the last orders of P2 and RT_1 are 4.5 and 4.7, on their way to 5. A far field is therefore accurate on a mesh where the traces are still coarse.

### 41.2 A rigid sphere in water

A plane wave along z meets a rigid sphere of radius 1 m in water. The frequency is 750 Hz, so k = pi. At this frequency, the inside of the sphere resonates, and the equation without the combination of Burton and Miller has no unique solution. The formulation uses this combination by default (section 40.8). The unknown is the pressure on the sphere, in P1 and then in P2:

```cpp
const fe::Mesh<T, 2, 3> sphere = unit_sphere(level);  // 32, 128, 512 and 2048 curved triangles

// Water at 750 Hz around the sphere, lit by a plane wave: k = pi.
const fe::BemModel<T, 3> model({fe::Medium<C>::acoustic(0, 750, 1500, 1000), fe::Medium<C>::rigid(1)},
                               {{&sphere, 1, 0}});
const fe::AcousticPlaneWave<T, 3> wave(1, 0, {0, 0, 1});
fe::AcousticOptions acoustic_options;
acoustic_options.order = order;  // P1, then P2
const fe::AcousticFormulation acoustics(model, {&wave}, acoustic_options);

fe::MatrixOptions options;
options.threads = max_threads;
fe::DenseMatrix<C> A;
fe::assemble(acoustics.op(), A, options);
fe::Matrix<C> x;
acoustics.right_sides(x);
const fe::Decomposition<C> lu(std::move(A), fe::Factorization::lu, options);
lu.solve(x, options.threads);

// The pressure on the sphere, in the L2 norm, and the far field in 37 directions from z to -z.
const fe::FunctionSpace<T, 2, 3>& space = *acoustics.op().trial(0).space;
surface.values.push_back(
    fe::error_norm(space, x.col(0), fe::Operator::value, sphere, exact, 2 * order + 4));
fe::Matrix<C> far(directions.cols(), 1);
acoustics.far_field(x, directions, far);
// P1: orders 2.18, 2.26 and 2.11 for p in L2, and 3.20, 3.23 and 3.11 for the far field
// P2: orders 2.57 and 2.67 for p in L2, and 4.19 and 4.02 for the far field
```

| Cells | P1: p, far field | P2: p, far field |
|---|---|---|
| 32 | 1.95, 3.96e-01 | 3.08e-01, 3.78e-02 |
| 128 | 4.30e-01, 4.33e-02 | 5.19e-02, 2.07e-03 |
| 512 | 8.99e-02, 4.61e-03 | 8.14e-03, 1.28e-04 |
| 2048 | 2.08e-02, 5.34e-04 | |

`exact` writes the pressure of the series at the points of the sphere. The norm of the exact pressure is 4.47, and the largest exact far field is 1.01. The 32 triangles are too coarse for P1 at this frequency: the wavelength is 2, and their sides are 0.8 to 1 long. The pressure in P2 tends to the order 3, the order of P2 and of the cells of order 2, and its far field has the order 4. With 1026 unknowns in both cases, P2 on 512 triangles is 4 times more accurate on the far field than P1 on 2048.

### 41.3 A coated rod, in 2D

A rigid rod of radius 0.5 has a coat up to the radius 1, made of a fluid that is slower and denser than the water around. The wave comes along x at 500 Hz. The model has two interfaces and three media, and the formulation has three unknowns: p and dp/dn on the outer interface, between the two fluids, and p on the rod. With P2 for the pressures, dp/dn is in DG1. The operator goes into a block matrix of 3 x 3 dense blocks:

```cpp
// Water (0) around a rigid rod (2) of radius 0.5, with a layer (1) of a slower fluid up to the radius 1.
const fe::Mesh<T, 1, 2> outer = circle(n), inner = circle(n, 0.5);  // curved lines of order 3
const fe::BemModel<T, 2> model({fe::Medium<C>::acoustic(0, 500, 1500, 1000),
                                fe::Medium<C>::acoustic(1, 500, 900, 1300), fe::Medium<C>::rigid(2)},
                               {{&outer, 1, 0}, {&inner, 2, 1}});
const fe::AcousticPlaneWave<T, 2> wave(1, 0, {1, 0});
fe::AcousticOptions acoustic_options;
acoustic_options.order = 2;
const fe::AcousticFormulation acoustics(model, {&wave}, acoustic_options);

// Three unknowns: p and dp/dn on the outer interface, and p on the rod. The block matrix has 3 x 3 blocks.
fe::MatrixOptions options;
options.threads = max_threads;
fe::BlockMatrix<C> A;
fe::assemble(acoustics.op(), A, {fe::Format::dense}, options);
fe::Matrix<C> x;
acoustics.right_sides(x);
const fe::Decomposition<C> lu(std::move(A), fe::Factorization::lu, options);
lu.solve(x, options.threads);
```

Each error is measured on the interface of its unknown, on the rows of this unknown in x:

```cpp
// The error of an unknown, whose exact values are trace(point), on its interface.
const auto error = [&](int unknown, const fe::Mesh<T, 1, 2>& mesh, auto&& trace) {
  const auto& op = acoustics.op();
  const auto exact = [&](const fe::PointsIn<T, 2>& y, fe::MatrixOut<C> values) {
    for (fe::Index q = 0; q < y.cols(); ++q) values(0, q) = trace(Eigen::Vector2d(y.col(q)));
  };
  return fe::error_norm(*op.trial(unknown).space,
                        x.col(0).segment(op.col_offset(unknown), op.col_size(unknown)), fe::Operator::value, mesh,
                        exact, 10);
};
```

The last error is that of the pressure at 961 points of a grid, some of them very close to the interfaces. The points may lie in any medium: `pressure` finds the medium of each one, and gives 0 in the rod.

```cpp
// The pressure at the points, in the water and in the layer, and 0 in the rod.
fe::Matrix<C> p(points.cols(), 1);
fe::EvaluationOptions evaluation;
evaluation.threads = max_threads;
acoustics.pressure(x, points, p, evaluation);
```

| Lines per interface | p | dp/dn | p on the rod | p at the points |
|---|---|---|---|---|
| 8 | 5.69e-02 | 3.89e-01 | 3.74e-02 | 2.11e-02 |
| 16 | 9.39e-03 | 9.87e-02 | 5.72e-03 | 3.76e-03 |
| 32 | 1.31e-03 | 2.44e-02 | 7.68e-04 | 4.45e-04 |
| 64 | 1.70e-04 | 6.08e-03 | 9.80e-05 | 4.99e-05 |
| last order | 2.95 | 2.01 | 2.97 | 3.16 |

The orders are 3 for the pressures in P2, and 2 for the normal derivative in DG1.

### 41.4 A sphere of glass

A plane wave of the vacuum with k = 2 meets a sphere of radius 1, of relative permittivity 2.25 + 0.1 i. The formulation is PMCHWT, whose unknowns are the currents J = n x H and M = E x n, in RT_0 and then in RT_1:

```cpp
const fe::BemModel<T, 3> model(
    {fe::Medium<C>::electromagnetic(0, frequency, 1), fe::Medium<C>::electromagnetic(1, frequency, glass)},
    {{&sphere, 1, 0}});
const fe::ElectromagneticPlaneWave<T> wave(1, 0, {0, 0, 1}, {1, 0, 0});
fe::MaxwellOptions maxwell_options;
maxwell_options.order = order;  // RT_0, then RT_1
const fe::MaxwellFormulation maxwell(model, {&wave}, maxwell_options);

fe::MatrixOptions options;
options.threads = max_threads;
fe::BlockMatrix<C> Z;
fe::assemble(maxwell.op(), Z, {fe::Format::dense}, options);
fe::Matrix<C> x;
maxwell.right_sides(x);
const fe::Decomposition<C> lu(std::move(Z), fe::Factorization::lu, options);
lu.solve(x, options.threads);
```

The errors of the two currents are those of vector fields on the sphere, in the space of the formulation. J is multiplied by the impedance eta of the vacuum, so that the two errors have the same unit:

```cpp
// The currents on the sphere: eta J, with the impedance eta of the vacuum, has the unit of M.
const auto& op = maxwell.op();
const fe::FunctionSpace<T, 2, 3>& space = *op.trial(0).space;  // both currents are in this space
const fe::Vector<C> J = model.medium(0).impedance() * x.col(0).segment(op.col_offset(0), op.col_size(0));
electric.values.push_back(fe::error_norm(space, J, fe::Operator::value, sphere, exact_J, 2 * order + 6));
magnetic.values.push_back(fe::error_norm(space, x.col(0).segment(op.col_offset(1), op.col_size(1)),
                                         fe::Operator::value, sphere, exact_M, 2 * order + 6));

// The far field, 3 rows per direction.
fe::Matrix<C> far(3 * directions.cols(), 1);
maxwell.far_field(x, directions, far);
// RT_0: orders 0.95 and 1.01 for eta J, 0.99 and 1.02 for M, and 3.78 and 3.31 for the far field
// RT_1: orders 1.89 and 1.97 for eta J, 2.01 and 2.02 for M, and 3.41 and 3.85 for the far field
```

| Cells | RT_0: eta J, M, far field | RT_1: eta J, M, far field |
|---|---|---|
| 8 | | 1.06, 8.14e-01, 2.22e-01 |
| 32 | 1.34, 9.26e-01, 4.72e-02 | 2.86e-01, 2.03e-01, 2.09e-02 |
| 128 | 6.94e-01, 4.67e-01, 3.43e-03 | 7.29e-02, 4.99e-02, 1.45e-03 |
| 512 | 3.44e-01, 2.31e-01, 3.46e-04 | |

The norms of the exact eta J and M are 3.54 and 2.79, and the largest exact far field is 1.46. The currents have the orders 1 and 2 of their spaces. The far field has an order of 3 at least, even in RT_0: with 512 triangles, its error is 1000 times smaller than that of the currents.

### 41.5 A conductor with an absorbing coat

A conducting sphere of radius 0.8 has a coat of relative permittivity and permeability 2 + i up to the radius 1, in a vacuum where k = 3. The quantity of interest is the monostatic radar cross-section, 4 pi |E_far|^2 in the direction of the source, for a wave of amplitude 1. It is 0.1446 for this sphere, against 1.636 for a conducting sphere of radius 1 without coat. The program computes it for 8 directions with two polarizations each. A sphere has the same cross-section from every side, so the 16 values must all be the exact one, which checks the columns of the sources as well.

The program follows the path for large problems: the blocks are H-matrices, and GMRES solves for the 16 sources together, with an H-LU at 1e-2 as its preconditioner.

```cpp
const fe::Mesh<T, 2, 3> outer = unit_sphere(level), inner = unit_sphere(level, radius);
const T frequency = k * light / (2 * pi);
const fe::BemModel<T, 3> model({fe::Medium<C>::electromagnetic(0, frequency, 1),
                                fe::Medium<C>::electromagnetic(1, frequency, epsilon, mu),
                                fe::Medium<C>::perfect_conductor(2)},
                               {{&outer, 1, 0}, {&inner, 2, 1}});

// Waves from 8 directions, each with two polarizations: 16 sources, whose ids are 0 to 15.
fe::PointMatrix<T, 3> back(3, 8);  // the directions towards the sources
std::vector<fe::ElectromagneticPlaneWave<T>> waves;
for (int j = 0; j < 8; ++j) {
  const Eigen::Vector3d d(std::sin(pi * j / 8), 0, std::cos(pi * j / 8)), y(0, 1, 0);
  back.col(j) = -d;
  waves.emplace_back(2 * j, 0, d, y.cast<C>());
  waves.emplace_back(2 * j + 1, 0, d, y.cross(d).cast<C>());
}
std::vector<const fe::ElectromagneticSource<T>*> sources;
for (const auto& wave : waves) sources.push_back(&wave);
const fe::MaxwellFormulation maxwell(model, sources);

// J and M on the outer interface and J on the conductor: 3 x 3 blocks, each an H-matrix.
fe::MatrixOptions options;
options.threads = max_threads;
options.hierarchical.tolerance = 1e-4;
fe::BlockMatrix<C> Z;
fe::assemble(maxwell.op(), Z, {fe::Format::hierarchical}, options);

// GMRES on the 16 sources together, with an H-LU at 1e-2 as its preconditioner.
fe::MatrixOptions coarse = options;
coarse.hierarchical.tolerance = 1e-2;
const fe::Decomposition<C> M(Z.copy(), fe::Factorization::lu, coarse);
fe::Matrix<C> b, x;
maxwell.right_sides(b);
x.setZero(b.rows(), b.cols());
fe::GmresOptions iterations;
iterations.tolerance = 1e-6;
iterations.threads = max_threads;
const std::vector<fe::GmresResult> results = fe::gmres(Z, b, x, &M, iterations);
```

The far field has one column per source and 3 rows per direction, so one call gives what every source sends in every direction. `column(id)` finds the column of a source:

```cpp
// The far field of every source in every direction, and the cross-section of each source in its own direction.
fe::Matrix<C> far(3 * back.cols(), x.cols());
maxwell.far_field(x, back, far);
double largest = 0;
int most = 0;
for (const auto& wave : waves) {
  const int column = maxwell.column(wave.id());
  const double sigma = cross_section(far.col(column).segment<3>(3 * (wave.id() / 2)));
  largest = std::max(largest, std::abs(sigma / exact - 1));
```

The largest error of the 16 cross-sections is 19 % with 128 triangles on each sphere, and 2.0 % with 512. At these sizes, the blocks have no low-rank part and the H-matrices store the dense ones, so GMRES needs one iteration only. The following table shows how the two formats behave when the problem grows, on 8 threads, for the 16 sources. The H-LU has a tolerance of 1e-1 here, and the dense blocks are solved by their LU.

| Unknowns | Error | Dense: assembly, memory, LU and solve | H-matrices: assembly, memory, H-LU, GMRES |
|---|---|---|---|
| 2,304 | 2.0e-02 | 3.5 s, 0.08 GB, 1.6 s | 3.5 s, 0.08 GB, 0.6 s, 0.1 s |
| 9,216 | 2.6e-03 | 21 s, 1.4 GB, 57 s | 30 s, 0.9 GB, 13 s, 2.6 s (5 iterations) |
| 36,864 | 3.4e-04 | 22 GB, not computed | 170 s, 5.1 GB, 67 s, 15 s (6 iterations) |

Below a few thousand unknowns, the dense blocks are as good and simpler. Around 10,000, the H-matrices take less time in total, because of the decomposition. Beyond, the dense LU grows 64 times at each refinement, and the H-matrices 5 to 6 times.
