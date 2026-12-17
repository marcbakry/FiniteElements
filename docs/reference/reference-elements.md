# Reference elements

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

The free functions `fe::dimension(shape)`, `fe::num_vertices(shape)` and `fe::is_simplex(shape)` give the dimension of a shape, its number of vertices, and whether it is a simplex. Prisms and pyramids are not simplices. The section [Prisms and pyramids](../space/prisms-pyramids/index.md) gathers what is particular to them.

## Numbering of the sub-entities

A sub-entity is a vertex (dimension 0), an edge (dimension 1), a face (dimension 2), or the element itself (dimension Dim). Each sub-entity is given by its local vertices, in the order that defines its orientation:

- On the triangle, the edges are (1,2), (0,2) and (0,1), so edge $i$ lies opposite vertex $i$.
- On the tetrahedron, the edges are (2,3), (1,3), (1,2), (0,3), (0,2) and (0,1). The faces are (1,2,3), (0,2,3), (0,1,3) and (0,1,2), so face $i$ lies opposite vertex $i$.
- On the quadrangle, the edges are (0,1), (3,2), (0,3) and (1,2). The edges along $x$ come first, then those along $y$, and each edge runs towards the positive axis.
- On the hexahedron, the edges along $x$ are (0,1), (3,2), (4,5) and (7,6), the edges along $y$ are (0,3), (1,2), (4,7) and (5,6), and the edges along $z$ are (0,4), (1,5), (3,7) and (2,6). The faces are, in this order, $x = 0$ (0,3,7,4), $x = 1$ (1,2,6,5), $y = 0$ (0,1,5,4), $y = 1$ (3,2,6,7), $z = 0$ (0,1,2,3) and $z = 1$ (4,5,6,7).
- On the prism, the edges are those of the bottom triangle (1,2), (0,2) and (0,1), then those of the top triangle (4,5), (3,5) and (3,4), then the vertical edges (0,3), (1,4) and (2,5). The faces are the triangles $z = 0$ (0,1,2) and $z = 1$ (3,4,5), then the quadrangles (1,2,5,4), (0,2,5,3) and (0,1,4,3), so quadrangle $i$ lies opposite the vertical edge $i$.
- On the pyramid, the edges are those of the base, (0,1), (3,2), (0,3) and (1,2), in the order of the quadrangle, then the edges to the apex (0,4), (1,4), (2,4) and (3,4). The faces are the base (0,1,2,3), then the triangles (0,1,4), (3,2,4), (0,3,4) and (1,2,4), which stand on the edges of the base in their order.
- On every shape, the edges of a face keep the orientation that they have in the element.

## Member functions

A reference element has the following member functions:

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
