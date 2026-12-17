# 9.4 Traces: `trace`

```cpp
const fe::Trace& trace(int d, int i) const;   // d < Dim
struct Trace {
  ElementKey element;      // the element on the sub-entity's reference element, with explicit points
  std::vector<int> dofs;   // the volume DOFs whose functions are non-zero on the sub-entity, in the trace element's order
};
```

On sub-entity `(d, i)`, the restriction of the basis is a selection. Function `dofs[k]`, restricted to the sub-entity, is function `k` of the trace element. Every other function is zero there; for $H(\mathrm{div})$ elements this holds for its normal component, and for $H(\mathrm{curl})$ elements for its tangential components.

The trace element is built with `ScalarElement<T, d>(trace.element)`, or with `HcurlElement<T, 2>` for the faces of 3D $H(\mathrm{curl})$ elements. It depends on the family:

- For Lagrange, it is Lagrange on the vertices, edges and faces, with the same points.
- For Serendipity, it is Lagrange on the vertices and edges, and Serendipity on the faces of the hexahedron.
- For RT and BDM, the trace is the normal component on the facets. The trace element is DG on the facet, or DG_points with the same points for the point versions. On the faces of a hexahedron, it is $Q_k$ for RT and $P_k$ for BDM, with Padua points for BDM_points.
- For N1 and N2, the trace element of an edge is DG on the line, for the tangential component. On the faces of a 3D element, it is the 2D element of the same family.

`trace` throws for DG and DG_points, which have no trace DOFs, for the vertices of the vector elements, and for the edges of 3D $H(\mathrm{div})$ elements.

## Difference from `entity_dofs`

`entity_dofs(d, i)` lists only the DOFs owned by the sub-entity, while `trace(d, i).dofs` lists all the DOFs whose functions see it, including those owned by its vertices and edges.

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
