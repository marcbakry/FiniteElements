# 32.5 In 3D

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

## Limits

The constructor throws for a hanging facet whose fine and coarse traces differ (orders per direction that the facets exchange), and for a hanging facet at a junction of surface cells. DG, DG_points and broken spaces need no special treatment, because their DOFs are not shared.
