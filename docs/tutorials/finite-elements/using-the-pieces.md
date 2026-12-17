# Tutorial 2: Using the pieces together

Module 3, [`space`](../../space/index.md), does steps 3 to 9 below for you: function spaces number the DOFs, apply the orientations, and evaluate the mapped bases. This tutorial shows what happens underneath, with modules 0 to 2 only. A finite element code uses these functions in this order:

1. Build or read the mesh ([Building a mesh](../../mesh/building.md) and [Files](../../mesh/files.md)), and orient it ([Orientation and transformations](../../mesh/orientation.md)). Refine it as needed ([Refinement](../../mesh/refinement.md)).
2. Choose the elements, once per family, shape and order ([Creating finite elements](../../elements/creating/index.md)). Hold them, or create them when they are needed, since they share their tables.
3. Number the DOFs on the entities of the mesh. Each entity (`cell_entities`, [Topology](../../mesh/topology.md)) gets `entity_dofs(d, i).size()` numbers from the element ([Degrees of freedom](../../elements/members/degrees-of-freedom.md)).
4. Get the orientation of each edge and face in each cell with `cell_entity_orientations` ([Topology](../../mesh/topology.md)), which gives the index of the section [Orientation of shared sub-entities](../../reference/orientation.md).
5. Evaluate the bases at quadrature points ([Quadrature](../../reference/quadrature.md), [Evaluating scalar elements](../../elements/scalar-elements.md) and [Evaluating H(div) and H(curl) elements](../../elements/vector-elements/index.md)), and map them with the Jacobians of the cell ([Geometry of cells](../../mesh/geometry.md), with the formulas of the section [Mapping to a physical cell](../../elements/vector-elements/mapping.md)).
6. Integrate on faces with a rule on the cells of `boundary` or `entities<Dim - 1>`, and evaluate the functions of the cells on either side at the points that `source_points` gives ([Meshes from meshes](../../mesh/derived-meshes.md)).
7. Recombine the functions of the edges and faces with `dof_transformation` ([Conformity](../../elements/members/conformity.md)) before assembling.
8. Interpolate the data with `interpolation_points` and `interpolation_matrix` ([Interpolation](../../elements/members/interpolation.md)), at points mapped by the cell.
9. Build the discrete derivative operators with `derivative_matrix` ([Derivative matrices](../../elements/derivative-matrices.md)).

For example, the code below builds the mass matrix of the $P_1$ functions of the mesh, with one DOF per vertex. $P_1$ needs no orientation, and its basis is that of the geometry:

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
