# Conformity: `dof_transformation`, `dof_conversion`

## `dof_transformation(d, i, o)`

On a mesh, neighbouring cells must agree on the DOFs of the vertices, edges and faces they share. They may see a shared edge or face in different orientations.

`dof_transformation(d, i, o)` returns the matrix $T$ that recombines the basis functions owned by sub-entity `(d, i)`, when that sub-entity has orientation `o` in the cell (`fe::orientation`, [Orientation of shared sub-entities](../../reference/orientation.md)). After recombination, owned function `a` is the function of DOF `a` in the agreed orientation, which is the same in every cell.

If $\Phi$ holds the values of the owned functions, one row each in the order of `entity_dofs(d, i)`, the recombined functions are `T * Phi`. The matrix $T$ is a permutation, possibly with sign changes, for Lagrange, Serendipity and most point versions. It is a small dense block for the integral versions on faces, and for the faces of hexahedra whose points are not symmetric. For the vertices and for the interior, $T$ is the identity, and only the orientation 0 exists. `dof_transformation` throws for an orientation that swaps the axes of a face with different orders per direction.

```cpp
const fe::ScalarElement<double, 2> p3(fe::Family::Lagrange, fe::Shape::triangle, 3);
p3.dof_transformation(1, 0, 1);   // [0 1; 1 0]: a reversed edge sees its 2 nodes in the other order
const fe::HcurlElement<double, 2> n1(fe::Family::N1, fe::Shape::triangle, 1);
n1.dof_transformation(1, 0, 1);   // [-1 0; 0 1]: the tangent flips; moment 0 (circulation) changes sign,
                                  // moment 1 (against an odd polynomial) does not
```

As an example, two $P_3$ triangles share the edge with the global vertices {1, 2}. Cell A has the global vertices (0, 1, 2), at (0,0), (1,0) and (0,1). Cell B has the global vertices (3, 2, 1), at (1,1), (0,1) and (1,0). In both cells, the shared edge is local edge 0 (local vertices 1 and 2), but B sees it reversed.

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

## Recipe for assembly

The DOFs are assembled in three steps:

1. Number the DOFs of each mesh entity (vertex, edge, face and cell) once.
2. In each cell, map `entity_dofs(d, i)` to the numbers of the matching mesh entity.
3. For the sub-entities whose orientation `o` is not 0, apply `dof_transformation(d, i, o)` to the rows of the local basis. Equivalently, apply it to the local matrix as `B A B^T`, where $B$ is the identity except for the block $T$.

## `dof_conversion(d, i, target)`

`dof_conversion` is used for mixed meshes in conversion mode. It applies to the families with points, on edges and faces. It returns the matrix $C$ that turns the DOFs of this element on the closure of sub-entity `(d, i)` into the DOFs owned by the sub-entity in the point family `target`. The columns of $C$ follow `trace(d, i).dofs`, and its rows are the owned DOFs of the target element. It is needed when a cell uses other points than its neighbours on a shared sub-entity, for example a Gauss-Lobatto quadrangle next to an equally spaced triangle.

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
