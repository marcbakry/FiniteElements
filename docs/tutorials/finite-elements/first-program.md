# Tutorial 1: A first program

This tutorial solves the Poisson problem

$$
\begin{aligned}
-\Delta u &= f && \text{in the unit square } \Omega, \\
u &= g && \text{on the bottom, top and left sides (colours 1, 3, 4)}, \\
\frac{\partial u}{\partial n} &= h && \text{on the right side (colour 2)},
\end{aligned}
$$

with continuous Lagrange functions. The exact solution is $u(x, y) = \sin(2x) \cos(y)$, so $f = 5 u$, $g = u$, and $h$ is the normal derivative of $u$.

The weak form is the following. The function $u$ takes the values $g$ on the bottom, top and left sides, and

$$
\int_\Omega \nabla u \cdot \nabla v = \int_\Omega f \, v + \int_{\text{right}} h \, v
$$

for every $v$ that vanishes on these three sides.

The program reads the mesh, builds a space, loops over the cells with a quadrature rule, adds the Neumann term on the right side with a loop over the edges of the cells, sets the Dirichlet values with `interpolate_boundary`, solves, measures the error in the $L^2$ and $H^1$ norms, and writes the solution to a file.

## Reading the mesh

The file is in the text format 2.2 of Gmsh (the section [Files](../../mesh/files.md) lists the formats). Each line of `$Elements` gives a number, a type (1 = line, 2 = triangle, 3 = quadrangle), the number of tags, the physical tag (the colour), the elementary tag, and the nodes. The elements of dimension 2 become the cells. The lines colour the edges of the cells that they cover. The names of `$PhysicalNames` become the names of the colours.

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

The $z$ coordinate of the file is dropped, because the mesh is a `Mesh<double, 2>`. Reading the same file as a `Mesh<double, 2, 3>` gives the same cells in space.

## Solving

The function below is the whole solver. It accepts any mesh of the square, whether it is made of triangles, of quadrangles or of both, and whether its cells are curved or not. It also accepts meshes with hanging facets ([Non-conforming meshes](../../space/non-conforming/index.md)).

```cpp
#include <fe/fe.hpp>
#include <Eigen/SparseCholesky>

double exact(double x, double y) { return std::sin(2 * x) * std::cos(y); }
Eigen::Vector2d grad_exact(double x, double y) {
  return Eigen::Vector2d(2 * std::cos(2 * x) * std::cos(y), -std::sin(2 * x) * std::sin(y));
}
double source(double x, double y) { return 5 * exact(x, y); }  // -laplacian(exact)

struct PoissonResult {
  fe::Index dofs;   // number of unknowns
  double l2_error;  // L2 norm of u_h - exact
  double h1_error;  // H1 norm of u_h - exact
};

// Writes the solution to `file` (a VTU file, for ParaView) when the name is not empty.
PoissonResult solve_poisson(const fe::Mesh<double, 2>& mesh, int order, const std::string& file = "") {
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

  // 5. The errors, with a rule of higher degree: the integrals of e^2 and of |grad(e)|^2 for e = u_h - exact
  double e2 = 0, grad_e2 = 0;
  fe::Vector<double> local;
  for (fe::Index c = 0; c < mesh.num_cells(); ++c) {
    values.reinit(c, fe::quadrature<double, 2>(mesh.cell_shape(c), 2 * order + 2));
    const fe::Span<fe::Index> dofs = values.dofs();
    local.resize(values.size());
    for (int i = 0; i < values.size(); ++i) local(i) = u(dofs[i]);  // the coefficients of u_h on the cell
    // u_h at every point at once: bf().matrix() is size() x num_points() for a scalar space
    const fe::Vector<double> uh = values.bf().matrix().transpose() * local;
    const auto grad = values.grad_bf();  // grad[q]: size() x 2, so grad[q]^T local is the gradient of u_h at point q
    const auto x = values.points();
    const auto w = values.weights();
    for (int q = 0; q < values.num_points(); ++q) {
      const double e = uh(q) - exact(x(0, q), x(1, q));
      const Eigen::Vector2d grad_e = grad[q].transpose() * local - grad_exact(x(0, q), x(1, q));
      e2 += w(q) * e * e;
      grad_e2 += w(q) * grad_e.squaredNorm();
    }
  }

  // 6. The solution in a file: its values at the nodes of the mesh, in the array "u" of the file
  if (!file.empty()) {
    const fe::Matrix<double> at_nodes = fe::node_values(space, u);  // 1 x mesh.num_nodes()
    fe::write_mesh(mesh, file, {{"u", at_nodes}});                  // the array is referenced, not copied
  }
  return {n, std::sqrt(e2), std::sqrt(e2 + grad_e2)};  // ||e||_L2 and ||e||_H1
}
```

Step 5 measures the error $e = u_h - u$ in two norms:

$$
\|e\|_{L^2} = \left( \int_\Omega e^2 \right)^{1/2},
\qquad
\|e\|_{H^1} = \left( \int_\Omega e^2 + |\nabla e|^2 \right)^{1/2}.
$$

The gradient of $u_h$ at point $q$ is `grad[q].transpose() * local`, the sum of the gradients of the basis functions of the cell weighted by the coefficients of $u_h$. The integrand is not a polynomial, because $u$ is not, so the rule has a higher degree than the rule of the assembly: its own error then stays well below the error of $u_h$.

Uniform refinement ([Refinement](../../mesh/refinement.md)) gives each child the colour of its parent cell or edge, so the colours of the sides still hold on the finer meshes. Each time the cells are halved, the error of $P_2$ falls by 8, that is $2^3$, in the $L^2$ norm, and by 4, that is $2^2$, in the $H^1$ norm, because the gradient of $u_h$ converges one order more slowly than $u_h$:

```cpp
fe::Mesh<double, 2> fine = fe::refine(mesh).mesh;
for (int level = 1; level <= 3; ++level) {
  fine = fe::refine(fine).mesh;
  const PoissonResult result = solve_poisson(fine, 2, "guide_poisson_" + std::to_string(level) + ".vtu");
}
// level 1:   80 cells,  289 unknowns, L2 error 5.48346e-05,              H1 error 0.00301919
// level 2:  320 cells, 1089 unknowns, L2 error 6.86389e-06 (ratio 7.99), H1 error 0.000758244 (ratio 3.98)
// level 3: 1280 cells, 4225 unknowns, L2 error 8.58735e-07 (ratio 7.99), H1 error 0.000189947 (ratio 3.99)
// the solution of level k is written to guide_poisson_k.vtu
```

Each file holds the mesh of its level, the colours of its cells and edges, and the array `u` on the nodes. To see the solution in ParaView, open the file and choose `u` as the colouring. The function `node_values` ([Visualisation](../../space/operations/visualisation.md)) gives the values of the solution at the nodes of the mesh. The meshes of this tutorial are of order 1, so their nodes are the vertices only: ParaView draws the $P_2$ solution from its values at the vertices, interpolated linearly in the triangles and bilinearly in the quadrangles. On a mesh of order 2, the file would also hold the values at its high-order nodes, the midpoints of the edges and the centres of the quadrangles.

A few remarks on the solver follow. The vector `values.dofs()` has `values.size()` entries, one per row of every quantity of the cell. Always use `size()` and `dofs()` to build the local matrices, and not the number of functions of the element, because the two can differ along a hanging facet ([Non-conforming meshes](../../space/non-conforming/index.md)).

The loop over the edges in step 2 is the general way to reach the boundary. The list `neighbours(c, f)` is empty when facet $f$ of cell $c$ is on the boundary, and `colors(Dim - 1)` gives the colour of the facet. The section [Facets and edges of a cell](../../space/facets/index.md) explains this loop in detail, in 2D and in 3D.

The function `boundary_dofs(colors)` lists every DOF whose basis function is not zero on the sides of the given colours. Here, these are the DOFs of the vertices and of the edges of the sides of colours 1, 3 and 4, including the corners that these sides share with the right side.

Finally, eliminating the fixed DOFs keeps the matrix symmetric, so a Cholesky factorization (`SimplicialLDLT`) can solve the system.
