# Kernels

A kernel is a function `kernel(c, local)` written by the user that adds to the local matrix of a cell or a facet. The functions `add_cells(kernel, colors)`, `add_boundary(kernel, colors)` and `add_interior(kernel, colors)` of both forms call it on the cells, the boundary facets and the interior facets of the given colours, all when the list is empty. The context $c$ of a bilinear form, a `fe::BilinearContext`, has the following members.

- `test` and `trial` are the values of the test and trial spaces, a `CellValues` for a plain space and a `ProductValues` for a product, already placed on the points of the rule, on the facet for a facet kernel. When the two spaces are the same object, they are the same values object.
- `cell` is the cell, or the first cell of an interior facet, `facet` is the local facet in that cell (-1 for a cell kernel), and `color` is the colour of the cell or of the facet.
- `test_across`, `trial_across`, `cell_across` and `facet_across` are the values, the cell and the local facet on the other side of an interior facet, at the same points. They are null and -1 elsewhere.

The context of a linear form, a `fe::LinearContext`, has the same members without the trial values. The local matrix is a `MatrixOut<Scalar>`, set to zero before each call. On a cell or a boundary facet, it has the rows of `test.size()` and the columns of `trial.size()`. On an interior facet, its rows are the test functions of the first cell then those of the cell across, and its columns are the trial functions in the same way.

For a linear form, it has one column per right side.

A boundary facet has one cell and no neighbour. An interior facet is visited once, from the first cell of `mesh.entity_cells(Dim - 1, f)`, or from the fine side of a hanging facet ([Non-conforming meshes](../space/non-conforming/index.md)), whose coarse side is not visited. A facet shared by three cells or more, which interior kernels do not handle, throws if a kernel selects it. In 1D, the facets are the end points of the lines and their colours are those of the nodes.

The example writes the stiffness of $\mathrm{DG}_1$ with a penalty on the jumps across the interior facets,

$$
\sum_K \int_K \nabla u \cdot \nabla v + \sum_e \int_e \sigma \, [u] \, [v],
$$

where $K$ runs over the cells and $e$ over the interior facets, and a Neumann datum $h = x$ on the boundary through a kernel of a linear form:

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

The kernels are generic lambdas, so the same code serves a plain space and a product, and float and double. For $u = x + 2 y$ interpolated into $W$, which has no jump, $u^T K u = 5$, the integral of $|\nabla u|^2$, and $\mathbf{1}^T b = 2$, the integral of $x$ over the boundary, where $\mathbf{1}$ is the interpolation of the constant 1 into $W$. The basis of DG need not sum to 1, so the sum of the entries of $b$ would not do. The operator terms and the kernels can be mixed in one form, and the kernels of a form on cells share the loop over the cells with its operator terms.
