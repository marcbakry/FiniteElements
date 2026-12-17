// Every snippet of the pages docs/constraints/, except products.md, compiled and run; the printed values are
// those quoted in the guide, and each result is also checked, so that the ctest run fails if one changes. Built as the
// target fe_user_guide_constraints_examples (options FE_BUILD_EXAMPLES and FE_ENABLE_CONSTRAINTS) and run by ctest as
// UserGuideConstraintsExamples. When a snippet of the guide changes, change it here too.
#include <fe/fe.hpp>

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <Eigen/SparseCholesky>
#include <Eigen/SparseLU>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using std::cout;

namespace {

// ---------------------------------------------------------------------------------------------------------------------
// Helpers of the examples
// ---------------------------------------------------------------------------------------------------------------------

/// Throws if a result quoted in the guide is wrong, so that the ctest run fails.
void check(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error("user guide example failed: " + what);
}

/// A value that is zero up to rounding, printed as 0.
double rounded(double value) { return std::abs(value) < 1e-12 ? 0.0 : value; }
/// The entries of a vector, those that are zero up to rounding printed as 0.
template <class V>
std::string row(const V& v) {
  std::string s;
  for (Eigen::Index k = 0; k < v.size(); ++k) {
    char buffer[32];
    std::snprintf(buffer, sizeof buffer, "%g", rounded(static_cast<double>(v(k))) + 0.0);
    s += (k ? ", " : "") + std::string(buffer);
  }
  return s;
}
std::string list(const std::vector<fe::Index>& values) {
  std::string s = "{";
  for (std::size_t k = 0; k < values.size(); ++k) s += (k ? ", " : "") + std::to_string(values[k]);
  return s + "}";
}
/// True if two matrices agree within tol times their largest entry.
bool same(const fe::Matrix<double>& a, const fe::Matrix<double>& b, double tol = 1e-12) {
  return a.rows() == b.rows() && a.cols() == b.cols() &&
         (a - b).cwiseAbs().maxCoeff() <= tol * std::max(1.0, b.cwiseAbs().maxCoeff());
}

// ---------------------------------------------------------------------------------------------------------------------
// docs/constraints/building.md: building the constraints
// ---------------------------------------------------------------------------------------------------------------------

void building() {
  cout << "--- 35.2 building the constraints\n";
  fe::AffineConstraints<double> constraints(6);  // a system of 6 unknowns, x_0 to x_5, all free
  constraints.constrain(5, 2.0);                 // x_5 = 2
  constraints.constrain(1, {{3, 1.0}}, 0.5);     // x_1 = x_3 + 0.5
  constraints.constrain(3, {{4, 2.0}});          // x_3 = 2 x_4, so x_1 depends on x_4 through x_3
  constraints.constrain(5, -1.0);                // replaces x_5 = 2: the last constraint on an unknown wins
  constraints.close();                           // x_1 = 2 x_4 + 0.5; the free unknowns are numbered

  cout << "num_dofs " << constraints.num_dofs() << ", num_constrained " << constraints.num_constrained()
       << ", is_constrained(3) " << constraints.is_constrained(3) << ", free_dofs " << list(constraints.free_dofs())
       << "\n";
  check(constraints.num_dofs() == 6 && constraints.num_constrained() == 3 && constraints.is_constrained(3) &&
            constraints.free_dofs() == std::vector<fe::Index>{0, 2, 4},
        "the queries");

  // Every unknown from the free ones: x = C x_r + g, here with x_r = (1, 1, 1).
  const fe::Vector<double> x = fe::expand(constraints, fe::Vector<double>::Ones(3));
  cout << "x = " << row(x) << "\n";
  check(x == (fe::Vector<double>(6) << 1, 2.5, 1, 2, 1, -1).finished(), "expand");
  // The other way, a full vector restricted to the free unknowns with Eigen's indexing.
  const fe::Vector<double> xr = x(constraints.free_dofs());
  cout << "x_r = " << row(xr) << "\n";
  check(xr == fe::Vector<double>::Ones(3), "the restriction");

  // Adding a constraint reopens the object; the lines are kept as given, so x_1 = x_3 + 0.5 follows a new x_3.
  constraints.constrain(3, 4.0);
  cout << "closed after constrain: " << constraints.closed() << "\n";
  check(!constraints.closed(), "reopened");
  constraints.close();
  const fe::Vector<double> y = fe::expand(constraints, fe::Vector<double>::Ones(3));
  cout << "x_1 = " << y(1) << "\n";
  check(y(1) == 4.5, "x_1 after the change of x_3");

  // A cycle throws.
  fe::AffineConstraints<double> cycle(3);
  cycle.constrain(0, {{1, 1.0}});
  cycle.constrain(1, {{0, 1.0}});
  try {
    cycle.close();
    check(false, "the cycle");
  } catch (const std::invalid_argument& e) {
    cout << e.what() << "\n";
    check(std::string(e.what()) ==
              "fe: AffineConstraints::close: the constraints of the unknowns 0 -> 1 -> 0 depend on each other in a cycle",
          "the message of the cycle");
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// docs/constraints/reduction.md and elimination.md: reduction and elimination
// ---------------------------------------------------------------------------------------------------------------------

/// -u'' = f on [0, 1] by finite differences on 5 nodes (h = 0.25). Every row is (-1, 2, -1) / h^2, the first and last
/// rows included, which the constraints replace or drop.
fe::Matrix<double> laplacian() {
  const double h = 0.25;
  fe::Matrix<double> A = fe::Matrix<double>::Zero(5, 5);
  for (int i = 0; i < 5; ++i) {
    A(i, i) = 2 / (h * h);
    if (i > 0) A(i, i - 1) = -1 / (h * h);
    if (i < 4) A(i, i + 1) = -1 / (h * h);
  }
  return A;
}

void reduction_and_elimination() {
  cout << "--- 35.3 reduction\n";
  const fe::Matrix<double> A = laplacian();
  fe::Matrix<double> B(5, 2);  // two right sides: f = 0 and f = 1
  B.col(0).setZero();
  B.col(1).setOnes();
  fe::AffineConstraints<double> ends(5);
  ends.constrain(0, 1.0);  // u(0) = 1
  ends.constrain(4, 3.0);  // u(1) = 3
  ends.close();

  const fe::Matrix<double> Ar = fe::reduce(ends, A);        // 3 x 3: the unknowns x_1, x_2 and x_3
  const fe::Matrix<double> Br = fe::reduce_rhs(ends, A, B);  // 3 x 2: B - A g on the free rows
  const fe::Matrix<double> X = fe::expand(ends, Ar.partialPivLu().solve(Br));  // 5 x 2: every unknown
  cout << "Ar.row(1) = " << row(Ar.row(1)) << "\n";
  cout << "Br.col(0) = " << row(Br.col(0)) << ", Br.col(1) = " << row(Br.col(1)) << "\n";
  cout << "X.col(0) = " << row(X.col(0)) << "\n";
  cout << "X.col(1) = " << row(X.col(1)) << "\n";
  check(Ar.row(1) == (Eigen::RowVector3d() << -16, 32, -16).finished(), "the reduced matrix");
  check(Br.col(0) == Eigen::Vector3d(16, 0, 48) && Br.col(1) == Eigen::Vector3d(17, 1, 49), "the reduced right sides");
  fe::Matrix<double> expected(5, 2);
  expected << 1, 1, 1.5, 1.59375, 2, 2.125, 2.5, 2.59375, 3, 3;
  check(same(X, expected), "the solutions");

  cout << "--- 35.4 elimination\n";
  fe::Matrix<double> A2 = A, B2 = B;  // eliminate works in place
  fe::eliminate(ends, A2, B2);
  cout << "A2.row(0) = " << row(A2.row(0)) << ", A2.col(0) = " << row(A2.col(0)) << "\n";
  cout << "A2.row(1) = " << row(A2.row(1)) << "\n";
  cout << "B2.col(0) = " << row(B2.col(0)) << "\n";
  fe::Matrix<double> Y = A2.partialPivLu().solve(B2);
  fe::distribute(ends, Y);  // nothing to add for these constraints, which have no master
  cout << "Y.col(1) = " << row(Y.col(1)) << "\n";
  check(A2.row(0) == (Eigen::RowVectorXd(5) << 32, 0, 0, 0, 0).finished() && A2.col(0) == A2.row(0).transpose(),
        "the eliminated row and column");
  check(B2.col(0) == (fe::Vector<double>(5) << 32, 16, 0, 48, 96).finished(), "the eliminated right side");
  check(same(Y, X), "the same solutions");
}

// ---------------------------------------------------------------------------------------------------------------------
// docs/constraints/choosing.md: a constraint with a master, on a matrix that is not symmetric
// ---------------------------------------------------------------------------------------------------------------------

void periodic_convection() {
  cout << "--- 35.5 periodic convection-diffusion\n";
  // -u'' + 4 u' + u = cos(2 pi x) on [0, 1] with P1 elements of size h and a lumped mass, assembled element by
  // element on the nodes 0 to 4. The convection term makes A non-symmetric. The periodic condition ties x_4 to x_0.
  const double h = 0.25, pi = 3.14159265358979323846;
  fe::Matrix<double> A = fe::Matrix<double>::Zero(5, 5);
  fe::Vector<double> b = fe::Vector<double>::Zero(5);
  for (int e = 0; e < 4; ++e) {  // the element [x_e, x_e+1]
    Eigen::Matrix2d local;
    local << 1 / h - 2 + h / 2, -1 / h + 2,  //
        -1 / h - 2, 1 / h + 2 + h / 2;  // stiffness, convection 4 (-1/2, 1/2) per row, lumped mass
    A.block(e, e, 2, 2) += local;
    b(e) += h / 2 * std::cos(2 * pi * e * h);
    b(e + 1) += h / 2 * std::cos(2 * pi * (e + 1) * h);
  }
  fe::AffineConstraints<double> periodic(5);
  periodic.constrain(4, {{0, 1.0}});  // x_4 = x_0
  periodic.close();

  // By reduction: 4 unknowns, x_0 to x_3; the equation of x_4 is added to that of x_0.
  const fe::Vector<double> x = fe::expand(periodic, fe::reduce(periodic, A).partialPivLu().solve(
                                                        fe::reduce_rhs(periodic, A, b)));
  // By elimination: after the solve, x_4 is still 0 (its value g), and distribute sets it to x_0.
  fe::Matrix<double> A2 = A;
  fe::Vector<double> b2 = b;
  fe::eliminate(periodic, A2, b2);
  fe::Vector<double> y = A2.partialPivLu().solve(b2);
  const double before = rounded(y(4));
  cout << "before distribute: y_4 = " << before << "\n";
  fe::distribute(periodic, y);
  cout << "after distribute: y_4 = " << row(y.tail(1)) << ", y_0 = " << row(y.head(1)) << "\n";
  cout << "x = " << row(x) << "\n";
  cout << "largest difference between the methods below 1e-12: " << same(y, x) << "\n";
  check(before == 0 && y(4) == y(0) && x(4) == x(0) && same(y, x), "the periodic solution");
  // By hand: the nodal equations hold for x = (a, b, -a, -b, a) with 8.25 a + 4 b = 0.25 and 8.25 b = 4 a.
  const double ca = 0.25 / (8.25 + 16 / 8.25), cb = 4 * ca / 8.25;
  check(same(x, (fe::Vector<double>(5) << ca, cb, -ca, -cb, ca).finished()), "the periodic solution by hand");
}

// ---------------------------------------------------------------------------------------------------------------------
// docs/constraints/poisson.md: a Poisson problem with a function space
// ---------------------------------------------------------------------------------------------------------------------

void poisson() {
  cout << "--- 35.6 Poisson problem\n";
  // The unit square cut into 2 x 2 quadrangles.
  fe::PointMatrix<double, 2> nodes(2, 9);
  for (int j = 0; j < 3; ++j)
    for (int i = 0; i < 3; ++i) nodes.col(i + 3 * j) << 0.5 * i, 0.5 * j;
  fe::Mesh<double, 2> mesh(std::move(nodes));
  fe::IndexMatrix cells(4, 4);
  for (int j = 0; j < 2; ++j)
    for (int i = 0; i < 2; ++i) cells.col(i + 2 * j) << i + 3 * j, i + 1 + 3 * j, i + 4 + 3 * j, i + 3 + 3 * j;
  mesh.add_cells({fe::Family::Lagrange, fe::Shape::quadrangle, 1, {}}, cells);

  // -laplacian(u) = 0 with u = x^2 - y^2 + 1 on the boundary. The exact solution is in Q2, so the discrete solution is
  // exact.
  const fe::FunctionSpace<double, 2> space(mesh, fe::Family::Lagrange, 2);
  const fe::Index n = space.num_dofs();
  const auto exact = [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> u) {
    u.row(0) = (x.row(0).array().square() - x.row(1).array().square() + 1).matrix();
  };

  // The stiffness matrix, dense, assembled cell by cell (tutorial 1 does the same with a sparse matrix).
  fe::Matrix<double> A = fe::Matrix<double>::Zero(n, n);
  fe::CellValues<double, 2> values(space);
  for (fe::Index c = 0; c < mesh.num_cells(); ++c) {
    values.reinit(c, fe::quadrature<double, 2>(mesh.cell_shape(c), 4));
    const auto grad = values.grad_bf();
    const auto w = values.weights();
    const fe::Span<fe::Index> dofs = values.dofs();
    for (int q = 0; q < values.num_points(); ++q)
      for (int i = 0; i < values.size(); ++i)
        for (int j = 0; j < values.size(); ++j) A(dofs[i], dofs[j]) += w(q) * grad[q].row(i).dot(grad[q].row(j));
  }
  const fe::Vector<double> b = fe::Vector<double>::Zero(n);

  // The Dirichlet condition on the whole boundary: the DOFs of the boundary take the values of the interpolant of u.
  fe::Vector<double> g = fe::Vector<double>::Zero(n);
  fe::interpolate_boundary(space, exact, g);  // writes the boundary entries of g only
  fe::AffineConstraints<double> dirichlet(n);
  for (const fe::Index dof : space.boundary_dofs()) dirichlet.constrain(dof, g(dof));
  dirichlet.close();

  // Reduction: the reduced matrix is symmetric positive definite, so a Cholesky factorization solves it.
  const fe::Matrix<double> Ar = fe::reduce(dirichlet, A);
  const fe::Vector<double> u = fe::expand(dirichlet, Ar.llt().solve(fe::reduce_rhs(dirichlet, A, b)));
  const double error = (u - fe::interpolate(space, exact)).cwiseAbs().maxCoeff();
  cout << n << " DOFs, " << dirichlet.num_constrained() << " on the boundary, " << dirichlet.free_dofs().size()
       << " free; largest error " << (error < 1e-12 ? "below 1e-12" : std::to_string(error)) << "\n";
  check(n == 25 && dirichlet.num_constrained() == 16 && error < 1e-12, "the Poisson problem");
}

// ---------------------------------------------------------------------------------------------------------------------
// docs/constraints/sparse-matrices.md: sparse matrices
// ---------------------------------------------------------------------------------------------------------------------

/// The unit square cut into k x k quadrangles.
fe::Mesh<double, 2> square(int k) {
  fe::PointMatrix<double, 2> nodes(2, (k + 1) * (k + 1));
  for (int j = 0; j <= k; ++j)
    for (int i = 0; i <= k; ++i) nodes.col(i + (k + 1) * j) << double(i) / k, double(j) / k;
  fe::Mesh<double, 2> mesh(std::move(nodes));
  fe::IndexMatrix cells(4, k * k);
  for (int j = 0; j < k; ++j)
    for (int i = 0; i < k; ++i) {
      const int v = i + (k + 1) * j;
      cells.col(i + k * j) << v, v + 1, v + k + 2, v + k + 1;
    }
  mesh.add_cells({fe::Family::Lagrange, fe::Shape::quadrangle, 1, {}}, cells);
  return mesh;
}

void sparse_matrices() {
  cout << "--- 35.7 sparse matrices\n";
  // -laplacian(u) = 2 on the unit square cut into 4 x 4 quadrangles, Q2 elements, u = 0 on y = 0 and y = 1, u periodic
  // in x. The exact solution y (1 - y) is in the space and satisfies both conditions, so the discrete solution is exact.
  const fe::Mesh<double, 2> mesh = square(4);
  const fe::FunctionSpace<double, 2> space(mesh, fe::Family::Lagrange, 2);
  const fe::Index n = space.num_dofs();

  // The cell matrices as triplets, as in tutorial 1: the entries of the DOFs shared by several cells are repeated.
  std::vector<Eigen::Triplet<double>> entries;
  fe::Vector<double> b = fe::Vector<double>::Zero(n);
  fe::CellValues<double, 2> values(space);
  fe::Matrix<double> K;
  for (fe::Index c = 0; c < mesh.num_cells(); ++c) {
    values.reinit(c, fe::quadrature<double, 2>(mesh.cell_shape(c), 4));
    const auto phi = values.bf();
    const auto grad = values.grad_bf();
    const auto w = values.weights();
    const fe::Span<fe::Index> dofs = values.dofs();
    const int m = values.size();
    K.setZero(m, m);
    for (int q = 0; q < values.num_points(); ++q) {
      K.noalias() += w(q) * grad[q] * grad[q].transpose();
      for (int i = 0; i < m; ++i) b(dofs[i]) += w(q) * 2 * phi[q](i, 0);
    }
    for (int i = 0; i < m; ++i)
      for (int j = 0; j < m; ++j) entries.emplace_back(static_cast<int>(dofs[i]), static_cast<int>(dofs[j]), K(i, j));
  }

  // The constraints, from the points of the DOFs: each DOF of the side x = 1 tied to the DOF of the side x = 0 at the
  // same height, then u = 0 on y = 0 and y = 1, added last so that this condition wins at the corners.
  const fe::PointMatrix<double, 2> points = space.dof_points();
  const auto near = [](double a, double b) { return std::abs(a - b) < 1e-12; };
  fe::AffineConstraints<double> constraints(n);
  for (fe::Index j = 0; j < n; ++j) {
    if (!near(points(0, j), 1)) continue;
    for (fe::Index k = 0; k < n; ++k)
      if (near(points(0, k), 0) && near(points(1, k), points(1, j))) constraints.constrain(j, {{k, 1.0}});
  }
  fe::AffineConstraints<double> walls(n);  // the condition on y = 0 and y = 1 alone, for step 3
  for (fe::Index j = 0; j < n; ++j)
    if (near(points(1, j), 0) || near(points(1, j), 1)) {
      constraints.constrain(j, 0.0);
      walls.constrain(j, 0.0);
    }
  constraints.close();
  walls.close();
  const auto error = [&](const fe::Vector<double>& u) {
    double e = 0;
    for (fe::Index j = 0; j < n; ++j) e = std::max(e, std::abs(u(j) - points(1, j) * (1 - points(1, j))));
    return e;
  };
  cout << n << " DOFs, " << entries.size() << " triplets, " << constraints.num_constrained() << " constrained\n";
  check(n == 81 && entries.size() == 1296 && constraints.num_constrained() == 25, "the sparse problem");

  // 1. Reduction of an Eigen::SparseMatrix, solved by a sparse Cholesky factorization.
  Eigen::SparseMatrix<double> A(n, n);
  A.setFromTriplets(entries.begin(), entries.end());  // the repeated entries are summed
  const Eigen::SparseMatrix<double> Ar = fe::reduce(constraints, A);
  const Eigen::SimplicialLLT<Eigen::SparseMatrix<double>> llt(Ar);
  const fe::Vector<double> u = fe::expand(constraints, llt.solve(fe::reduce_rhs(constraints, A, b)));
  cout << "A: " << A.nonZeros() << " entries; reduced: " << Ar.rows() << " x " << Ar.cols() << ", " << Ar.nonZeros()
       << " entries; error " << (error(u) < 1e-12 ? "below 1e-12" : std::to_string(error(u))) << "\n";
  check(llt.info() == Eigen::Success && A.nonZeros() == 1089 && Ar.rows() == 56 && Ar.nonZeros() == 736 &&
            error(u) < 1e-12,
        "the reduction of a SparseMatrix");

  // 2. Elimination of the triplets, before the matrix is built.
  std::vector<Eigen::Triplet<double>> eliminated = entries;
  fe::Vector<double> b2 = b;
  fe::eliminate(constraints, eliminated, b2);
  Eigen::SparseMatrix<double> A2(n, n);
  A2.setFromTriplets(eliminated.begin(), eliminated.end());
  const Eigen::SimplicialLLT<Eigen::SparseMatrix<double>> llt2(A2);
  fe::Vector<double> u2 = llt2.solve(b2);
  fe::distribute(constraints, u2);
  cout << "eliminated triplets: " << eliminated.size() << "; error "
       << (error(u2) < 1e-12 ? "below 1e-12" : std::to_string(error(u2))) << "\n";
  check(llt2.info() == Eigen::Success && eliminated.size() == 961 && eliminated.back().row() == eliminated.back().col() &&
            error(u2) < 1e-12,
        "the elimination of triplets");

  // 3. CSR arrays held by another library, seen through an Eigen::Map: only the values can change.
  Eigen::SparseMatrix<double, Eigen::RowMajor> csr = A;  // stands for the arrays of the other library
  std::vector<int> outer(csr.outerIndexPtr(), csr.outerIndexPtr() + n + 1);
  std::vector<int> inner(csr.innerIndexPtr(), csr.innerIndexPtr() + csr.nonZeros());
  std::vector<double> stored(csr.valuePtr(), csr.valuePtr() + csr.nonZeros());
  Eigen::Map<Eigen::SparseMatrix<double, Eigen::RowMajor>> map(n, n, csr.nonZeros(), outer.data(), inner.data(),
                                                               stored.data());
  fe::Vector<double> b3 = b;
  try {
    fe::eliminate(constraints, map, b3);
    check(false, "the map lacking entries");
  } catch (const std::invalid_argument& e) {
    cout << e.what() << "\n";
    check(std::string(e.what()) ==
                  "fe: eliminate: the pattern of A has no entry (3, 7), to which the constraint of unknown 9 moves a "
                  "value; use an Eigen::SparseMatrix, whose pattern can grow, or the reduction" &&
              b3 == b,
          "the message of the map");
  }
  const std::vector<int> inner_before = inner;
  fe::eliminate(walls, map, b3);  // the Dirichlet lines need only the diagonal entries
  cout << "walls eliminated in the map, pattern unchanged: " << (inner == inner_before) << "\n";
  check(inner == inner_before && map.coeff(0, 0) == A.coeff(0, 0), "the elimination of a map");

  // 4. The elimination of the SparseMatrix inserts the entries that its pattern lacks.
  const fe::Index before = A.nonZeros();
  fe::Vector<double> b4 = b;
  fe::eliminate(constraints, A, b4);
  const Eigen::SimplicialLLT<Eigen::SparseMatrix<double>> llt4(A);
  fe::Vector<double> u4 = llt4.solve(b4);
  fe::distribute(constraints, u4);
  cout << "SparseMatrix: " << before << " entries before the elimination, " << A.nonZeros() << " after; error "
       << (error(u4) < 1e-12 ? "below 1e-12" : std::to_string(error(u4))) << "\n";
  check(before == 1089 && A.nonZeros() == 1181 && error(u4) < 1e-12, "the elimination of a SparseMatrix");

  // Repeated entries merged, for a solver that needs it: one triplet per entry of A.
  std::vector<Eigen::Triplet<double>> merged = entries;
  fe::merge_duplicates(merged);
  cout << "merged triplets: " << merged.size() << "\n";
  check(static_cast<fe::Index>(merged.size()) == before, "merge_duplicates");
}

// ---------------------------------------------------------------------------------------------------------------------
// docs/constraints/function-space.md: constraints from a function space
// ---------------------------------------------------------------------------------------------------------------------

/// Colours the sides of the unit square, as a mesh file would: 1 on y = 0, 2 on x = 1, 3 on y = 1 and 4 on x = 0.
void colour_sides(fe::Mesh<double, 2>& mesh) {
  for (fe::Index e = 0; e < mesh.num_entities(1); ++e) {
    const fe::Span<fe::Index> v = mesh.entity_vertices(1, e);
    const Eigen::Vector2d c = (mesh.nodes().col(v[0]) + mesh.nodes().col(v[1])) / 2;
    int color = fe::no_color;
    if (c.y() < 1e-12) color = 1;
    if (c.x() > 1 - 1e-12) color = 2;
    if (c.y() > 1 - 1e-12) color = 3;
    if (c.x() < 1e-12) color = 4;
    mesh.colors(1)(e) = color;
  }
}

/// Errors in L2 of sigma and u for the mixed Poisson problem of function-space.md on the unit square cut into k x k
/// quadrangles, with RT_1 x DG_1; also the numbers of DOFs and of constrained DOFs.
struct MixedResult {
  double sigma_error, u_error;
  fe::Index dofs, constrained;
};
MixedResult mixed_poisson(int k) {
  fe::Mesh<double, 2> mesh = square(k);
  colour_sides(mesh);
  const fe::FunctionSpace<double, 2> rt(mesh, fe::Family::RT, 1);
  fe::SpaceOptions piola;
  piola.l2_piola = true;
  const fe::FunctionSpace<double, 2> dg(mesh, fe::Family::DG, 1, piola);
  const fe::Index n_rt = rt.num_dofs(), n = n_rt + dg.num_dofs();
  const auto exact = [](double x, double y) { return std::exp(x + y / 2); };  // u; sigma = -(u, u / 2)

  // [M -B^T; B 0] and the right side (f, v) - <u, tau . n> on the sides 2 and 4, assembled as triplets (tutorial 1).
  std::vector<Eigen::Triplet<double>> entries;
  fe::Vector<double> b = fe::Vector<double>::Zero(n);
  fe::CellValues<double, 2> vr(rt), vd(dg);
  for (fe::Index c = 0; c < mesh.num_cells(); ++c) {
    const fe::QuadratureRule<double, 2>& rule = fe::quadrature<double, 2>(fe::Shape::quadrangle, 6);
    vr.reinit(c, rule);
    vd.reinit(c, rule);
    const auto w = vr.weights();
    const auto x = vr.points();
    const auto psi = vr.bf();
    const auto div = vr.div_bf();
    const auto phi = vd.bf();
    for (int q = 0; q < vr.num_points(); ++q) {
      for (int i = 0; i < vr.size(); ++i) {
        const int ri = static_cast<int>(vr.dofs()[i]);
        for (int j = 0; j < vr.size(); ++j)
          entries.emplace_back(ri, static_cast<int>(vr.dofs()[j]), w(q) * psi[q].row(i).dot(psi[q].row(j)));
        for (int m = 0; m < vd.size(); ++m) {
          const int dm = static_cast<int>(n_rt + vd.dofs()[m]);
          const double bmi = w(q) * phi[q](m, 0) * div[q](i, 0);
          entries.emplace_back(dm, ri, bmi);
          entries.emplace_back(ri, dm, -bmi);
        }
      }
      for (int m = 0; m < vd.size(); ++m) b(n_rt + vd.dofs()[m]) -= w(q) * 1.25 * exact(x(0, q), x(1, q)) * phi[q](m, 0);
    }
  }
  for (fe::Index e = 0; e < mesh.num_entities(1); ++e) {
    const int color = std::as_const(mesh).colors(1)[static_cast<std::size_t>(e)];
    if (color != 2 && color != 4) continue;
    const fe::CellEntity side = mesh.entity_cells(1, e)[0];
    vr.reinit(side.cell, side.entity, fe::quadrature<double, 1>(fe::Shape::line, 6));
    const auto w = vr.weights();
    const auto x = vr.points();
    const auto normal = vr.normals();
    const auto psi = vr.bf();
    for (int q = 0; q < vr.num_points(); ++q)
      for (int i = 0; i < vr.size(); ++i)
        b(vr.dofs()[i]) -= w(q) * exact(x(0, q), x(1, q)) * psi[q].row(i).dot(normal.col(q));
  }
  Eigen::SparseMatrix<double> A(n, n);
  A.setFromTriplets(entries.begin(), entries.end());

  // The flux sigma . n on the sides 1 and 3, n pointing out of the square: u / 2 on y = 0, -u / 2 on y = 1.
  fe::AffineConstraints<double> constraints(n);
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
  constraints.close();
  const Eigen::SparseMatrix<double> Ar = fe::reduce(constraints, A);  // not symmetric
  Eigen::SparseLU<Eigen::SparseMatrix<double>> lu(Ar);
  const fe::Vector<double> free = lu.solve(fe::reduce_rhs(constraints, A, b));
  const fe::Vector<double> solution = fe::expand(constraints, free);

  double es = 0, eu = 0;
  for (fe::Index c = 0; c < mesh.num_cells(); ++c) {
    const fe::QuadratureRule<double, 2>& rule = fe::quadrature<double, 2>(fe::Shape::quadrangle, 8);
    vr.reinit(c, rule);
    vd.reinit(c, rule);
    const auto w = vr.weights();
    const auto x = vr.points();
    const auto psi = vr.bf();
    const auto phi = vd.bf();
    for (int q = 0; q < vr.num_points(); ++q) {
      const double u = exact(x(0, q), x(1, q));
      Eigen::RowVector2d sigma(u, u / 2);  // sigma_h - sigma
      double u_h = 0;
      for (int i = 0; i < vr.size(); ++i) sigma += solution(vr.dofs()[i]) * psi[q].row(i);
      for (int m = 0; m < vd.size(); ++m) u_h += solution(n_rt + vd.dofs()[m]) * phi[q](m, 0);
      es += w(q) * sigma.squaredNorm();
      eu += w(q) * (u_h - u) * (u_h - u);
    }
  }
  return {std::sqrt(es), std::sqrt(eu), n, constraints.num_constrained()};
}

void space_constraints() {
  cout << "--- 35.8 constraints from a space\n";
  // 1. The Poisson problem of docs/constraints/poisson.md: one call replaces the loop over boundary_dofs.
  {
    const fe::Mesh<double, 2> mesh = square(2);
    const fe::FunctionSpace<double, 2> space(mesh, fe::Family::Lagrange, 2);
    const auto exact = [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> u) {
      u.row(0) = (x.row(0).array().square() - x.row(1).array().square() + 1).matrix();
    };
    fe::AffineConstraints<double> dirichlet(space.num_dofs());
    fe::constrain_trace(dirichlet, space, exact);  // every boundary facet
    dirichlet.close();
    fe::Vector<double> g = fe::Vector<double>::Zero(space.num_dofs());
    fe::interpolate_boundary(space, exact, g);
    const fe::Vector<double> x = fe::expand(dirichlet, fe::Vector<double>::Zero(9));
    cout << "Poisson: " << dirichlet.num_constrained() << " constrained DOFs\n";
    check(dirichlet.num_constrained() == 16 && same(x, g), "constrain_trace on the Poisson problem");
  }

  // 2. A mixed Poisson problem with flux conditions, RT_1 x DG_1 on 8 x 8 and 16 x 16 quadrangles.
  const MixedResult coarse = mixed_poisson(8);
  const MixedResult fine = mixed_poisson(16);
  const double sigma_rate = std::log2(coarse.sigma_error / fine.sigma_error);
  const double u_rate = std::log2(coarse.u_error / fine.u_error);
  std::printf("mixed Poisson: %lld DOFs, %lld constrained; errors %.3g and %.3g (sigma), %.3g and %.3g (u); rates %.2f "
              "and %.2f\n",
              static_cast<long long>(coarse.dofs), static_cast<long long>(coarse.constrained), coarse.sigma_error,
              fine.sigma_error, coarse.u_error, fine.u_error, sigma_rate, u_rate);
  check(std::abs(sigma_rate - 2) < 0.1 && std::abs(u_rate - 2) < 0.1, "the rates of the mixed Poisson problem");

  // 3. RWG functions on an open plate: no current leaves it.
  {
    fe::PointMatrix<double, 3> nodes(3, 16);
    for (int j = 0; j < 4; ++j)
      for (int i = 0; i < 4; ++i) nodes.col(i + 4 * j) << i / 3.0, j / 3.0, 0.1 * (i * i - j * j) / 9.0;
    fe::Mesh<double, 2, 3> plate(std::move(nodes));
    fe::IndexMatrix cells(3, 18);
    for (int j = 0; j < 3; ++j)
      for (int i = 0; i < 3; ++i) {
        const int v = i + 4 * j;
        cells.col(2 * (i + 3 * j)) << v, v + 1, v + 5;
        cells.col(2 * (i + 3 * j) + 1) << v, v + 5, v + 4;
      }
    plate.add_cells({fe::Family::Lagrange, fe::Shape::triangle, 1, {}}, cells);
    const fe::FunctionSpace<double, 2, 3> rwg(plate, fe::Family::RT, 0);  // one DOF per edge
    fe::AffineConstraints<double> no_leak(rwg.num_dofs());
    fe::constrain_trace(no_leak, rwg);  // homogeneous, on every boundary edge
    no_leak.close();
    const fe::Matrix<double> Z = fe::Matrix<double>::Identity(rwg.num_dofs(), rwg.num_dofs());  // stands for Z
    const fe::Matrix<double> Zr = fe::reduce(no_leak, Z);
    cout << "RWG: " << rwg.num_dofs() << " edges, " << no_leak.num_constrained() << " free edges constrained, Zr "
         << Zr.rows() << " x " << Zr.cols() << "\n";
    check(rwg.num_dofs() == 33 && no_leak.num_constrained() == 12 && Zr.rows() == 21, "RWG on the plate");
  }

  // 4. Errors and warnings.
  {
    fe::Mesh<double, 2> mesh = square(2);
    colour_sides(mesh);
    const fe::FunctionSpace<double, 2> rt(mesh, fe::Family::RT, 0);
    fe::AffineConstraints<double> constraints(rt.num_dofs());
    const auto flux = [](fe::PointsIn<double, 2>, fe::MatrixOut<double> g) { g.setConstant(1); };
    std::string message;
    try {
      fe::constrain_trace(constraints, rt, flux, {fe::no_color});  // the interior edges have no colour
    } catch (const std::invalid_argument& e) {
      message = e.what();
    }
    cout << message << "\n";
    check(message.find("is inside the mesh, where the direction of the normal of a flux is not defined") !=
              std::string::npos && constraints.num_constrained() == 0,
          "flux on an interior facet");
    fe::constrain_trace(constraints, rt, {fe::no_color});  // a zero flux has no direction: accepted
    std::vector<std::string> warnings;
    fe::set_warning_handler([&](std::string_view w) { warnings.emplace_back(w); });
    fe::constrain_trace(constraints, rt, flux, {2, 7});
    fe::set_warning_handler([](std::string_view w) { std::cerr << "fe warning: " << w << '\n'; });
    cout << "warning: " << (warnings.empty() ? "" : warnings[0]) << "\n";
    constraints.close();
    cout << "constrained: " << constraints.num_constrained() << "\n";
    check(warnings == std::vector<std::string>{"constrain_trace: no facet has the colour 7"} &&
              constraints.num_constrained() == 4 + 2,
          "the warning of an unknown colour");
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// docs/constraints/periodic.md: periodic conditions
// ---------------------------------------------------------------------------------------------------------------------

/// The translations of the unit square onto itself: (x, y) -> (x - 1, y) and (x, y) -> (x, y - 1).
void shift_x(fe::PointsIn<double, 2> x, fe::MatrixOut<double> y) {
  y = x;
  y.row(0).array() -= 1;
}
void shift_y(fe::PointsIn<double, 2> x, fe::MatrixOut<double> y) {
  y = x;
  y.row(1).array() -= 1;
}

/// The L2 error of -laplacian(u) + u = f on the unit square cut into k x k quadrangles, with Q2 elements and u periodic
/// in x and in y, for u = cos(2 pi (x + y)); also the numbers of DOFs and of constrained DOFs.
struct PeriodicResult {
  double error;
  fe::Index dofs, constrained;
};
PeriodicResult doubly_periodic(int k) {
  fe::Mesh<double, 2> mesh = square(k);
  colour_sides(mesh);  // 1: y = 0, 2: x = 1, 3: y = 1, 4: x = 0
  const fe::FunctionSpace<double, 2> space(mesh, fe::Family::Lagrange, 2);
  const fe::Index n = space.num_dofs();
  const double pi = 3.14159265358979323846;
  const auto exact = [pi](double x, double y) { return std::cos(2 * pi * (x + y)); };

  // The stiffness and mass matrices as triplets, and the load of f = (8 pi^2 + 1) u (tutorial 1).
  std::vector<Eigen::Triplet<double>> entries;
  fe::Vector<double> b = fe::Vector<double>::Zero(n);
  fe::CellValues<double, 2> values(space);
  for (fe::Index c = 0; c < mesh.num_cells(); ++c) {
    values.reinit(c, fe::quadrature<double, 2>(fe::Shape::quadrangle, 6));
    const auto w = values.weights();
    const auto x = values.points();
    const auto phi = values.bf();
    const auto grad = values.grad_bf();
    const fe::Span<fe::Index> dofs = values.dofs();
    for (int q = 0; q < values.num_points(); ++q)
      for (int i = 0; i < values.size(); ++i) {
        b(dofs[i]) += w(q) * (8 * pi * pi + 1) * exact(x(0, q), x(1, q)) * phi[q](i, 0);
        for (int j = 0; j < values.size(); ++j)
          entries.emplace_back(static_cast<int>(dofs[i]), static_cast<int>(dofs[j]),
                               w(q) * (grad[q].row(i).dot(grad[q].row(j)) + phi[q](i, 0) * phi[q](j, 0)));
      }
  }
  Eigen::SparseMatrix<double> A(n, n);
  A.setFromTriplets(entries.begin(), entries.end());

  fe::AffineConstraints<double> periodic(n);
  fe::constrain_periodic(periodic, space, {2}, {4}, shift_x);  // x = 1 onto x = 0
  fe::constrain_periodic(periodic, space, {3}, {1}, shift_y);  // y = 1 onto y = 0
  periodic.close();
  const Eigen::SparseMatrix<double> Ar = fe::reduce(periodic, A);
  const Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt(Ar);
  const fe::Vector<double> u = fe::expand(periodic, ldlt.solve(fe::reduce_rhs(periodic, A, b)));

  double e = 0;
  for (fe::Index c = 0; c < mesh.num_cells(); ++c) {
    values.reinit(c, fe::quadrature<double, 2>(fe::Shape::quadrangle, 8));
    const auto w = values.weights();
    const auto x = values.points();
    const auto phi = values.bf();
    for (int q = 0; q < values.num_points(); ++q) {
      double u_h = 0;
      for (int i = 0; i < values.size(); ++i) u_h += u(values.dofs()[i]) * phi[q](i, 0);
      e += w(q) * std::pow(u_h - exact(x(0, q), x(1, q)), 2);
    }
  }
  return {std::sqrt(e), n, periodic.num_constrained()};
}

void periodic_conditions() {
  cout << "--- 35.9 periodic conditions\n";
  // 1. The constraints of sparse-matrices.md in two calls: periodic in x, then u = 0 on y = 0 and y = 1, added last.
  {
    fe::Mesh<double, 2> mesh = square(4);
    colour_sides(mesh);
    const fe::FunctionSpace<double, 2> space(mesh, fe::Family::Lagrange, 2);
    const fe::Index n = space.num_dofs();
    fe::AffineConstraints<double> constraints(n);
    fe::constrain_periodic(constraints, space, {2}, {4}, shift_x);  // each DOF of x = 1 tied to its partner on x = 0
    fe::constrain_trace(constraints, space, {1, 3});                // u = 0 on y = 0 and y = 1
    constraints.close();

    // The loop of sparse-matrices.md, for the comparison.
    const fe::PointMatrix<double, 2> points = space.dof_points();
    const auto near = [](double a, double b) { return std::abs(a - b) < 1e-12; };
    fe::AffineConstraints<double> loop(n);
    for (fe::Index j = 0; j < n; ++j) {
      if (!near(points(0, j), 1)) continue;
      for (fe::Index k = 0; k < n; ++k)
        if (near(points(0, k), 0) && near(points(1, k), points(1, j))) loop.constrain(j, {{k, 1.0}});
    }
    for (fe::Index j = 0; j < n; ++j)
      if (near(points(1, j), 0) || near(points(1, j), 1)) loop.constrain(j, 0.0);
    loop.close();
    const fe::Matrix<double> free =
        fe::Matrix<double>::Random(static_cast<fe::Index>(constraints.free_dofs().size()), 1);
    const bool equal = constraints.free_dofs() == loop.free_dofs() &&
                       same(fe::expand(constraints, free), fe::expand(loop, free));
    cout << "sparse matrices: " << constraints.num_constrained() << " constrained, the same constraints as the loop: "
         << equal << "\n";
    check(constraints.num_constrained() == 25 && equal, "the constraints of sparse-matrices.md");
  }

  // 2. Doubly periodic: the four corners tied together; the errors decrease at order 3.
  const PeriodicResult coarse = doubly_periodic(8);
  const PeriodicResult fine = doubly_periodic(16);
  const double rate = std::log2(coarse.error / fine.error);
  std::printf("doubly periodic: %lld DOFs, %lld constrained; errors %.3g and %.3g; rate %.2f\n",
              static_cast<long long>(coarse.dofs), static_cast<long long>(coarse.constrained), coarse.error,
              fine.error, rate);
  check(coarse.dofs == 289 && coarse.constrained == 33 && fine.constrained == 65 && std::abs(rate - 3) < 0.2,
        "the doubly periodic problem");

  // 3. A quarter turn about the corner (0, 0): the sector of a domain with a fourfold symmetry.
  {
    fe::Mesh<double, 2> mesh = square(2);
    colour_sides(mesh);
    const fe::FunctionSpace<double, 2> space(mesh, fe::Family::Lagrange, 2);  // 5 DOFs on each side
    const auto quarter_turn = [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> y) {  // (x, y) -> (-y, x)
      y.row(0) = -x.row(1);
      y.row(1) = x.row(0);
    };
    fe::AffineConstraints<double> sector(space.num_dofs()), anti(space.num_dofs());
    fe::constrain_periodic(sector, space, {1}, {4}, quarter_turn);        // y = 0 onto x = 0
    fe::constrain_periodic(anti, space, {1}, {4}, quarter_turn, -1.0);  // antiperiodic
    sector.close();
    anti.close();
    const fe::PointMatrix<double, 2> points = space.dof_points();
    fe::Index centre = 0;  // the DOF at (0, 0), its own image
    while (points.col(centre).norm() > 1e-12) ++centre;
    cout << "quarter turn: " << sector.num_constrained() << " constrained, centre free: "
         << !sector.is_constrained(centre) << "; antiperiodic: " << anti.num_constrained()
         << " constrained, centre zero: " << (anti.is_constrained(centre)) << "\n";
    check(sector.num_constrained() == 4 && !sector.is_constrained(centre) && anti.num_constrained() == 5 &&
              anti.is_constrained(centre),
          "the quarter turn");
  }

  // 4. Errors.
  {
    fe::Mesh<double, 2> mesh = square(2);
    colour_sides(mesh);
    const fe::FunctionSpace<double, 2> space(mesh, fe::Family::Lagrange, 2);
    fe::AffineConstraints<double> constraints(space.num_dofs());
    const auto wrong_way = [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> y) {  // (x, y) -> (x + 1, y)
      y = x;
      y.row(0).array() += 1;
    };
    std::string message;
    try {
      fe::constrain_periodic(constraints, space, {2}, {4}, wrong_way);  // x = 1 is sent to x = 2
    } catch (const std::invalid_argument& e) {
      message = e.what();
    }
    cout << message << "\n";
    check(message.find("has no partner: no DOF of the target colours lies at its image (2, ") != std::string::npos &&
              message.find("; the nearest is at distance 2") != std::string::npos &&
              constraints.num_constrained() == 0,
          "the transform the wrong way");
    const fe::FunctionSpace<double, 2> rt(mesh, fe::Family::RT, 0);
    try {
      fe::constrain_periodic(constraints, rt, {2}, {4}, shift_x);
      message.clear();
    } catch (const std::invalid_argument& e) {
      message = e.what();
    }
    cout << message << "\n";
    check(message == "fe: constrain_periodic: RT is not a scalar point family (Lagrange or Serendipity)",
          "the family of the space");
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// docs/constraints/complex.md: complex scalars
// ---------------------------------------------------------------------------------------------------------------------

using Complex = std::complex<double>;

/// The L2 error of -laplacian(u) + u = f on the unit square cut into k x k quadrangles, with Q2 elements, for
/// u = exp(i (kx x + ky y)), so f = (kx^2 + ky^2 + 1) u: u is quasi-periodic in x, u(1, y) = exp(i kx) u(0, y), and
/// equal to the exact solution on y = 0 and y = 1. Also the numbers of DOFs and of constrained DOFs, the largest
/// departure of the reduced matrix from its adjoint, and the difference between the reduction and the elimination.
struct WaveResult {
  double error;
  fe::Index dofs, constrained;
  double hermitian, methods;
};
WaveResult quasi_periodic_wave(int k) {
  fe::Mesh<double, 2> mesh = square(k);
  colour_sides(mesh);  // 1: y = 0, 2: x = 1, 3: y = 1, 4: x = 0
  const fe::FunctionSpace<double, 2> space(mesh, fe::Family::Lagrange, 2);
  const fe::Index n = space.num_dofs();
  const double kx = 2.0, ky = -1.3;
  const auto exact = [kx, ky](double x, double y) { return std::polar(1.0, kx * x + ky * y); };

  // The matrix of -laplacian(u) + u, real but stored as complex, and the complex load (tutorial 1).
  std::vector<Eigen::Triplet<Complex>> entries;
  fe::Vector<Complex> b = fe::Vector<Complex>::Zero(n);
  fe::CellValues<double, 2> values(space);
  for (fe::Index c = 0; c < mesh.num_cells(); ++c) {
    values.reinit(c, fe::quadrature<double, 2>(fe::Shape::quadrangle, 6));
    const auto w = values.weights();
    const auto x = values.points();
    const auto phi = values.bf();
    const auto grad = values.grad_bf();
    const fe::Span<fe::Index> dofs = values.dofs();
    for (int q = 0; q < values.num_points(); ++q)
      for (int i = 0; i < values.size(); ++i) {
        b(dofs[i]) += w(q) * (kx * kx + ky * ky + 1) * exact(x(0, q), x(1, q)) * phi[q](i, 0);
        for (int j = 0; j < values.size(); ++j)
          entries.emplace_back(static_cast<int>(dofs[i]), static_cast<int>(dofs[j]),
                               w(q) * (grad[q].row(i).dot(grad[q].row(j)) + phi[q](i, 0) * phi[q](j, 0)));
      }
  }
  Eigen::SparseMatrix<Complex> A(n, n);
  A.setFromTriplets(entries.begin(), entries.end());

  // The data of the Dirichlet condition: complex values, MatrixOut<Complex>.
  const auto wave = [exact](fe::PointsIn<double, 2> x, fe::MatrixOut<Complex> u) {
    for (Eigen::Index q = 0; q < x.cols(); ++q) u(0, q) = exact(x(0, q), x(1, q));
  };
  fe::AffineConstraints<Complex> constraints(n);
  fe::constrain_periodic(constraints, space, {2}, {4}, shift_x, std::polar(1.0, kx));  // u(1, y) = exp(i kx) u(0, y)
  fe::constrain_trace(constraints, space, wave, {1, 3});  // u = exp(i (kx x + ky y)) on y = 0 and y = 1, last
  constraints.close();
  const Eigen::SparseMatrix<Complex> Ar = fe::reduce(constraints, A);  // Hermitian positive definite
  const Eigen::SimplicialLDLT<Eigen::SparseMatrix<Complex>> ldlt(Ar);
  const fe::Vector<Complex> u = fe::expand(constraints, ldlt.solve(fe::reduce_rhs(constraints, A, b)));

  // The same solution by the elimination.
  Eigen::SparseMatrix<Complex> Ae = A;
  fe::Vector<Complex> be = b;
  fe::eliminate(constraints, Ae, be);
  Eigen::SparseLU<Eigen::SparseMatrix<Complex>> lu(Ae);
  fe::Vector<Complex> ue = lu.solve(be);
  fe::distribute(constraints, ue);

  double e = 0;
  for (fe::Index c = 0; c < mesh.num_cells(); ++c) {
    values.reinit(c, fe::quadrature<double, 2>(fe::Shape::quadrangle, 8));
    const auto w = values.weights();
    const auto x = values.points();
    const auto phi = values.bf();
    for (int q = 0; q < values.num_points(); ++q) {
      Complex u_h = 0;
      for (int i = 0; i < values.size(); ++i) u_h += u(values.dofs()[i]) * phi[q](i, 0);
      e += w(q) * std::norm(u_h - exact(x(0, q), x(1, q)));
    }
  }
  const Eigen::SparseMatrix<Complex> adjoint = Ar.adjoint();
  const Eigen::SparseMatrix<Complex> difference = Ar - adjoint;
  double hermitian = 0;
  for (Eigen::Index p = 0; p < difference.nonZeros(); ++p)
    hermitian = std::max(hermitian, std::abs(difference.valuePtr()[p]));
  return {std::sqrt(e), n, constraints.num_constrained(), hermitian, (u - ue).cwiseAbs().maxCoeff()};
}

void complex_scalars() {
  cout << "--- 35.10 complex scalars\n";
  // 1. The Bloch waves of a chain of 12 P1 elements on [0, 1], with x_12 = exp(0.7 i) x_0.
  {
    const int n = 12;
    const double h = 1.0 / n, theta = 0.7;
    fe::Matrix<Complex> K = fe::Matrix<Complex>::Zero(n + 1, n + 1), M = fe::Matrix<Complex>::Zero(n + 1, n + 1);
    for (int e = 0; e < n; ++e) {
      const Eigen::Matrix2d stiffness = (Eigen::Matrix2d() << 1, -1, -1, 1).finished() / h;
      const Eigen::Matrix2d mass = (Eigen::Matrix2d() << 2, 1, 1, 2).finished() * (h / 6);
      K.block(e, e, 2, 2) += stiffness.cast<Complex>();
      M.block(e, e, 2, 2) += mass.cast<Complex>();
    }
    fe::AffineConstraints<Complex> bloch(n + 1);
    bloch.constrain(n, {{0, std::polar(1.0, theta)}});  // x_12 = exp(i theta) x_0
    bloch.close();
    const fe::Matrix<Complex> Kr = fe::reduce(bloch, K), Mr = fe::reduce(bloch, M);  // 12 x 12, Hermitian
    const Complex corner = Kr(0, n - 1);  // -12 exp(-i theta): x_11 enters the equation of x_0 as x_-1
    const Eigen::GeneralizedSelfAdjointEigenSolver<fe::Matrix<Complex>> waves(Kr, Mr);
    const auto lambda = [h](double phi) { return 6 / (h * h) * (1 - std::cos(phi)) / (2 + std::cos(phi)); };
    const double pi = 3.14159265358979323846;
    cout << "Kr(0, 11) = (" << corner.real() << ", " << corner.imag() << "), the two lowest eigenvalues "
         << waves.eigenvalues()(0) << " and " << waves.eigenvalues()(1) << "\n";
    check(std::abs(corner + std::polar(12.0, -theta)) < 1e-12 && (Kr - Kr.adjoint()).cwiseAbs().maxCoeff() < 1e-12 &&
              std::abs(waves.eigenvalues()(0) - lambda(theta / n)) < 1e-10 &&
              std::abs(waves.eigenvalues()(1) - lambda((theta - 2 * pi) / n)) < 1e-10,
          "the Bloch waves of the chain");
  }
  // 2. A wave that is quasi-periodic in x, with complex Dirichlet data on y = 0 and y = 1.
  {
    const WaveResult coarse = quasi_periodic_wave(8), fine = quasi_periodic_wave(16);
    const double rate = std::log2(coarse.error / fine.error);
    for (const WaveResult& r : {coarse, fine})
      cout << r.dofs << " DOFs, " << r.constrained << " constrained, L2 error " << r.error << ", Hermitian within "
           << r.hermitian << ", methods within " << r.methods << "\n";
    cout << "rate " << rate << "\n";
    check(coarse.dofs == 289 && coarse.constrained == 49 && std::abs(rate - 3) < 0.2 && fine.hermitian < 1e-12 &&
              fine.methods < 1e-10,
          "the quasi-periodic wave");
  }
}

}  // namespace

int main() {
  cout << std::boolalpha;
  try {
    building();
    reduction_and_elimination();
    periodic_convection();
    poisson();
    sparse_matrices();
    space_constraints();
    periodic_conditions();
    complex_scalars();
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
  return 0;
}
