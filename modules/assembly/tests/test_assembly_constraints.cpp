// Tests of the constraints applied during assembly (module 5, phase 5): both methods against module 4's reduce,
// reduce_rhs and eliminate applied after assembly, for every storage, with a non-symmetric form, real and complex
// constraints with values, chains and masters in another field; the matrix alone, forms of different degrees, several
// calls into one storage, a zero diagonal, threads, and the errors.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <vector>

#include "assembly_problem.hpp"

namespace fe::test {
namespace {

using AllScalars = ::testing::Types<float, double, std::complex<float>, std::complex<double>>;

template <class S>
class AssemblyConstraints : public ::testing::Test {};
TYPED_TEST_SUITE(AssemblyConstraints, AllScalars);

/// Linear relations with forward masters (some of them constrained, which makes chains; some in the other field),
/// relations of one master, and Dirichlet lines, with values when `values` is true. Complex coefficients for complex S.
template <class S>
AffineConstraints<S> some_constraints(Index n, bool values = true) {
  AffineConstraints<S> c(n);
  for (Index i = 0; i + 9 < n; ++i) {
    const S g = values ? S(Real<S>(0.1 * double(i % 5 + 1))) : S(0);
    if (i % 7 == 3)
      c.constrain(i, {{i + 1, S(0.5) + unit<S>()}, {i + 5, S(-0.25)}}, g);
    else if (i % 11 == 0)
      c.constrain(i, {{i + 3, unit<S>()}}, S(0));  // i + 3 may be constrained by a line of two masters
  }
  for (Index i = 6; i < n; i += 13) c.constrain(i, values ? S(Real<S>(0.3)) : S(0));  // replaces a relation set above
  c.close();
  return c;
}

/// The reference of module 4: A and B assembled, then reduced or eliminated.
template <class S>
struct Reference {
  Matrix<S> A, B;
  Reference(const Matrix<S>& full, const Matrix<S>& rhs, const AffineConstraints<S>& c, ConstraintMethod method) {
    if (method == ConstraintMethod::reduction) {
      A = reduce(c, full);
      B = rhs.cols() > 0 ? reduce_rhs(c, full, rhs) : Matrix<S>();
    } else {
      A = full;
      B = rhs;
      eliminate(c, A, B);
    }
  }
};

/// The first output row of each field: the free unknowns before its first DOF for the reduction.
template <class S, class Space>
std::vector<Index> output_starts(const Space& space, const AffineConstraints<S>& c, ConstraintMethod method) {
  std::vector<Index> starts;
  for (int f = 0; f <= space.num_fields(); ++f) {
    const Index first = f < space.num_fields() ? space.offset(f) : space.num_dofs();
    const std::vector<Index>& free = c.free_dofs();
    starts.push_back(method == ConstraintMethod::reduction
                         ? static_cast<Index>(std::lower_bound(free.begin(), free.end(), first) - free.begin())
                         : first);
  }
  return starts;
}

const char* name(ConstraintMethod method) {
  return method == ConstraintMethod::reduction ? "reduction" : "elimination";
}

TYPED_TEST(AssemblyConstraints, EveryStorageMatchesModule4) {
  using S = TypeParam;
  const double tol = matrix_tolerance<S>();
  const Problem<S> problem;
  const Index n = problem.product.num_dofs();
  const AffineConstraints<S> c = some_constraints<S>(n);
  ASSERT_GT(c.num_constrained(), 10);
  const Matrix<S> full = dense(problem.a);
  const Matrix<S> rhs = dense(problem.l);
  for (const ConstraintMethod method : {ConstraintMethod::reduction, ConstraintMethod::elimination}) {
    SCOPED_TRACE(name(method));
    const Reference<S> ref(full, rhs, c, method);
    const Index m = ref.A.rows();
    EXPECT_EQ(m, method == ConstraintMethod::reduction ? n - c.num_constrained() : n);

    Matrix<S> A, B;
    assemble(problem.a, problem.l, c, method, A, B);
    EXPECT_LT(relative_difference(A, ref.A), tol);
    EXPECT_LT(relative_difference(B, ref.B), tol);

    Eigen::SparseMatrix<S> csc;
    Matrix<S> B1;
    assemble(problem.a, problem.l, c, method, csc, B1);
    EXPECT_LT(relative_difference(Matrix<S>(csc), ref.A), tol);
    EXPECT_LT(relative_difference(B1, ref.B), tol);
    Eigen::SparseMatrix<S, Eigen::RowMajor> csr;
    Matrix<S> B2;
    assemble(problem.a, problem.l, c, method, csr, B2);
    EXPECT_LT(relative_difference(Matrix<S>(csr), ref.A), tol);
    EXPECT_EQ(csr.nonZeros(), csc.nonZeros());
    // The pattern holds every entry of the condensed matrix; with the elimination, the rows and columns of the
    // constrained unknowns hold their diagonal entry only.
    for (Index j = 0; j < m; ++j)
      for (Index i = 0; i < m; ++i)
        if (ref.A(i, j) != S(0)) EXPECT_NE(csc.coeff(i, j), S(0)) << i << ", " << j;
    if (method == ConstraintMethod::elimination)
      for (Index d = 0; d < n; ++d)
        if (c.is_constrained(d)) {
          EXPECT_EQ(csc.col(d).nonZeros(), 1) << d;
          EXPECT_EQ(csr.row(d).nonZeros(), 1) << d;
        }

    // The arrays of the user, unsorted.
    std::vector<int> outer(csr.outerIndexPtr(), csr.outerIndexPtr() + csr.outerSize() + 1);
    std::vector<int> inner(csr.innerIndexPtr(), csr.innerIndexPtr() + csr.nonZeros());
    for (Index r = 0; r < csr.outerSize(); ++r)
      std::reverse(inner.begin() + outer[static_cast<std::size_t>(r)],
                   inner.begin() + outer[static_cast<std::size_t>(r) + 1]);
    std::vector<S> values(inner.size(), S(0));
    Matrix<S> B3;
    assemble(problem.a, problem.l, c, method,
             Eigen::Map<Eigen::SparseMatrix<S, Eigen::RowMajor>>(m, m, csr.nonZeros(), outer.data(), inner.data(),
                                                                 values.data()),
             B3);
    Matrix<S> mapped = Matrix<S>::Zero(m, m);
    for (Index r = 0; r < m; ++r)
      for (int k = outer[static_cast<std::size_t>(r)]; k < outer[static_cast<std::size_t>(r) + 1]; ++k)
        mapped(r, inner[static_cast<std::size_t>(k)]) += values[static_cast<std::size_t>(k)];
    EXPECT_LT(relative_difference(mapped, ref.A), tol);

    std::vector<Eigen::Triplet<S>> triplets;
    Matrix<S> B4;
    assemble(problem.a, problem.l, c, method, triplets, B4);
    Eigen::SparseMatrix<S> from_triplets(m, m);
    from_triplets.setFromTriplets(triplets.begin(), triplets.end());
    EXPECT_LT(relative_difference(Matrix<S>(from_triplets), ref.A), tol);

    // Blocks of the fields, in the numbering of the output.
    const std::vector<Index> starts = output_starts(problem.product, c, method);
    std::vector<Matrix<S>> dense_blocks;
    std::vector<Eigen::SparseMatrix<S>> sparse_blocks;
    Matrix<S> B5, B6;
    assemble(problem.a, problem.l, c, method, dense_blocks, B5);
    assemble(problem.a, problem.l, c, method, sparse_blocks, B6);
    ASSERT_EQ(dense_blocks.size(), 4u);
    ASSERT_EQ(sparse_blocks.size(), 4u);
    for (int r = 0; r < 2; ++r)
      for (int s = 0; s < 2; ++s) {
        const std::size_t k = static_cast<std::size_t>(2 * r + s);
        const Matrix<S> expected =
            ref.A.block(starts[r], starts[s], starts[r + 1] - starts[r], starts[s + 1] - starts[s]);
        EXPECT_LT(relative_difference(dense_blocks[k], expected), tol) << k;
        EXPECT_LT(relative_difference(Matrix<S>(sparse_blocks[k]), expected), tol) << k;
      }
    EXPECT_LT(relative_difference(B6, ref.B), tol);
  }
}

TYPED_TEST(AssemblyConstraints, MatrixAloneAndDegrees) {
  using S = TypeParam;
  using T = Real<S>;
  const double tol = matrix_tolerance<S>();
  const Problem<S> problem;
  const Index n = problem.product.num_dofs();
  const AffineConstraints<S> c = some_constraints<S>(n);
  const Matrix<S> full = dense(problem.a);
  // The datum x^5 y needs the degree 6.
  auto l6 = linear_form<S>(problem.product, 6);
  l6.add(1, Operator::value, problem.mesh, [](PointsIn<T, 2> x, MatrixOut<S> f) {
    for (Index q = 0; q < x.cols(); ++q) f(0, q) = S(std::pow(x(0, q), T(5)) * x(1, q));
  });
  const Matrix<S> rhs6 = dense(l6);
  for (const ConstraintMethod method : {ConstraintMethod::reduction, ConstraintMethod::elimination}) {
    SCOPED_TRACE(name(method));
    // Without right sides, the values are not used: the matrix is that of the homogeneous constraints.
    const Reference<S> ref(full, Matrix<S>(n, 0), c, method);
    Eigen::SparseMatrix<S> A;
    assemble(problem.a, c, method, A);
    EXPECT_LT(relative_difference(Matrix<S>(A), ref.A), tol);
    // Forms of different degrees: two passes, the lifting of the values in the first.
    const Reference<S> ref6(full, rhs6, c, method);
    Eigen::SparseMatrix<S> A6;
    Matrix<S> B6;
    assemble(problem.a, l6, c, method, A6, B6);
    EXPECT_LT(relative_difference(Matrix<S>(A6), ref6.A), tol);
    EXPECT_LT(relative_difference(B6, ref6.B), tol);
  }
}

TYPED_TEST(AssemblyConstraints, SeveralCallsAddUp) {
  using S = TypeParam;
  const double tol = matrix_tolerance<S>();
  const Problem<S> problem;
  const Index n = problem.product.num_dofs();
  const AffineConstraints<S> c = some_constraints<S>(n);
  const Matrix<S> full = dense(problem.a);
  const Matrix<S> rhs = dense(problem.l);
  // The operator terms and the interior kernel of the problem in two forms, assembled one after the other.
  auto volume = bilinear_form<S>(problem.product, problem.product, 4);
  volume.add(0, Operator::grad, 0, Operator::grad, problem.mesh, S(1) + unit<S>())
      .add(0, Operator::value, 0, Operator::grad, problem.mesh, material_rows<S, 2>(varying_matrix<S, 2>(2, 4)))
      .add(0, Operator::div, 1, Operator::value, problem.mesh, S(-1))
      .add(1, Operator::value, 0, Operator::div, problem.mesh, S(1));
  auto facets = bilinear_form<S>(problem.product, problem.product, 4);
  facets.add_interior([](const auto& ctx, MatrixOut<S> local) {
    const auto& p = ctx.test.field(1);
    const auto& q = ctx.test_across->field(1);
    const int first = ctx.test.row(1);
    const int across = ctx.test.size() + ctx.test_across->row(1);
    const auto phi = p.bf();
    const auto psi = q.bf();
    const auto w = p.weights();
    for (int k = 0; k < p.num_points(); ++k) {
      const Matrix<S> u = phi[k].col(0).template cast<S>();
      const Matrix<S> v = psi[k].col(0).template cast<S>();
      local.block(first, first, u.rows(), u.rows()) += S(w(k)) * u * u.transpose();
      local.block(first, across, u.rows(), v.rows()) -= S(w(k)) * u * v.transpose();
      local.block(across, first, v.rows(), u.rows()) -= S(w(k)) * v * u.transpose();
      local.block(across, across, v.rows(), v.rows()) += S(w(k)) * v * v.transpose();
    }
  });
  ASSERT_LT(relative_difference(Matrix<S>(dense(volume) + dense(facets)), full), tol);

  for (const ConstraintMethod method : {ConstraintMethod::reduction, ConstraintMethod::elimination}) {
    SCOPED_TRACE(name(method));
    const Reference<S> ref(full, rhs, c, method);
    // The same call twice gives twice the system.
    Eigen::SparseMatrix<S> A;
    Matrix<S> B;
    assemble(problem.a, problem.l, c, method, A, B);
    assemble(problem.a, problem.l, c, method, A, B);
    EXPECT_LT(relative_difference(Matrix<S>(A), Matrix<S>(S(2) * ref.A)), tol);
    EXPECT_LT(relative_difference(B, Matrix<S>(S(2) * ref.B)), tol);
    // The two parts in two calls give the whole system. The second call takes right sides too, with a linear form
    // without terms, so that it adds its lifting and its share of d_i g_i.
    auto nothing = linear_form<S>(problem.product, 4, 2);
    Matrix<S> D, F;
    assemble(volume, problem.l, c, method, D, F);
    assemble(facets, nothing, c, method, D, F);
    if (method == ConstraintMethod::elimination)
      // The diagonal of a constrained unknown is the sum of those of the two calls, which is A_ii except where a call
      // replaced its zero by its mean; its right sides stay d_i g_i, so x_i = g_i.
      for (Index d = 0; d < n; ++d) {
        if (!c.is_constrained(d)) continue;
        EXPECT_NE(D(d, d), S(0));
        const Matrix<S> g = ref.B.row(d) / ref.A(d, d);
        EXPECT_LT(relative_difference(Matrix<S>(F.row(d)), Matrix<S>(D(d, d) * g)), tol) << d;
        D(d, d) = ref.A(d, d);
        F.row(d) = ref.B.row(d);
      }
    EXPECT_LT(relative_difference(D, ref.A), tol);
    EXPECT_LT(relative_difference(F, ref.B), tol);
  }
}

TYPED_TEST(AssemblyConstraints, ZeroDiagonalsTakeTheMean) {
  using S = TypeParam;
  const double tol = matrix_tolerance<S>();
  const Problem<S> problem;
  const Index n = problem.product.num_dofs();
  // Stokes without a term on the pressure: the pressure DOFs have a zero diagonal.
  auto stokes = bilinear_form<S>(problem.product, problem.product, 4);
  stokes.add(0, Operator::grad, 0, Operator::grad, problem.mesh)
      .add(0, Operator::div, 1, Operator::value, problem.mesh, S(-1))
      .add(1, Operator::value, 0, Operator::div, problem.mesh, S(-1));
  const Matrix<S> full = dense(stokes);
  const Matrix<S> rhs = dense(problem.l);
  AffineConstraints<S> c(n);
  const Index pressure = problem.product.offset(1);
  c.constrain(pressure, S(2));                                          // a pressure: zero diagonal
  c.constrain(pressure + 4, {{pressure + 1, S(1)}}, S(-1) + unit<S>());  // another one, with a master
  c.constrain(0, S(1));                                                 // a velocity: its own diagonal
  c.close();
  ASSERT_EQ(full(pressure, pressure), S(0));
  const Reference<S> ref(full, rhs, c, ConstraintMethod::elimination);
  Eigen::SparseMatrix<S> A;
  Matrix<S> B;
  assemble(stokes, problem.l, c, ConstraintMethod::elimination, A, B);
  EXPECT_LT(relative_difference(Matrix<S>(A), ref.A), tol);
  EXPECT_LT(relative_difference(B, ref.B), tol);
  EXPECT_NE(ref.A(pressure, pressure), S(0));
  EXPECT_EQ(ref.A(0, 0), full(0, 0));
}

TYPED_TEST(AssemblyConstraints, ThreadsGiveTheSameResult) {
  using S = TypeParam;
  const Problem<S> problem(12);
  const AffineConstraints<S> c = some_constraints<S>(problem.product.num_dofs());
  for (const ConstraintMethod method : {ConstraintMethod::reduction, ConstraintMethod::elimination}) {
    Eigen::SparseMatrix<S> A1;
    Matrix<S> B1;
    assemble(problem.a, problem.l, c, method, A1, B1);
    AssemblyOptions options;
    options.threads = 3;
    Eigen::SparseMatrix<S> A3;
    Matrix<S> B3;
    assemble(problem.a, problem.l, c, method, A3, B3, options);
    ASSERT_EQ(A3.nonZeros(), A1.nonZeros());
    EXPECT_TRUE(std::equal(A1.valuePtr(), A1.valuePtr() + A1.nonZeros(), A3.valuePtr())) << name(method);
    EXPECT_EQ(B1, B3) << name(method);
  }
}

TYPED_TEST(AssemblyConstraints, Errors) {
  using S = TypeParam;
  const Problem<S> problem;
  const Index n = problem.product.num_dofs();
  const auto reduction = ConstraintMethod::reduction;
  AffineConstraints<S> open(n);
  open.constrain(0);
  Matrix<S> A, B;
  EXPECT_TRUE(contains(error_of([&] { assemble(problem.a, problem.l, open, reduction, A, B); }),
                       "assemble: the constraints are not closed"));
  AffineConstraints<S> small(n - 1);
  small.close();
  EXPECT_TRUE(contains(error_of([&] { assemble(problem.a, small, reduction, A); }),
                       "assemble: the constraints have " + std::to_string(n - 1) + " unknowns, and the spaces of the "
                       "forms have " + std::to_string(n) + " and " + std::to_string(n) + " DOFs"));
  const AffineConstraints<S> c = some_constraints<S>(n);
  const Index m = n - c.num_constrained();
  // A filled sparse matrix of the reduced size without the entries; right sides of the full size.
  Eigen::SparseMatrix<S> diagonal(m, m);
  diagonal.setIdentity();
  EXPECT_TRUE(contains(error_of([&] { assemble(problem.a, c, reduction, diagonal); }),
                       "the sparse matrix has no entry ("));
  Eigen::SparseMatrix<S> untouched;
  Matrix<S> wrong = Matrix<S>::Zero(n, 2);
  EXPECT_TRUE(contains(error_of([&] { assemble(problem.a, problem.l, c, reduction, untouched, wrong); }),
                       "the right sides is " + std::to_string(n) + " x 2, and the forms need " + std::to_string(m)));
  EXPECT_EQ(untouched.rows(), 0);
  const ProductSpace<Real<S>, 2> other({{&problem.p2, 2}, {&problem.dg, 1}}, Numbering::by_node);
  auto elsewhere = linear_form<S>(other, 4);
  EXPECT_TRUE(contains(error_of([&] { assemble(problem.a, elsewhere, c, reduction, untouched, B); }),
                       "the linear form is not on the test space of the bilinear form"));
}

}  // namespace
}  // namespace fe::test
