// Tests of the storages, the threads and the complex scalars of the assembly (module 5, phase 4): every storage against
// a dense matrix, filled storage added into, blocks, the matrix and its right sides in one pass, the errors, several
// threads against one, and complex materials against kernels.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <stdexcept>
#include <vector>

#include "assembly_problem.hpp"

namespace fe::test {
namespace {

using AllScalars = ::testing::Types<float, double, std::complex<float>, std::complex<double>>;

template <class S>
class AssemblyStorage : public ::testing::Test {};
TYPED_TEST_SUITE(AssemblyStorage, AllScalars);

TYPED_TEST(AssemblyStorage, EveryStorageGivesTheSameMatrix) {
  using S = TypeParam;
  const double tol = matrix_tolerance<S>();
  const Problem<S> problem;
  const Matrix<S> D = dense(problem.a);
  ASSERT_GT(double(D.cwiseAbs().maxCoeff()), 0.0);

  Eigen::SparseMatrix<S> csc;
  assemble(problem.a, csc);
  EXPECT_LT(relative_difference(Matrix<S>(csc), D), tol);
  EXPECT_TRUE(csc.isCompressed());
  Eigen::SparseMatrix<S, Eigen::RowMajor> csr;
  assemble(problem.a, csr);
  EXPECT_LT(relative_difference(Matrix<S>(csr), D), tol);
  EXPECT_EQ(csr.nonZeros(), csc.nonZeros());
  // A built pattern is a valid compressed matrix: in every outer vector, inner indices strictly increasing.
  const auto strictly_increasing = [](const auto& m) {
    for (Index p = 0; p < m.outerSize(); ++p)
      for (auto k = m.outerIndexPtr()[p] + 1; k < m.outerIndexPtr()[p + 1]; ++k)
        if (m.innerIndexPtr()[k - 1] >= m.innerIndexPtr()[k]) return false;
    return true;
  };
  EXPECT_TRUE(strictly_increasing(csc));
  EXPECT_TRUE(strictly_increasing(csr));
  // The pattern holds every entry that is not zero, and the couplings across the interior facets.
  for (Index j = 0; j < D.cols(); ++j)
    for (Index i = 0; i < D.rows(); ++i)
      if (D(i, j) != S(0)) EXPECT_NE(csc.coeff(i, j), S(0)) << i << ", " << j;

  // The CSR arrays of the user, the inner indices of each row reversed (unsorted), values at zero.
  std::vector<int> outer(csr.outerIndexPtr(), csr.outerIndexPtr() + csr.outerSize() + 1);
  std::vector<int> inner(csr.innerIndexPtr(), csr.innerIndexPtr() + csr.nonZeros());
  for (Index r = 0; r < csr.outerSize(); ++r)
    std::reverse(inner.begin() + outer[static_cast<std::size_t>(r)], inner.begin() + outer[static_cast<std::size_t>(r) + 1]);
  std::vector<S> values(inner.size(), S(0));
  assemble(problem.a, Eigen::Map<Eigen::SparseMatrix<S, Eigen::RowMajor>>(csr.rows(), csr.cols(), csr.nonZeros(),
                                                                          outer.data(), inner.data(), values.data()));
  Matrix<S> mapped = Matrix<S>::Zero(D.rows(), D.cols());
  for (Index r = 0; r < csr.outerSize(); ++r)
    for (int k = outer[static_cast<std::size_t>(r)]; k < outer[static_cast<std::size_t>(r) + 1]; ++k)
      mapped(r, inner[static_cast<std::size_t>(k)]) += values[static_cast<std::size_t>(k)];
  EXPECT_LT(relative_difference(mapped, D), tol);

  std::vector<Eigen::Triplet<S>> triplets;
  assemble(problem.a, triplets);
  Eigen::SparseMatrix<S> from_triplets(D.rows(), D.cols());
  from_triplets.setFromTriplets(triplets.begin(), triplets.end());
  EXPECT_LT(relative_difference(Matrix<S>(from_triplets), D), tol);

  // Blocks of fields: (r, s) at r S + s, the positions inside the fields.
  const auto offset = [&](int f) { return problem.product.offset(f); };
  const auto size = [&](int f) { return problem.product.size(f); };
  std::vector<Matrix<S>> dense_blocks;
  assemble(problem.a, dense_blocks);
  std::vector<Eigen::SparseMatrix<S>> sparse_blocks;
  assemble(problem.a, sparse_blocks);
  ASSERT_EQ(dense_blocks.size(), 4u);
  ASSERT_EQ(sparse_blocks.size(), 4u);
  for (int r = 0; r < 2; ++r)
    for (int s = 0; s < 2; ++s) {
      const Matrix<S> expected = D.block(offset(r), offset(s), size(r), size(s));
      EXPECT_LT(relative_difference(dense_blocks[static_cast<std::size_t>(2 * r + s)], expected), tol);
      EXPECT_LT(relative_difference(Matrix<S>(sparse_blocks[static_cast<std::size_t>(2 * r + s)]), expected), tol);
    }

  // A filled storage is added into; its values set to zero, it is refilled without a new pattern.
  assemble(problem.a, csc);
  EXPECT_LT(relative_difference(Matrix<S>(csc), Matrix<S>(S(2) * D)), tol);
  const S* data = csc.valuePtr();
  csc.coeffs().setZero();
  assemble(problem.a, csc);
  EXPECT_EQ(csc.valuePtr(), data);
  EXPECT_LT(relative_difference(Matrix<S>(csc), D), tol);
  Matrix<S> twice = D;
  assemble(problem.a, twice);
  EXPECT_LT(relative_difference(twice, Matrix<S>(S(2) * D)), tol);
  assemble(problem.a, sparse_blocks);
  EXPECT_LT(relative_difference(Matrix<S>(sparse_blocks[1]),
                                Matrix<S>(S(2) * D.block(offset(0), offset(1), size(0), size(1)))),
            tol);
}

TYPED_TEST(AssemblyStorage, RectangularForms) {
  using S = TypeParam;
  const double tol = matrix_tolerance<S>();
  const Problem<S> problem;
  // The product against the DG pressure alone: rows of the product, columns of the pressure, 2 x 1 blocks.
  auto b = bilinear_form<S>(problem.product, problem.dg, 4);
  b.add(0, Operator::div, 0, Operator::value, problem.mesh, S(-1) + unit<S>())
      .add(1, Operator::value, 0, Operator::value, problem.mesh, material_rows<S, 2>(varying_scalar<S, 2>()));
  const Matrix<S> D = dense(b);
  ASSERT_EQ(D.rows(), problem.product.num_dofs());
  ASSERT_EQ(D.cols(), problem.dg.num_dofs());
  Eigen::SparseMatrix<S> csc;
  assemble(b, csc);
  EXPECT_LT(relative_difference(Matrix<S>(csc), D), tol);
  Eigen::SparseMatrix<S, Eigen::RowMajor> csr;
  assemble(b, csr);
  EXPECT_LT(relative_difference(Matrix<S>(csr), D), tol);
  std::vector<Eigen::SparseMatrix<S>> blocks;
  assemble(b, blocks);
  ASSERT_EQ(blocks.size(), 2u);
  for (int r = 0; r < 2; ++r)
    EXPECT_LT(relative_difference(Matrix<S>(blocks[static_cast<std::size_t>(r)]),
                                  Matrix<S>(D.middleRows(problem.product.offset(r), problem.product.size(r)))),
              tol);
}

TYPED_TEST(AssemblyStorage, MatrixAndRightSidesTogether) {
  using S = TypeParam;
  using T = Real<S>;
  const double tol = matrix_tolerance<S>();
  const Problem<S> problem;
  const Matrix<S> D = dense(problem.a);
  const Matrix<S> F = dense(problem.l);
  EXPECT_EQ(F.cols(), 2);
  Eigen::SparseMatrix<S> A;
  Matrix<S> B;
  assemble(problem.a, problem.l, A, B);
  EXPECT_LT(relative_difference(Matrix<S>(A), D), tol);
  EXPECT_LT(relative_difference(B, F), tol);
  // The right sides against kernels of reference.
  auto reference = linear_form<S>(problem.product, 4, 2);
  reference.add_cells(reference_load<S, 2>(0, Operator::value, varying_matrix<S, 2>(2, 1), 0))
      .add_cells(reference_load<S, 2>(1, Operator::value,
                                      [](const Eigen::Matrix<T, 2, 1>&) { return Matrix<S>::Constant(1, 1, unit<S>()); },
                                      1))
      .add_boundary(reference_load<S, 2>(0, Operator::value, varying_matrix<S, 2>(2, 1, 3), 1));
  EXPECT_LT(relative_difference(F, dense(reference)), tol);

  // Forms of different degrees go through two passes: x^5 y against DG1 needs the degree 6.
  auto l6 = linear_form<S>(problem.product, 6);
  l6.add(1, Operator::value, problem.mesh, [](PointsIn<T, 2> x, MatrixOut<S> f) {
    for (Index q = 0; q < x.cols(); ++q) f(0, q) = S(std::pow(x(0, q), T(5)) * x(1, q));
  });
  Matrix<S> A6;
  Matrix<S> B6;
  assemble(problem.a, l6, A6, B6);
  EXPECT_LT(relative_difference(A6, D), tol);
  EXPECT_LT(relative_difference(B6, dense(l6)), tol);

  // A linear form on another space, and right sides of the wrong size, throw before anything is written.
  const ProductSpace<T, 2> other({{&problem.p2, 2}, {&problem.dg, 1}}, Numbering::by_node);
  auto elsewhere = linear_form<S>(other, 4);
  Eigen::SparseMatrix<S> untouched;
  Matrix<S> b;
  EXPECT_TRUE(contains(error_of([&] { assemble(problem.a, elsewhere, untouched, b); }),
                       "the linear form is not on the test space of the bilinear form"));
  Matrix<S> wrong = Matrix<S>::Zero(3, 2);
  EXPECT_TRUE(contains(error_of([&] { assemble(problem.a, problem.l, untouched, wrong); }),
                       "the right sides is 3 x 2, and the forms need"));
  EXPECT_EQ(untouched.rows(), 0);
}

TYPED_TEST(AssemblyStorage, StorageErrors) {
  using S = TypeParam;
  const Problem<S> problem;
  const Index n = problem.product.num_dofs();
  Matrix<S> small = Matrix<S>::Zero(n - 1, n);
  EXPECT_TRUE(contains(error_of([&] { assemble(problem.a, small); }), "the matrix is"));
  Eigen::SparseMatrix<S> diagonal(n, n);
  diagonal.setIdentity();
  EXPECT_TRUE(contains(error_of([&] { assemble(problem.a, diagonal); }), "the sparse matrix has no entry ("));
  EXPECT_EQ(Matrix<S>(diagonal), Matrix<S>(Matrix<S>::Identity(n, n)));  // nothing added
  Eigen::SparseMatrix<S> wrong_size(n + 1, n);
  wrong_size.insert(0, 0) = S(1);
  EXPECT_TRUE(contains(error_of([&] { assemble(problem.a, wrong_size); }), "the sparse matrix is"));
  std::vector<Matrix<S>> three(3);
  EXPECT_TRUE(contains(error_of([&] { assemble(problem.a, three); }), "3 blocks are given, and the forms need 2 x 2"));
  std::vector<Matrix<S>> four(4);
  four[3] = Matrix<S>::Zero(2, 2);
  EXPECT_TRUE(contains(error_of([&] { assemble(problem.a, four); }), "block 3 (fields 1 and 1) is 2 x 2"));
  std::vector<Eigen::SparseMatrix<S>> sparse(4);
  sparse[1].resize(problem.product.size(0), problem.product.size(1));
  sparse[1].insert(0, 0) = S(1);
  EXPECT_TRUE(contains(error_of([&] { assemble(problem.a, sparse); }), "block 1 (fields 0 and 1) has no entry"));
  // A Map without an entry.
  Eigen::SparseMatrix<S, Eigen::RowMajor> csr(diagonal);
  EXPECT_TRUE(contains(error_of([&] {
                         assemble(problem.a, Eigen::Map<Eigen::SparseMatrix<S, Eigen::RowMajor>>(
                                                 n, n, csr.nonZeros(), csr.outerIndexPtr(), csr.innerIndexPtr(),
                                                 csr.valuePtr()));
                       }),
                       "the mapped matrix has no entry"));
}

TYPED_TEST(AssemblyStorage, ThreadsGiveTheSameResult) {
  using S = TypeParam;
  const Problem<S> problem(14);  // about 400 cells and 600 interior facets: several rounds
  Eigen::SparseMatrix<S> A1;
  Matrix<S> B1;
  assemble(problem.a, problem.l, A1, B1);
  for (const int threads : {2, 3, 0}) {
    AssemblyOptions options;
    options.threads = threads;
    Eigen::SparseMatrix<S> A;
    Matrix<S> B;
    assemble(problem.a, problem.l, A, B, options);
    ASSERT_EQ(A.nonZeros(), A1.nonZeros()) << threads;
    // The local matrices are added in the order of the cells whatever the number of threads: the same values.
    EXPECT_TRUE(std::equal(A.valuePtr(), A.valuePtr() + A.nonZeros(), A1.valuePtr())) << threads;
    EXPECT_EQ(B, B1) << threads;
    std::vector<Eigen::Triplet<S>> triplets;
    assemble(problem.a, triplets, options);
    Eigen::SparseMatrix<S> T1(A1.rows(), A1.cols());
    T1.setFromTriplets(triplets.begin(), triplets.end());
    EXPECT_LT(relative_difference(Matrix<S>(T1), Matrix<S>(A1)), matrix_tolerance<S>());
  }
  // An exception in a kernel reaches the caller.
  auto failing = bilinear_form<S>(problem.p2, problem.p2, 2);
  failing.add_cells([](const auto& c, MatrixOut<S>) {
    if (c.cell == 300) throw std::runtime_error("kernel failure");
  });
  AssemblyOptions options;
  options.threads = 3;
  Matrix<S> M;
  EXPECT_THROW(assemble(failing, M, options), std::runtime_error);
}

TYPED_TEST(AssemblyStorage, OperatorTermsMatchKernels) {
  using S = TypeParam;
  using T = Real<S>;
  const double tol = matrix_tolerance<S>();
  Mesh<T, 2> mesh = quad_grid<T>(2, 2, 2);
  bend(mesh);
  const FunctionSpace<T, 2> q2(mesh, Family::Lagrange, 2);
  const ProductSpace<T, 2> u({{&q2, 2}});
  // A complex number, a complex function, a complex matrix and a complex tensor, against the reference kernels.
  auto a = bilinear_form<S>(u, u, 4);
  a.add(0, Operator::grad, 0, Operator::grad, mesh, unit<S>())
      .add(0, Operator::value, 0, Operator::value, mesh, material_rows<S, 2>(varying_scalar<S, 2>()))
      .add(0, Operator::symmetric_gradient, 0, Operator::div, mesh,
           Matrix<S>(varying_matrix<S, 2>(3, 1)(Eigen::Matrix<T, 2, 1>(T(0.3), T(0.7)))))
      .add(0, Operator::grad, 0, Operator::grad, mesh, tensor(material_rows<S, 2>(varying_matrix<S, 2>(4, 4, 2))));
  auto b = bilinear_form<S>(u, u, 4);
  const Matrix<S> constant = varying_matrix<S, 2>(3, 1)(Eigen::Matrix<T, 2, 1>(T(0.3), T(0.7)));
  b.add_cells(reference_kernel<S, 2>(0, Operator::grad, 0, Operator::grad,
                                     [](const Eigen::Matrix<T, 2, 1>&) {
                                       return Matrix<S>(unit<S>() * Matrix<S>::Identity(4, 4));
                                     }))
      .add_cells(reference_kernel<S, 2>(0, Operator::value, 0, Operator::value,
                                        [](const Eigen::Matrix<T, 2, 1>& x) {
                                          return Matrix<S>(varying_scalar<S, 2>()(x)(0, 0) * Matrix<S>::Identity(2, 2));
                                        }))
      .add_cells(reference_kernel<S, 2>(0, Operator::symmetric_gradient, 0, Operator::div,
                                        [constant](const Eigen::Matrix<T, 2, 1>&) { return constant; }))
      .add_cells(reference_kernel<S, 2>(0, Operator::grad, 0, Operator::grad, varying_matrix<S, 2>(4, 4, 2)));
  EXPECT_LT(relative_difference(dense(a), dense(b)), tol);
  // A complex datum in a linear form.
  auto l = linear_form<S>(u, 4);
  l.add(0, Operator::grad, mesh, material_rows<S, 2>(varying_matrix<S, 2>(4, 1)));
  auto r = linear_form<S>(u, 4);
  r.add_cells(reference_load<S, 2>(0, Operator::grad, varying_matrix<S, 2>(4, 1)));
  EXPECT_LT(relative_difference(dense(l), dense(r)), tol);
}

}  // namespace
}  // namespace fe::test
