// Tests of systems (module 5, phase 6): the structure of System, a multiplier on the boundary against the same problem
// with Dirichlet constraints for every storage, the mixed Poisson problem as a product and as a system, constraints on
// a system against module 4, threads, the pairing of the linear forms, and the errors.

#include <gtest/gtest.h>

#include <Eigen/LU>

#include <algorithm>
#include <complex>
#include <string>
#include <type_traits>
#include <vector>

#include "fe/assembly/system.hpp"
#include "fe/mesh/operations.hpp"
#include "assembly_problem.hpp"

namespace fe::test {
namespace {

using AllScalars = ::testing::Types<float, double, std::complex<float>, std::complex<double>>;

template <class S>
class AssemblySystem : public ::testing::Test {};
TYPED_TEST_SUITE(AssemblySystem, AllScalars);

template <class T>
class AssemblySystemReal : public ::testing::Test {};
TYPED_TEST_SUITE(AssemblySystemReal, Scalars);

/// Tolerance of a solution of a small system: 2e-3 in float, 1e-9 in double.
template <class S>
double solution_tolerance() {
  return std::is_same_v<Real<S>, float> ? 2e-3 : 1e-9;
}

/// -div(k grad u) = f on [0, 3] x [0, 2] with u = g on the boundary, u = x^2 + 2 y^2 + x y in P2, written with a
/// multiplier in P2 on the boundary: member 0 is V, member 1 is M. k is complex for complex scalars.
template <class S>
struct Multiplier {
  using T = Real<S>;
  Mesh<T, 2> mesh;
  DerivedMesh<T, 1, 2> gamma;
  FunctionSpace<T, 2> V;
  FunctionSpace<T, 1, 2> M;
  System<T, 2> system;
  BilinearForm<S, FunctionSpace<T, 2>, FunctionSpace<T, 2>> a;
  BilinearForm<S, FunctionSpace<T, 1, 2>, FunctionSpace<T, 2>> b;   // rows in M, columns in V
  BilinearForm<S, FunctionSpace<T, 2>, FunctionSpace<T, 1, 2>> bt;  // rows in V, columns in M
  LinearForm<S, FunctionSpace<T, 2>> f;
  LinearForm<S, FunctionSpace<T, 1, 2>> g;

  static T exact(T x, T y) { return x * x + 2 * y * y + x * y; }
  static void values(PointsIn<T, 2> x, MatrixOut<S> v) {
    for (Index q = 0; q < x.cols(); ++q) v(0, q) = S(exact(x(0, q), x(1, q)));
  }
  static S k() { return S(1) + unit<S>(); }

  Multiplier()
      : mesh(shuffled(triangle_grid<T>(3, 2, 2))),
        gamma(boundary(mesh)),
        V(mesh, Family::Lagrange, 2),
        M(gamma.mesh, Family::Lagrange, 2),
        a(V, V, 4),
        b(M, V, 4),
        bt(V, M, 4),
        f(V, 4),
        g(M, 4) {
    system.add(V);
    system.add(M);
    a.add(Operator::grad, Operator::grad, mesh, k());
    b.add(Operator::value, Operator::value, gamma);
    bt.add(Operator::value, Operator::value, gamma);
    f.add(Operator::value, mesh, S(-6) * k());
    g.add(Operator::value, gamma, &values);
  }

  Vector<S> interpolant() const {
    const Vector<T> x = interpolate(V, [](PointsIn<T, 2> p, MatrixOut<T> v) {
      for (Index q = 0; q < p.cols(); ++q) v(0, q) = exact(p(0, q), p(1, q));
    });
    return x.template cast<S>();
  }
};

/// The dense matrix of blocks placed at the first unknowns of the blocks.
template <class S>
Matrix<S> joined(const std::vector<Matrix<S>>& blocks, const std::vector<Index>& starts) {
  const std::size_t n = starts.size() - 1;
  Matrix<S> out = Matrix<S>::Zero(starts.back(), starts.back());
  for (std::size_t r = 0; r < n; ++r)
    for (std::size_t s = 0; s < n; ++s) {
      const Matrix<S>& block = blocks[r * n + s];
      EXPECT_EQ(block.rows(), starts[r + 1] - starts[r]);
      EXPECT_EQ(block.cols(), starts[s + 1] - starts[s]);
      out.block(starts[r], starts[s], block.rows(), block.cols()) = block;
    }
  return out;
}

/// The number of stored entries of a sparse matrix in rows and columns from `first` on.
template <class Sparse>
Index entries_after(const Sparse& A, Index first) {
  Index count = 0;
  for (Index o = 0; o < A.outerSize(); ++o)
    for (typename Sparse::InnerIterator it(A, o); it; ++it) count += it.row() >= first && it.col() >= first ? 1 : 0;
  return count;
}

TYPED_TEST(AssemblySystemReal, Structure) {
  using T = TypeParam;
  const Mesh<T, 2> mesh = triangle_grid<T>(2, 2, 1);
  const DerivedMesh<T, 1, 2> gamma = boundary(mesh);
  const FunctionSpace<T, 2> V(mesh, Family::Lagrange, 2);
  const FunctionSpace<T, 2> P(mesh, Family::Lagrange, 1);
  const ProductSpace<T, 2> product({{&V, 2}, {&P, 1}});
  const FunctionSpace<T, 1, 2> M(gamma.mesh, Family::Lagrange, 1);
  System<T, 2> system;
  EXPECT_EQ(system.num_members(), 0);
  EXPECT_EQ(system.num_dofs(), 0);
  EXPECT_EQ(system.num_blocks(), 0);
  EXPECT_EQ(system.add(product), 0);
  EXPECT_EQ(system.add(M), 1);
  EXPECT_EQ(system.add(V), 2);  // the space of a field of a product is another object
  EXPECT_EQ(system.num_members(), 3);
  EXPECT_EQ(system.offset(0), 0);
  EXPECT_EQ(system.offset(1), product.num_dofs());
  EXPECT_EQ(system.offset(2), product.num_dofs() + M.num_dofs());
  EXPECT_EQ(system.size(0), product.num_dofs());
  EXPECT_EQ(system.size(1), M.num_dofs());
  EXPECT_EQ(system.size(2), V.num_dofs());
  EXPECT_EQ(system.num_dofs(), product.num_dofs() + M.num_dofs() + V.num_dofs());
  EXPECT_EQ(system.num_blocks(), 4);
  EXPECT_EQ(system.first_block(0), 0);
  EXPECT_EQ(system.first_block(1), 2);
  EXPECT_EQ(system.first_block(2), 3);

  std::string message = error_of([&] { system.add(product); });
  EXPECT_TRUE(contains(message, "System::add: the space is already member 0 of the system")) << message;
  message = error_of([&] { system.add(V); });
  EXPECT_TRUE(contains(message, "already member 2")) << message;
  message = error_of([&] { (void)system.offset(3); });
  EXPECT_TRUE(contains(message, "System::offset: member 3 out of range (3 members)")) << message;
  message = error_of([&] { (void)system.size(-1); });
  EXPECT_TRUE(contains(message, "System::size: member -1 out of range")) << message;
  message = error_of([&] { (void)system.first_block(5); });
  EXPECT_TRUE(contains(message, "System::first_block")) << message;
  EXPECT_EQ(system.num_members(), 3);  // nothing added by the failed calls

  const System<T, 2> moved(std::move(system));
  EXPECT_EQ(moved.num_members(), 3);
  EXPECT_EQ(moved.offset(2), product.num_dofs() + M.num_dofs());

  // Blocks: one per field of every member, here 4 x 4, at the first unknowns of the fields.
  auto m = bilinear_form<T>(product, product, 2);
  m.add(0, Operator::value, 0, Operator::value, mesh).add(1, Operator::value, 1, Operator::grad, mesh,
                                                          Matrix<T>::Constant(1, 2, T(1)));
  auto mv = bilinear_form<T>(product, V, 2);
  mv.add(1, Operator::grad, 0, Operator::grad, mesh);
  auto mm = bilinear_form<T>(M, M, 2);
  mm.add(Operator::value, Operator::value, gamma.mesh);
  std::vector<Matrix<T>> blocks;
  Matrix<T> A, B;
  assemble(moved, {m, mv, mm}, {}, blocks, B);
  assemble(moved, {m, mv, mm}, {}, A, B);
  ASSERT_EQ(blocks.size(), 16u);
  const Index n = product.num_dofs();
  const std::vector<Index> starts = {0, product.offset(1), n, n + M.num_dofs(), moved.num_dofs()};
  EXPECT_LT(relative_difference(joined(blocks, starts), A), matrix_tolerance<T>());
  EXPECT_LT(relative_difference(Matrix<T>(A.topLeftCorner(n, n)), dense(m)), matrix_tolerance<T>());
  EXPECT_LT(relative_difference(Matrix<T>(A.topRightCorner(n, V.num_dofs())), dense(mv)), matrix_tolerance<T>());
  EXPECT_GT(double(blocks[1 * 4 + 1].cwiseAbs().maxCoeff()), 0.0);
  EXPECT_GT(double(blocks[1 * 4 + 3].cwiseAbs().maxCoeff()), 0.0);
  EXPECT_EQ(double(blocks[0 * 4 + 1].cwiseAbs().maxCoeff()), 0.0);
}

TYPED_TEST(AssemblySystem, MultiplierMatchesDirichlet) {
  using S = TypeParam;
  const Multiplier<S> p;
  const Index nV = p.V.num_dofs();
  const Index n = p.system.num_dofs();
  const double tolerance = matrix_tolerance<S>();
  Matrix<S> A, B;
  assemble(p.system, {p.a, p.b, p.bt}, {p.f, p.g}, A, B);
  ASSERT_EQ(A.rows(), n);
  ASSERT_EQ(A.cols(), n);
  ASSERT_EQ(B.rows(), n);
  ASSERT_EQ(B.cols(), 1);
  // Each block is its form assembled alone, and the pair without a form is zero.
  EXPECT_LT(relative_difference(Matrix<S>(A.topLeftCorner(nV, nV)), dense(p.a)), tolerance);
  EXPECT_LT(relative_difference(Matrix<S>(A.bottomLeftCorner(n - nV, nV)), dense(p.b)), tolerance);
  EXPECT_LT(relative_difference(Matrix<S>(A.topRightCorner(nV, n - nV)), dense(p.bt)), tolerance);
  EXPECT_EQ(double(A.bottomRightCorner(n - nV, n - nV).cwiseAbs().maxCoeff()), 0.0);
  EXPECT_LT(relative_difference(Matrix<S>(B.topRows(nV)), dense(p.f)), tolerance);
  EXPECT_LT(relative_difference(Matrix<S>(B.bottomRows(n - nV)), dense(p.g)), tolerance);

  // The solution with the multiplier, with Dirichlet constraints, and the interpolant of u: P2 holds u.
  const Vector<S> x = A.fullPivLu().solve(B).col(0);
  AffineConstraints<S> c(nV);
  constrain_trace(c, p.V, &Multiplier<S>::values);
  c.close();
  Matrix<S> Ad, Bd;
  assemble(p.a, p.f, c, ConstraintMethod::elimination, Ad, Bd);
  const Vector<S> xd = Ad.fullPivLu().solve(Bd).col(0);
  const Vector<S> u = p.interpolant();
  EXPECT_LT(double((x.head(nV) - xd).cwiseAbs().maxCoeff()), solution_tolerance<S>());
  EXPECT_LT(double((xd - u).cwiseAbs().maxCoeff()), solution_tolerance<S>());

  // Every storage gives the same system.
  Eigen::SparseMatrix<S> csc;
  Matrix<S> B1;
  assemble(p.system, {p.a, p.b, p.bt}, {p.f, p.g}, csc, B1);
  EXPECT_LT(relative_difference(Matrix<S>(csc), A), tolerance);
  EXPECT_EQ(entries_after(csc, nV), 0);  // no pattern in the block of the multipliers
  EXPECT_LT(relative_difference(B1, B), tolerance);
  Eigen::SparseMatrix<S, Eigen::RowMajor> csr;
  Matrix<S> B2;
  assemble(p.system, {p.a, p.b, p.bt}, {p.f, p.g}, csr, B2);
  EXPECT_LT(relative_difference(Matrix<S>(csr), A), tolerance);
  EXPECT_EQ(entries_after(csr, nV), 0);
  std::vector<Eigen::Triplet<S>> triplets;
  Matrix<S> B3;
  assemble(p.system, {p.a, p.b, p.bt}, {p.f, p.g}, triplets, B3);
  Eigen::SparseMatrix<S> from(n, n);
  from.setFromTriplets(triplets.begin(), triplets.end());
  EXPECT_LT(relative_difference(Matrix<S>(from), A), tolerance);
  std::vector<Matrix<S>> blocks;
  Matrix<S> B4;
  assemble(p.system, {p.a, p.b, p.bt}, {p.f, p.g}, blocks, B4);
  ASSERT_EQ(blocks.size(), 4u);
  EXPECT_LT(relative_difference(joined(blocks, {0, nV, n}), A), tolerance);
  std::vector<Eigen::SparseMatrix<S>> sparse_blocks;
  Matrix<S> B5;
  assemble(p.system, {p.a, p.b, p.bt}, {p.f, p.g}, sparse_blocks, B5);
  ASSERT_EQ(sparse_blocks.size(), 4u);
  std::vector<Matrix<S>> dense_blocks;
  for (const auto& block : sparse_blocks) dense_blocks.emplace_back(block);
  EXPECT_LT(relative_difference(joined(dense_blocks, {0, nV, n}), A), tolerance);
  EXPECT_EQ(sparse_blocks[3].nonZeros(), 0);
  EXPECT_EQ(sparse_blocks[3].rows(), n - nV);
  // A filled sparse matrix is refilled: twice the system.
  assemble(p.system, {p.a, p.b, p.bt}, {p.f, p.g}, csc, B1);
  EXPECT_LT(relative_difference(Matrix<S>(csc), Matrix<S>(S(2) * A)), tolerance);
  EXPECT_LT(relative_difference(B1, Matrix<S>(S(2) * B)), tolerance);
}

TYPED_TEST(AssemblySystemReal, MixedPoisson) {
  using T = TypeParam;
  // sigma = -grad u and div sigma = f, with u = 1 + 2 x - 3 y on a shuffled triangle mesh, in RT1 x DG1: sigma is
  // constant and u linear, so both are exact. The data u_D enters through the normal component on the boundary.
  const Mesh<T, 2> mesh = shuffled(triangle_grid<T>(2, 2, 1));
  const DerivedMesh<T, 1, 2> gamma = boundary(mesh);
  const FunctionSpace<T, 2> rt(mesh, Family::RT, 1);
  SpaceOptions piola;
  piola.l2_piola = true;
  const FunctionSpace<T, 2> dg(mesh, Family::DG, 1, piola);
  const ProductSpace<T, 2> mixed({{&rt}, {&dg}});
  const auto u = [](T x, T y) { return T(1) + 2 * x - 3 * y; };
  const auto minus_u = [&u](PointsIn<T, 2> x, MatrixOut<T> v) {
    for (Index q = 0; q < x.cols(); ++q) v(0, q) = -u(x(0, q), x(1, q));
  };
  auto a = bilinear_form<T>(mixed, mixed, 3);
  a.add(0, Operator::value, 0, Operator::value, mesh)
      .add(0, Operator::div, 1, Operator::value, mesh, T(-1))
      .add(1, Operator::value, 0, Operator::div, mesh);
  auto l = linear_form<T>(mixed, 3);
  l.add(0, Operator::normal_component, gamma, minus_u);
  Eigen::SparseMatrix<T> A;
  Matrix<T> B;
  assemble(a, l, A, B);
  const Matrix<T> dense_a(A);
  const Vector<T> x = dense_a.fullPivLu().solve(B).col(0);
  const Vector<T> sigma = interpolate(rt, [](PointsIn<T, 2> p, MatrixOut<T> v) {
    v.row(0).setConstant(T(-2));
    v.row(1).setConstant(T(3));
    (void)p;
  });
  const Vector<T> exact_u = interpolate(dg, [&u](PointsIn<T, 2> p, MatrixOut<T> v) {
    for (Index q = 0; q < p.cols(); ++q) v(0, q) = u(p(0, q), p(1, q));
  });
  const Index n = rt.num_dofs();
  EXPECT_LT(double((x.head(n) - sigma).cwiseAbs().maxCoeff()), solution_tolerance<T>());
  EXPECT_LT(double((x.tail(dg.num_dofs()) - exact_u).cwiseAbs().maxCoeff()), solution_tolerance<T>());

  // The boundary term against a kernel on the boundary facets.
  auto k = linear_form<T>(mixed, 3);
  k.add_boundary(reference_load<T, 2>(0, Operator::normal_component, [&u](const Eigen::Matrix<T, 2, 1>& p) {
    return Matrix<T>::Constant(1, 1, -u(p(0), p(1)));
  }));
  EXPECT_LT(relative_difference(B, dense(k)), matrix_tolerance<T>());

  // The same problem as a system of two members: the same matrix and right sides.
  System<T, 2> system;
  system.add(rt);
  system.add(dg);
  auto a00 = bilinear_form<T>(rt, rt, 3);
  a00.add(Operator::value, Operator::value, mesh);
  auto a01 = bilinear_form<T>(rt, dg, 3);
  a01.add(Operator::div, Operator::value, mesh, T(-1));
  auto a10 = bilinear_form<T>(dg, rt, 3);
  a10.add(Operator::value, Operator::div, mesh);
  auto l0 = linear_form<T>(rt, 3);
  l0.add(Operator::normal_component, gamma, minus_u);
  Eigen::SparseMatrix<T> As;
  Matrix<T> Bs;
  assemble(system, {a00, a01, a10}, {l0}, As, Bs);
  EXPECT_LT(relative_difference(Matrix<T>(As), dense_a), matrix_tolerance<T>());
  EXPECT_LT(relative_difference(Bs, B), matrix_tolerance<T>());
  // The pattern of the product holds the block of u and v of each cell (3 x 3 DOFs of DG1), where the system has no
  // form.
  EXPECT_EQ(A.nonZeros() - As.nonZeros(), 9 * mesh.num_cells());
}

TYPED_TEST(AssemblySystem, ConstraintsMatchModule4) {
  using S = TypeParam;
  const Multiplier<S> p;
  const Index nV = p.V.num_dofs();
  const Index n = p.system.num_dofs();
  const Index first = p.system.offset(1);
  // The data on part of the boundary of V, a multiplier tied to another one and to a DOF of V, and a multiplier set.
  AffineConstraints<S> c(n);
  constrain_trace(c, p.V, &Multiplier<S>::values);
  c.constrain(first + 2, {{first + 5, unit<S>()}, {nV / 2, S(Real<S>(0.5))}}, S(Real<S>(0.25)));
  c.constrain(first, S(Real<S>(0.75)));
  c.close();
  Matrix<S> A, B;
  assemble(p.system, {p.a, p.b, p.bt}, {p.f, p.g}, A, B);
  for (const ConstraintMethod method : {ConstraintMethod::reduction, ConstraintMethod::elimination}) {
    Matrix<S> RA, RB;
    if (method == ConstraintMethod::reduction) {
      RA = reduce(c, A);
      RB = reduce_rhs(c, A, B);
    } else {
      RA = A;
      RB = B;
      eliminate(c, RA, RB);
    }
    Matrix<S> Ad, Bd;
    assemble(p.system, {p.a, p.b, p.bt}, {p.f, p.g}, c, method, Ad, Bd);
    EXPECT_LT(relative_difference(Ad, RA), matrix_tolerance<S>()) << int(method);
    EXPECT_LT(relative_difference(Bd, RB), matrix_tolerance<S>()) << int(method);
    Eigen::SparseMatrix<S> As;
    Matrix<S> Bs;
    assemble(p.system, {p.a, p.b, p.bt}, {p.f, p.g}, c, method, As, Bs);
    EXPECT_LT(relative_difference(Matrix<S>(As), RA), matrix_tolerance<S>()) << int(method);
    EXPECT_LT(relative_difference(Bs, RB), matrix_tolerance<S>()) << int(method);
    std::vector<Matrix<S>> blocks;
    Matrix<S> Bb;
    assemble(p.system, {p.a, p.b, p.bt}, {p.f, p.g}, c, method, blocks, Bb);
    ASSERT_EQ(blocks.size(), 4u);
    const Index split = method == ConstraintMethod::reduction ? Index(std::lower_bound(c.free_dofs().begin(),
                                                                                       c.free_dofs().end(), first) -
                                                                      c.free_dofs().begin())
                                                              : first;
    EXPECT_LT(relative_difference(joined(blocks, {0, split, RA.rows()}), RA), matrix_tolerance<S>()) << int(method);
  }
}

TYPED_TEST(AssemblySystem, ThreadsPairingAndSums) {
  using S = TypeParam;
  using T = Real<S>;
  const Multiplier<S> p;
  const Index nV = p.V.num_dofs();
  const Index n = p.system.num_dofs();
  Eigen::SparseMatrix<S> one, three;
  Matrix<S> b1, b3;
  assemble(p.system, {p.a, p.b, p.bt}, {p.f, p.g}, one, b1);
  AssemblyOptions options;
  options.threads = 3;
  assemble(p.system, {p.a, p.b, p.bt}, {p.f, p.g}, three, b3, options);
  EXPECT_EQ(Matrix<S>(one), Matrix<S>(three));
  EXPECT_EQ(b1, b3);
  // A linear form of another degree is not assembled with the bilinear form on its space, and keeps its rule.
  auto f7 = linear_form<S>(p.V, 7);
  f7.add(Operator::value, p.mesh, material_rows<S, 2>(varying_scalar<S, 2>(4)));
  Eigen::SparseMatrix<S> alone;
  Matrix<S> b7;
  assemble(p.system, {p.a, p.b, p.bt}, {f7, p.g}, alone, b7);
  EXPECT_LT(relative_difference(Matrix<S>(alone), Matrix<S>(one)), matrix_tolerance<S>());
  EXPECT_LT(relative_difference(Matrix<S>(b7.topRows(nV)), dense(f7)), matrix_tolerance<S>());
  EXPECT_LT(relative_difference(Matrix<S>(b7.bottomRows(n - nV)), Matrix<S>(b1.bottomRows(n - nV))),
            matrix_tolerance<S>());
  // A linear form goes with a bilinear form whose test and trial spaces are both its space, wherever it is listed.
  Eigen::SparseMatrix<S> reordered;
  Matrix<S> br;
  assemble(p.system, {p.bt, p.b, p.a}, {p.f, p.g}, reordered, br);
  EXPECT_LT(relative_difference(Matrix<S>(reordered), Matrix<S>(one)), matrix_tolerance<S>());
  EXPECT_LT(relative_difference(br, b1), matrix_tolerance<S>());
  // The forms in another order, a form listed twice, and no linear form: B has no column.
  Matrix<S> A2, B2;
  assemble(p.system, {p.bt, p.a, p.b, p.a}, {}, A2, B2);
  Matrix<S> expected(one);
  expected.topLeftCorner(nV, nV) += dense(p.a);
  EXPECT_LT(relative_difference(A2, expected), matrix_tolerance<S>());
  EXPECT_EQ(B2.rows(), n);
  EXPECT_EQ(B2.cols(), 0);
  // Linear forms of two columns, one on each member.
  auto f2 = linear_form<S>(p.V, 4, 2);
  f2.add(Operator::value, p.mesh, S(1), {}, 1);
  auto g2 = linear_form<S>(p.M, 4, 2);
  g2.add(Operator::value, p.gamma, S(T(2)));
  Matrix<S> A3, B3;
  assemble(p.system, {p.a}, {f2, g2}, A3, B3);
  EXPECT_EQ(B3.cols(), 2);
  EXPECT_LT(relative_difference(Matrix<S>(B3.topRows(nV)), dense(f2)), matrix_tolerance<S>());
  EXPECT_LT(relative_difference(Matrix<S>(B3.bottomRows(n - nV)), dense(g2)), matrix_tolerance<S>());
  EXPECT_EQ(double(A3.rightCols(n - nV).cwiseAbs().maxCoeff()), 0.0);
}

TYPED_TEST(AssemblySystemReal, Errors) {
  using T = TypeParam;
  const Multiplier<T> p;
  const Index nV = p.V.num_dofs();
  const Index n = p.system.num_dofs();
  const FunctionSpace<T, 2> P(p.mesh, Family::Lagrange, 1);
  auto c = bilinear_form<T>(P, P, 2);
  c.add(Operator::grad, Operator::grad, p.mesh);
  auto d = bilinear_form<T>(p.V, P, 2);
  d.add(Operator::value, Operator::value, p.mesh);
  auto h = linear_form<T>(P, 2);
  h.add(Operator::value, p.mesh, T(1));
  Eigen::SparseMatrix<T> A;
  Matrix<T> B;
  std::string message = error_of([&] { assemble(p.system, {p.a, c}, {p.f}, A, B); });
  EXPECT_TRUE(contains(message, "assemble: the test space of form 1 is not a member of the system")) << message;
  message = error_of([&] { assemble(p.system, {d}, {p.f}, A, B); });
  EXPECT_TRUE(contains(message, "the trial space of form 0 is not a member of the system")) << message;
  message = error_of([&] { assemble(p.system, {p.a}, {p.f, h}, A, B); });
  EXPECT_TRUE(contains(message, "the space of linear form 1 is not a member of the system")) << message;
  auto g2 = linear_form<T>(p.M, 4, 2);
  g2.add(Operator::value, p.gamma, T(1));
  message = error_of([&] { assemble(p.system, {p.a}, {p.f, g2}, A, B); });
  EXPECT_TRUE(contains(message, "linear form 1 has 2 columns, and linear form 0 has 1")) << message;
  AssemblyOptions options;
  options.threads = -1;
  message = error_of([&] { assemble(p.system, {p.a}, {p.f}, A, B, options); });
  EXPECT_TRUE(contains(message, "the number of threads is negative")) << message;
  EXPECT_EQ(A.rows(), 0);  // nothing written by the failed calls
  EXPECT_EQ(B.size(), 0);
  // Right sides of the wrong size: the matrix does not get its pattern.
  B = Matrix<T>::Zero(3, 1);
  message = error_of([&] { assemble(p.system, {p.a, p.b, p.bt}, {p.f, p.g}, A, B); });
  EXPECT_TRUE(contains(message, "the right sides is 3 x 1, and the forms need " + std::to_string(n) + " x 1"))
      << message;
  EXPECT_EQ(A.rows(), 0);
  // Constraints of another size.
  AffineConstraints<T> constraints(nV);
  constraints.close();
  B.resize(0, 0);
  message = error_of(
      [&] { assemble(p.system, {p.a}, {p.f}, constraints, ConstraintMethod::reduction, A, B); });
  EXPECT_TRUE(contains(message, "the constraints have " + std::to_string(nV) + " unknowns, and the system has " +
                                    std::to_string(n)))
      << message;
  AffineConstraints<T> open(n);
  message = error_of([&] { assemble(p.system, {p.a}, {p.f}, open, ConstraintMethod::reduction, A, B); });
  EXPECT_FALSE(message.empty());
  EXPECT_EQ(A.rows(), 0);
}

}  // namespace
}  // namespace fe::test
