// Tests of the assembly of operators into H-matrices and hierarchical blocks, against their dense matrices: every kind
// of kernel, product and field, on meshes of high order too, in 2D and 3D, with several interfaces; the entries of any
// rows and columns; the low-rank blocks from single rows and columns; the leaf size of the user; the blocks where the
// kernels are negligible; the sums into filled matrices; the generators of blocks; the threads, the memory, the
// solution of a problem by GMRES, and the errors.

#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "bem_test_helpers.hpp"
#include "fe/bem/acoustic_formulation.hpp"
#include "fe/bem/assemble.hpp"
#include "fe/bem/loop_star.hpp"
#include "fe/linalg/gmres.hpp"
#include "fe/reference/warning.hpp"

namespace fe {
namespace {

using C = std::complex<double>;
constexpr auto val = Operator::value;

template <class T, int D>
BemModel<T, D> between(const Mesh<T, D - 1, D>& mesh, std::complex<T> k) {
  using S = std::complex<T>;
  const S c = T(2 * test::pi) / k;
  return BemModel<T, D>({Medium<S>::acoustic(0, 1, c, S(1)), Medium<S>::acoustic(1, 1, c, S(1))}, {{&mesh, 1, 0}});
}
template <class T, int D>
BemModel<T, D, Medium<T>> plain(const Mesh<T, D - 1, D>& mesh) {
  return BemModel<T, D, Medium<T>>({Medium<T>::other(0), Medium<T>::other(1)}, {{&mesh, 1, 0}});
}

/// `count` unit spheres in a row, 3 apart, in one mesh: many distant blocks with few cells.
template <class T>
Mesh<T, 2, 3> row_of_spheres(int count, int level, int order) {
  std::vector<std::array<Eigen::Vector3d, 3>> flat;
  for (int s = 0; s < count; ++s)
    for (std::array<Eigen::Vector3d, 3> triangle : test::sphere_triangles(level)) {
      for (Eigen::Vector3d& x : triangle) x(0) += 3 * s;
      flat.push_back(triangle);
    }
  return test::triangle_mesh<T>(flat, order, [](const Eigen::Vector3d& x) -> Eigen::Vector3d {
    const Eigen::Vector3d centre(3 * std::round(x(0) / 3), 0, 0);
    return centre + (x - centre).normalized();
  });
}

/// Small clusters, for meshes of a few hundred cells, on 8 threads.
MatrixOptions fine(double tolerance = 1e-4, int leaf_size = 12) {
  MatrixOptions options;
  options.threads = 8;
  options.hierarchical.tolerance = tolerance;
  options.clusters.leaf_size = leaf_size;
  return options;
}

template <class S>
Matrix<S> entries(const HMatrix<S>& A) {
  Matrix<S> m(A.rows(), A.cols());
  A.multiply(S(1), Matrix<S>::Identity(A.cols(), A.cols()), S(0), m, 8);
  return m;
}
template <class S>
int low_rank_blocks(const HMatrix<S>& A) {
  int count = 0;
  for (const auto* leaf : detail::HAccess<S>::leaves(A))
    count += leaf->kind == detail::HKind::low_rank && !leaf->zero();
  return count;
}
template <class S>
double distance_to(const Matrix<S>& a, const Matrix<S>& b) {
  return double((a - b).norm()) / double(b.norm());
}

/// The largest relative error of a low-rank block, in its own norm: the error of the whole matrix hides that of a few
/// blocks.
template <class S>
double worst_block(const HMatrix<S>& A, const Matrix<S>& exact) {
  const Matrix<S> difference = entries(A) - exact;
  const auto& rows = detail::ClusterAccess::order(*detail::HAccess<S>::rows(A));
  const auto& cols = detail::ClusterAccess::order(*detail::HAccess<S>::cols(A));
  double worst = 0;
  for (const auto* leaf : detail::HAccess<S>::leaves(A)) {
    if (leaf->kind != detail::HKind::low_rank || leaf->zero()) continue;
    const IndexVector i = rows.segment(leaf->i, leaf->m), j = cols.segment(leaf->j, leaf->n);
    worst = std::max(worst, double(Matrix<S>(difference(i, j)).norm()) / double(Matrix<S>(exact(i, j)).norm()));
  }
  return worst;
}

/// Assembles an operator into an H-matrix and compares it to its dense matrix, which is returned.
template <class S, class Model>
Matrix<S> check(const std::string& name, const BoundaryOperator<S, Model>& op, const MatrixOptions& options = fine(),
                int distant = 5) {
  Matrix<S> reference;
  assemble(op, reference, options);
  HMatrix<S> H;
  assemble(op, H, options);
  const double error = distance_to(entries(H), reference), worst = worst_block(H, reference);
  std::printf("%-46s %5d x %5d: %3.0f %% of the memory, %4d low-rank blocks, error %.1e for %.0e, %.1e in a block\n",
              name.c_str(), int(op.rows()), int(op.cols()), 100 * H.compression(), low_rank_blocks(H), error,
              options.hierarchical.tolerance, worst);
  EXPECT_LT(error, options.hierarchical.tolerance) << name;
  if (options.hierarchical.method != LowRank::aca)  // its criterion is an estimate
    EXPECT_LT(worst, 1.5 * options.hierarchical.tolerance) << name;
  EXPECT_GE(low_rank_blocks(H), distant) << name;
  if (distant > 0) EXPECT_LT(H.compression(), 1) << name;
  return reference;
}

TEST(BemHMatrix, ScalarOperators) {
  const auto run = [](const std::string& where, const Mesh<double, 2, 3>& mesh, int order,
                      const MatrixOptions& options) {
    const FunctionSpace<double, 2, 3> trace(mesh, Family::Lagrange, order), flux(mesh, Family::DG, order - 1);
    const auto waves = between<double, 3>(mesh, 3);
    const auto laplacian = plain<double, 3>(mesh);
    auto V = boundary_operator<C>(waves, {{&flux}});
    V.add(0, val, 0, val, Side::outside, helmholtz());
    check<C>(where + "single layer", V, options);
    auto K = boundary_operator<C>(waves, {{&trace}}, {{&trace}});
    K.add(0, val, 0, val, Side::outside, helmholtz(KernelPart::normal_y)).add_local(0, val, 0, val, C(0.5));
    check<C>(where + "double layer + 1/2", K, options, 2);
    auto mixed = boundary_operator<double>(laplacian, {{&flux}}, {{&trace}});
    mixed.add(0, val, 0, val, Side::inside, laplace(KernelPart::normal_x));
    check<double>(where + "adjoint double layer, P" + std::to_string(order - 1) + " x P" + std::to_string(order), mixed,
                  options);
    // The functions cancel most of the kernel far away: each block still has the accuracy asked for.
    auto W = boundary_operator<C>(waves, {{&trace}});
    W.add(0, Operator::curlS, 0, Operator::curlS, Side::outside, helmholtz())
        .add(0, val, 0, val, Side::outside, helmholtz(KernelPart::normals), C(-9));
    check<C>(where + "hypersingular", W, options, options.hierarchical.tolerance < 1e-5 ? 0 : 1);
  };
  const auto spheres = row_of_spheres<double>(8, 1, 2);
  run("8 spheres, ", spheres, 1, fine());
  run("the same, tolerance 1e-6, leaves of 40, ", spheres, 1, fine(1e-6, 40));
  run("4 spheres of 32 triangles of order 3, ", row_of_spheres<double>(4, 1, 3), 2, fine(1e-4, 8));
  // Quadrangles, and an admissibility that accepts blocks of close cells.
  const auto cube = test::quadrangle_cube<double>(6, 4, true);
  const FunctionSpace<double, 2, 3> q0(cube, Family::DG, 0);
  const auto waves = between<double, 3>(cube, 3);
  auto K = boundary_operator<C>(waves, {{&q0}});
  K.add(0, val, 0, val, Side::outside, helmholtz(KernelPart::normal_y));
  MatrixOptions close = fine(1e-3, 16);
  check<C>("216 quadrangles of order 4, double layer", K, close, 0);
  close.hierarchical.eta = 10;
  check<C>("the same, eta 10", K, close);
}

TEST(BemHMatrix, VectorOperators) {
  const auto mesh = row_of_spheres<double>(7, 1, 3);
  const FunctionSpace<double, 2, 3> rt(mesh, Family::RT, 0), p1(mesh, Family::Lagrange, 1);
  const auto waves = between<double, 3>(mesh, 3);
  // The operators T and K of electromagnetism, then T on the loops and stars, where the loops see div = 0.
  auto T = boundary_operator<C>(waves, {{&rt}});
  T.add(0, val, 0, val, Side::outside, helmholtz(), C(0, 3))
      .add(0, Operator::div, 0, Operator::div, Side::outside, helmholtz(), C(0, -1.0 / 3));
  check<C>("T, RT_0", T);
  auto K = boundary_operator<C>(waves, {{&rt}});
  K.add(0, val, 0, val, Side::outside, helmholtz(KernelPart::gradient_x), C(1), Product::cross);
  check<C>("K, RT_0", K);
  const LoopStar<double> basis = loop_star(rt);
  auto L = boundary_operator<C>(waves, {{&rt, 1, &basis.loops}, {&rt, 1, &basis.stars}});
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 2; ++j) {
      L.add(i, val, j, val, Side::outside, helmholtz());
      if (i == 1 && j == 1) L.add(i, Operator::div, j, Operator::div, Side::outside, helmholtz(), C(-1.0 / 9));
    }
  check<C>("T, loops and stars", L);
  // Displacements, with a 3 x 3 kernel.
  const BemModel<double, 3, Medium<double>> solid(
      {Medium<double>::elastic(0, 0, 2, 1, 1), Medium<double>::elastic(1, 0, 2, 1, 1)}, {{&mesh, 1, 0}});
  auto U = boundary_operator<double>(solid, {{&p1, 3}});
  U.add(0, val, 0, val, Side::outside, lame());
  // Between two distant spheres, the three components hardly see each other: three parts in one block.
  for (const int leaf_size : {18, 48})
    for (const double tolerance : {1e-3, 1e-4})
      check<double>("elastostatics, 3 copies of P1", U, fine(tolerance, leaf_size));
}

TEST(BemHMatrix, BlocksWithSeveralParts) {
  // Blocks whose parts hardly see each other: the tangential directions of the currents on the faces of a cube, and the
  // unknowns of a system between distant spheres. Each of them once had an error of 4 % to 36 % for 1e-4.
  const auto cube = test::quadrangle_cube<double>(10, 1, false);
  const auto waves = between<double, 3>(cube, 3);
  const FunctionSpace<double, 2, 3> rt(cube, Family::RT, 0);
  auto K = boundary_operator<C>(waves, {{&rt}});
  K.add(0, val, 0, val, Side::outside, helmholtz(KernelPart::gradient_x), C(1), Product::cross);
  for (const double tolerance : {1e-3, 1e-4}) check<C>("K, RT_0, cube", K, fine(tolerance, 24));
  const auto spheres = row_of_spheres<double>(7, 1, 2);
  const auto around = between<double, 3>(spheres, 3);
  const FunctionSpace<double, 2, 3> p0(spheres, Family::DG, 0), p1(spheres, Family::Lagrange, 1);
  auto system = boundary_operator<C>(around, {{&p1}, {&p0}});
  system.add(0, Operator::curlS, 0, Operator::curlS, Side::outside, helmholtz())
      .add(0, val, 0, val, Side::outside, helmholtz(KernelPart::normals), C(-9))
      .add(0, val, 1, val, Side::outside, helmholtz(KernelPart::normal_x))
      .add(1, val, 0, val, Side::outside, helmholtz(KernelPart::normal_y))
      .add(1, val, 1, val, Side::outside, helmholtz());
  for (const double tolerance : {1e-3, 1e-4}) check<C>("W, K', K and V, 7 spheres", system, fine(tolerance, 12));
}

TEST(BemHMatrix, InThePlane) {
  for (const int order : {1, 4}) {
    const auto mesh = test::circle<double>(order == 1 ? 400 : 100, order);
    const FunctionSpace<double, 1, 2> p1(mesh, Family::Lagrange, 1), p3(mesh, Family::Lagrange, 3);
    const FunctionSpace<double, 1, 2>& space = order == 1 ? p1 : p3;
    const auto waves = between<double, 2>(mesh, 4);
    const auto laplacian = plain<double, 2>(mesh);
    const std::string where = "circle of order " + std::to_string(order) + ", ";
    auto V = boundary_operator<double>(laplacian, {{&space}});
    V.add(0, val, 0, val, Side::outside, laplace());
    check<double>(where + "Laplace", V);
    auto K = boundary_operator<C>(waves, {{&space}});
    K.add(0, val, 0, val, Side::outside, helmholtz(KernelPart::normal_y)).add_local(0, val, 0, val, C(0.5));
    check<C>(where + "Helmholtz, double layer", K);
  }
}

TEST(BemHMatrix, EveryMethod) {
  const auto mesh = row_of_spheres<double>(7, 1, 2);
  const FunctionSpace<double, 2, 3> p0(mesh, Family::DG, 0);
  const auto waves = between<double, 3>(mesh, 3);
  auto V = boundary_operator<C>(waves, {{&p0}});
  V.add(0, val, 0, val, Side::outside, helmholtz());
  for (const LowRank method : {LowRank::aca, LowRank::aca_plus, LowRank::svd}) {
    MatrixOptions options = fine();
    options.hierarchical.method = method;
    check<C>("method " + std::to_string(int(method)), V, options);
  }
  // A rule of the user gives each pair of cells a degree of its own.
  BemQuadrature rules;
  rules.degree_rule = [](double distance, double a, double b) { return distance > 2 * std::max(a, b) ? 3 : 7; };
  auto U = boundary_operator<C>(waves, {{&p0}}, rules);
  U.add(0, val, 0, val, Side::outside, helmholtz());
  check<C>("rule of the user", U);
  // The largest rank.
  MatrixOptions options = fine();
  options.hierarchical.max_rank = 2;
  int warnings = 0;
  set_warning_handler([&](std::string_view) { ++warnings; });
  HMatrix<C> H;
  assemble(V, H, options);
  set_warning_handler([](std::string_view message) { std::fprintf(stderr, "%s\n", std::string(message).c_str()); });
  EXPECT_EQ(warnings, 1);
  for (const auto* leaf : detail::HAccess<C>::leaves(H)) EXPECT_LE(leaf->rank, 2);
}

/// Spheres in a row, with another one inside the first, and fields of every kind: alone, through a basis with functions
/// spread over the sphere, with two copies, and with two copies through a basis.
struct Fields {
  Mesh<double, 2, 3> a = row_of_spheres<double>(6, 1, 2), b = test::sphere<double>(2, 3, 0.4);
  BemModel<double, 3> model;
  FunctionSpace<double, 2, 3> p1{a, Family::Lagrange, 1}, p0{b, Family::DG, 0};
  Eigen::SparseMatrix<double> wide, pairs;
  std::vector<BoundaryField<double, 3>> fields;

  static BemModel<double, 3> media(const Mesh<double, 2, 3>& a, const Mesh<double, 2, 3>& b) {
    const auto medium = [](int id, double k) { return Medium<C>::acoustic(id, 1, 2 * test::pi / k, 1); };
    return BemModel<double, 3>({medium(0, 2), medium(1, 3), medium(2, 1)}, {{&a, 1, 0}, {&b, 2, 1}});
  }
  Fields() : model(media(a, b)), wide(basis(p1, 5, 5)), pairs(basis(p0, 65, 64)) {
    fields = {{&p1}, {&p1, 1, &wide}, {&p0, 2}, {&p0, 2, &pairs}};
  }
  /// Column c combines the functions c, c + stride, ...; the last column is empty.
  static Eigen::SparseMatrix<double> basis(const FunctionSpace<double, 2, 3>& space, int columns, int stride) {
    std::vector<Eigen::Triplet<double>> e;
    for (int c = 0; c + 1 < columns; ++c)
      for (int k = c; k < space.num_dofs(); k += stride) e.emplace_back(k, c, 1 + k % 3);
    Eigen::SparseMatrix<double> B(int(space.num_dofs()), columns);
    B.setFromTriplets(e.begin(), e.end());
    return B;
  }
  BoundaryOperator<C, BemModel<double, 3>> op() const {
    auto op = boundary_operator<C>(model, fields);
    for (int i = 0; i < 2; ++i)
      for (int j = 0; j < 2; ++j) op.add(i, val, j, val, Side::both, helmholtz());
    op.add_local(0, val, 1, val, C(0, 1)).add_local(0, val, 0, val, C(2));
    op.add(0, val, 0, val, Side::outside, helmholtz(KernelPart::normal_y), C(3));
    for (int i = 2; i < 4; ++i)
      for (int j = 2; j < 4; ++j) op.add(i, val, j, val, Side::inside, helmholtz());
    op.add_local(2, val, 2, val, C(0.5));
    return op;
  }
};

TEST(BemHMatrix, EntriesOfAnyRowsAndColumns) {
  const Fields f;
  const auto op = f.op();
  Matrix<C> A;
  assemble(op, A);
  const double scale = A.cwiseAbs().maxCoeff();
  const auto whole = block_generator(op);
  ASSERT_EQ(whole->rows(), op.rows());
  ASSERT_EQ(whole->cols(), op.cols());
  std::mt19937 random(1);
  const auto pick = [&](Index count, Index n) {
    IndexVector v(count);
    for (Index& i : v) i = Index(random() % std::uint64_t(n));  // in no order, with repetitions
    return v;
  };
  for (const auto& [m, n] : {std::pair<Index, Index>{1, 300}, {300, 1}, {40, 40}, {7, 90}, {1, 1}}) {
    const IndexVector rows = pick(m, op.rows()), cols = pick(n, op.cols());
    Matrix<C> out = Matrix<C>::Constant(m, n, C(9));
    whole->entries(rows, cols, out);
    EXPECT_LT((out - Matrix<C>(A(rows, cols))).cwiseAbs().maxCoeff(), 1e-13 * scale) << m << " x " << n;
  }
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) {
      const auto block = block_generator(op, i, j);
      ASSERT_EQ(block->rows(), op.row_size(i));
      Matrix<C> X = Matrix<C>::Identity(op.col_size(j), op.col_size(j)),
                Y = Matrix<C>::Zero(op.row_size(i), op.col_size(j));
      block->apply(C(1), X, Y);
      const Matrix<C> expected = A.block(op.row_offset(i), op.col_offset(j), op.row_size(i), op.col_size(j));
      EXPECT_LT((Y - expected).cwiseAbs().maxCoeff(), 1e-13 * scale) << i << " " << j;
    }
  EXPECT_THROW(block_generator(op, 4, 0), std::invalid_argument);
  EXPECT_THROW(block_generator(op, 0, -2), std::invalid_argument);
}

TEST(BemHMatrix, SeveralFieldsInOneMatrix) {
  const Fields f;
  const auto op = f.op();
  check<C>("two interfaces, four fields", op);
  // The rows and the columns with other fields, on two surfaces, have trees of their own.
  auto wide = boundary_operator<C>(f.model, {{&f.p1}}, {{&f.p0}});
  wide.add(0, val, 0, val, Side::inside, helmholtz(KernelPart::normal_y));
  check<C>("from an interface to the other", wide, fine(), 5);
}

TEST(BemHMatrix, LowRankBlocksFromTheEntries) {
  // The block between two caps of a sphere, asked for by single rows and columns of the operator. The entries of the
  // hypersingular one are far below its kernel, and it has the accuracy asked for all the same.
  const auto mesh = test::sphere<double>(4, 2);
  const FunctionSpace<double, 2, 3> p1(mesh, Family::Lagrange, 1);
  const auto waves = between<double, 3>(mesh, 2);
  auto V = boundary_operator<C>(waves, {{&p1}});
  V.add(0, val, 0, val, Side::outside, helmholtz());
  auto W = boundary_operator<C>(waves, {{&p1}});
  W.add(0, Operator::curlS, 0, Operator::curlS, Side::outside, helmholtz());
  const auto x = p1.dof_points();
  const auto cap = [&](double from, double to) {
    std::vector<Index> list;
    for (Index i = 0; i < p1.num_dofs(); ++i)
      if (x(2, i) >= from && x(2, i) <= to) list.push_back(i);
    return IndexVector(Eigen::Map<IndexVector>(list.data(), Index(list.size())));
  };
  const IndexVector top = cap(0.8, 1), bottom = cap(-1, -0.6);
  ASSERT_GT(top.size(), 90);
  ClusterOptions one;  // a single block
  one.leaf_size = int(p1.num_dofs());
  const Matrix<double> xt = x(Eigen::placeholders::all, top), xb = x(Eigen::placeholders::all, bottom);
  const auto rows = std::make_shared<const ClusterTree<double>>(xt, one);
  const auto cols = std::make_shared<const ClusterTree<double>>(xb, one);
  for (const auto* op : {&V, &W}) {
    const auto g = block_generator(*op);
    Matrix<C> block(top.size(), bottom.size());
    g->entries(top, bottom, block);
    bool few = true;  // single rows and columns, and the entries that check them
    const auto part = generator<C>(top.size(), bottom.size(), [&](IndexList r, IndexList c, MatrixOut<C> out) {
      few = few && ((r.size() == 1) != (c.size() == 1) || r.size() * c.size() <= 256);
      g->entries(IndexVector(top(r)), IndexVector(bottom(c)), out);
    });
    for (const double tolerance : {1e-3, 1e-5}) {
      MatrixOptions options = fine(tolerance);
      options.threads = 1;
      const HMatrix<C> H(rows, cols, part, options);
      const double error = distance_to(entries(H), block);
      std::printf("%s, tolerance %.0e: %.0f %% of the memory, error %.1e\n", op == &V ? "V" : "W", tolerance,
                  100 * H.compression(), error);
      EXPECT_TRUE(few);
      EXPECT_EQ(low_rank_blocks(H), 1);
      EXPECT_LT(error, 1.2 * tolerance);  // the criterion of ACA+ is an estimate
    }
  }
}

TEST(BemHMatrix, LeafSizeOfTheUser) {
  // The clusters have the size that the user gives, in an H-matrix and in hierarchical blocks.
  const auto mesh = row_of_spheres<double>(7, 1, 2);
  const FunctionSpace<double, 2, 3> p0(mesh, Family::DG, 0);
  const auto waves = between<double, 3>(mesh, 3);
  auto V = boundary_operator<C>(waves, {{&p0}});
  V.add(0, val, 0, val, Side::outside, helmholtz());
  Matrix<C> A;
  assemble(V, A, fine());
  const auto largest = [](const HMatrix<C>& H) {
    return detail::ClusterAccess::largest_leaf(*detail::HAccess<C>::rows(H));
  };
  Index before = 0;
  for (const int leaf_size : {1, 7, 33, 224}) {
    HMatrix<C> H;
    assemble(V, H, fine(1e-4, leaf_size));
    EXPECT_LE(largest(H), leaf_size);
    EXPECT_GT(largest(H), before);
    EXPECT_LT(distance_to(entries(H), A), 1e-4) << leaf_size;
    BlockMatrix<C> blocks;
    assemble(V, blocks, {Format::hierarchical}, fine(1e-4, leaf_size));
    EXPECT_EQ(largest(blocks.hierarchical(0, 0)), largest(H));
    before = largest(H);
  }
  HMatrix<C> H;
  EXPECT_THROW(assemble(V, H, fine(1e-4, 0)), std::invalid_argument);
}

TEST(BemHMatrix, NegligibleBlocks) {
  // A conductor: the waves decay over 1/8 of the radius, and the spheres do not see each other.
  const auto mesh = row_of_spheres<double>(7, 1, 2);
  const FunctionSpace<double, 2, 3> p1(mesh, Family::Lagrange, 1);
  const auto lossy = between<double, 3>(mesh, C(8, 8)), clear = between<double, 3>(mesh, 8);
  const auto build = [&](const BemModel<double, 3>& model, double negligible, int& zeros) {
    auto V = boundary_operator<C>(model, {{&p1}});
    V.add(0, val, 0, val, Side::outside, helmholtz()).add_local(0, val, 0, val, C(0.1));
    MatrixOptions options = fine();
    options.hierarchical.negligible = negligible;
    Matrix<C> A;
    assemble(V, A, options);
    HMatrix<C> H;
    assemble(V, H, options);
    EXPECT_LT(distance_to(entries(H), A), 2e-4);
    zeros = 0;
    for (const auto* leaf : detail::HAccess<C>::leaves(H)) zeros += leaf->zero();
    return H.memory();
  };
  int none = 0, some = 0, most = 0;
  const auto full = build(clear, 0, none), strict = build(lossy, 1e-9, some), loose = build(lossy, 0, most);
  EXPECT_EQ(none, 0);
  EXPECT_GT(some, 0);
  EXPECT_LT(loose, strict);
  EXPECT_LT(loose, 0.6 * double(full));
}

TEST(BemHMatrix, SumsIntoAFilledMatrix) {
  const auto mesh = row_of_spheres<double>(7, 1, 2);
  const FunctionSpace<double, 2, 3> p1(mesh, Family::Lagrange, 1), p0(mesh, Family::DG, 0);
  const auto waves = between<double, 3>(mesh, 3);
  auto V = boundary_operator<C>(waves, {{&p1}}), I = boundary_operator<C>(waves, {{&p1}});
  V.add(0, val, 0, val, Side::outside, helmholtz());
  I.add_local(0, val, 0, val, C(0.5));
  Matrix<C> A;
  assemble(V, A);
  assemble(I, A);
  HMatrix<C> H;
  assemble(V, H, fine());
  assemble(I, H, fine());
  EXPECT_LT(distance_to(entries(H), A), 2e-4);
  HMatrix<C> only;
  assemble(I, only, fine());  // local terms alone: the far blocks are zero
  Matrix<C> M;
  assemble(I, M);
  EXPECT_LT(distance_to(entries(only), M), 1e-14);
  EXPECT_LT(only.compression(), 0.5);

  EXPECT_THROW(assemble(V, H, fine(1e-4, 40)), std::invalid_argument);  // other trees
  auto U = boundary_operator<C>(waves, {{&p0}});
  U.add(0, val, 0, val, Side::outside, helmholtz());
  EXPECT_THROW(assemble(U, H, fine()), std::invalid_argument);  // another size
  EXPECT_LT(distance_to(entries(H), A), 2e-4);
}

TEST(BemHMatrix, BlocksOfABlockMatrix) {
  const Fields f;
  const auto op = f.op();
  Matrix<C> A;
  assemble(op, A);
  std::vector<Format> formats(16, Format::hierarchical);
  formats[1] = formats[5] = Format::dense;  // the wide functions
  BlockMatrix<C> blocks;
  assemble(op, blocks, formats, fine());
  EXPECT_EQ(blocks.format(0, 0), Format::hierarchical);
  EXPECT_EQ(blocks.format(0, 1), Format::dense);
  EXPECT_EQ(blocks.format(1, 1), Format::dense);
  EXPECT_EQ(blocks.format(0, 2), Format::zero);
  EXPECT_EQ(blocks.format(2, 3), Format::hierarchical);
  const auto matrix = [&](const BlockMatrix<C>& b) {
    Matrix<C> m(b.rows(), b.cols());
    b.multiply(C(1), Matrix<C>::Identity(b.cols(), b.cols()), C(0), m, 8);
    return m;
  };
  EXPECT_LT(distance_to(matrix(blocks), A), 1e-4);
  assemble(op, blocks, {Format::dense}, fine());  // added in the formats that the blocks have
  EXPECT_EQ(blocks.format(0, 0), Format::hierarchical);
  EXPECT_LT(distance_to(matrix(blocks), Matrix<C>(2.0 * A)), 2e-4);

  const Matrix<C> before = matrix(blocks);
  EXPECT_THROW(assemble(op, blocks, {Format::hierarchical}, fine(1e-4, 40)), std::invalid_argument);  // other trees
  EXPECT_EQ(matrix(blocks), before);
  BlockMatrix<C> none;
  EXPECT_THROW(assemble(op, none, {Format::user}), std::invalid_argument);
  EXPECT_EQ(none.block_rows(), 0);

  // A budget for the first blocks: the block (2, 3) would fit in it alone, but not with those before it.
  const std::filesystem::path folder = std::filesystem::temp_directory_path() / "fe_bem_tests_hmatrix";
  std::filesystem::create_directories(folder);
  MatrixOptions tight = fine();
  tight.memory.folder = folder;
  tight.memory.budget = blocks.hierarchical(2, 2).memory() * 17 / 10;
  ASSERT_LT(blocks.hierarchical(2, 3).memory(), tight.memory.budget / 2);
  {
    BlockMatrix<C> some;
    assemble(op, some, {Format::hierarchical}, tight);
    EXPECT_TRUE(some.hierarchical(0, 0).in_core());
    EXPECT_TRUE(some.hierarchical(2, 2).in_core());
    EXPECT_FALSE(some.hierarchical(2, 3).in_core());
    EXPECT_LT(distance_to(matrix(some), A), 1e-4);
  }
  EXPECT_TRUE(std::filesystem::is_empty(folder));
  std::filesystem::remove_all(folder);
}

TEST(BemHMatrix, GeneratorsForTheUser) {
  // A block kept as a generator, and an H-matrix on the trees of the user.
  const auto mesh = test::sphere<double>(2, 2);
  const FunctionSpace<double, 2, 3> p0(mesh, Family::DG, 0);
  const auto waves = between<double, 3>(mesh, 3);
  auto V = boundary_operator<C>(waves, {{&p0}});
  V.add(0, val, 0, val, Side::outside, helmholtz());
  Matrix<C> A;
  assemble(V, A);
  const Matrix<C> X = Matrix<C>::Random(p0.num_dofs(), 3);
  BlockMatrix<C> blocks({p0.num_dofs()}, {p0.num_dofs()});
  blocks.put(0, 0, block_generator(V));
  Matrix<C> Y(p0.num_dofs(), 3);
  blocks.multiply(C(1), X, C(0), Y);
  EXPECT_LT((Y - A * X).norm(), 1e-12 * Y.norm());
  MatrixOptions options = fine();
  options.clusters.splitting = Splitting::median;
  const auto tree = std::make_shared<const ClusterTree<double>>(p0.dof_points(), options.clusters);
  const HMatrix<C> H(tree, tree, *block_generator(V), options);
  EXPECT_LT(distance_to(entries(H), A), 1e-4);
}

TEST(BemHMatrix, FloatAndThreads) {
  using S = std::complex<float>;
  const auto mesh = row_of_spheres<float>(7, 1, 3);
  const FunctionSpace<float, 2, 3> p1(mesh, Family::Lagrange, 1);
  const auto waves = between<float, 3>(mesh, S(3));
  auto V = boundary_operator<S>(waves, {{&p1}});
  V.add(0, val, 0, val, Side::outside, helmholtz()).add(0, val, 0, val, Side::outside, helmholtz(KernelPart::normal_y));
  MatrixOptions options = fine(1e-3);
  check<S>("float", V, options);
  HMatrix<S> one, all;
  assemble(V, all, options);
  options.threads = 1;
  assemble(V, one, options);
  EXPECT_EQ(entries(one), entries(all));
}

TEST(BemHMatrix, GmresOnAScatteringProblem) {
  // Rigid spheres by the ready-made formulation: the H-matrix solved by GMRES against the dense LU.
  const auto mesh = row_of_spheres<double>(5, 1, 2);
  using M = Medium<C>;
  const BemModel<double, 3> model({M::acoustic(0, 500, 1500, 1000), M::rigid(1)}, {{&mesh, 1, 0}});
  const AcousticPlaneWave<double, 3> wave(1, 0, {0, 0, 1});
  const AcousticFormulation acoustics(model, {&wave});
  Matrix<C> A, B;
  assemble(acoustics.op(), A, fine());
  acoustics.right_sides(B);
  const Matrix<C> exact = A.partialPivLu().solve(B);
  HMatrix<C> H;
  assemble(acoustics.op(), H, fine(1e-5));
  Matrix<C> X = Matrix<C>::Zero(B.rows(), B.cols());
  GmresOptions options;
  options.tolerance = 1e-6;
  const auto results = gmres(H, B, X, nullptr, options);
  EXPECT_TRUE(results[0].converged);
  std::printf("rigid spheres: %d iterations, error %.1e\n", results[0].iterations, distance_to(X, exact));
  EXPECT_LT(distance_to(X, exact), 2e-4);
}

}  // namespace
}  // namespace fe
