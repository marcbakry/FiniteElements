// Tests of the symmetry of the operators: the assembly calls an operator symmetric when its dense matrix is, and never
// when it is not, for every kind of kernel, product, field and local term, on meshes of high order too; its H-matrix is
// then right, and asks the kernel for half of the pairs of points.

#include <gtest/gtest.h>

#include <atomic>
#include <complex>
#include <cstdio>
#include <string>

#include "bem_test_helpers.hpp"
#include "fe/bem/assemble.hpp"
#include "fe/bem/maxwell_formulation.hpp"

namespace fe {
namespace {

using C = std::complex<double>;
using Waves = BemModel<double, 3>;
constexpr auto val = Operator::value, curl = Operator::curlS, surface_div = Operator::div;

Waves between(const Mesh<double, 2, 3>& mesh, double k) {
  const auto medium = [&](int id) { return Medium<C>::acoustic(id, 1, 2 * test::pi / k, 1); };
  return Waves({medium(0), medium(1)}, {{&mesh, 1, 0}});
}

MatrixOptions small_clusters() {
  MatrixOptions options;
  options.threads = 8;
  options.clusters.leaf_size = 12;
  return options;
}

/// The verdict of the assembly on the whole operator must be that of the dense matrix, and the H-matrix must be right.
template <class S, class Model>
void check(const std::string& name, const BoundaryOperator<S, Model>& op, bool symmetric) {
  const MatrixOptions options = small_clusters();
  Matrix<S> A;
  assemble(op, A, options);
  const double gap = double((A - A.transpose()).norm() / A.norm());
  EXPECT_EQ(detail::is_symmetric(op, -1, -1), symmetric) << name;
  EXPECT_EQ(gap < 1e-12, symmetric) << name << ": " << gap;
  HMatrix<S> H;
  assemble(op, H, options);
  Matrix<S> B(A.rows(), A.cols());
  H.multiply(S(1), Matrix<S>::Identity(A.cols(), A.cols()), S(0), B, 8);
  const double error = double((B - A).norm() / A.norm());
  std::printf("%-44s %4d unknowns, A - A^T: %.1e, H-matrix: %3.0f %%, error %.1e\n", name.c_str(), int(A.rows()), gap,
              100 * H.compression(), error);
  EXPECT_LT(error, 1.2e-4) << name;
}

TEST(BemSymmetry, ScalarOperators) {
  // Curved triangles, and a few quadrangles of order 4.
  for (const bool quadrangles : {false, true}) {
    const auto mesh = quadrangles ? test::quadrangle_cube<double>(2, 4, true) : test::sphere<double>(2, 2);
    const std::string where = quadrangles ? "24 quadrangles of order 4, " : "sphere, ";
    const Waves model = between(mesh, 3);
    const FunctionSpace<double, 2, 3> p0(mesh, Family::DG, 0), p1(mesh, Family::Lagrange, quadrangles ? 2 : 1);
    const auto on = [&](const auto&... spaces) { return boundary_operator<C>(model, {{&spaces}...}); };
    const auto G = helmholtz(), Gy = helmholtz(KernelPart::normal_y), Gx = helmholtz(KernelPart::normal_x),
               Gn = helmholtz(KernelPart::normals);
    auto V = on(p0);
    V.add(0, val, 0, val, Side::outside, G);
    check(where + "V", V, true);
    auto W = on(p1);
    W.add(0, curl, 0, curl, Side::outside, G).add(0, val, 0, val, Side::outside, Gn, C(-9));
    W.add_local(0, val, 0, val, C(2, 1));
    check(where + "W and a mass matrix", W, true);
    auto K = on(p1);
    K.add(0, val, 0, val, Side::outside, Gy);
    check(where + "K", K, false);
    auto combined = on(p1);
    combined.add(0, val, 0, val, Side::outside, Gy).add(0, val, 0, val, Side::outside, G, C(0, 3));
    check(where + "K + 3 i V", combined, false);
    auto both = on(p1);
    both.add(0, val, 0, val, Side::outside, Gy).add(0, val, 0, val, Side::outside, Gx);
    check(where + "K + K'", both, true);
    auto twice = on(p1);
    twice.add(0, val, 0, val, Side::outside, Gy, C(2)).add(0, val, 0, val, Side::outside, Gx);
    check(where + "2 K + K'", twice, false);
    auto repeated = on(p1);
    for (int k = 0; k < 2; ++k) repeated.add(0, val, 0, val, Side::outside, Gy);
    repeated.add(0, val, 0, val, Side::outside, Gx);
    check(where + "K + K + K'", repeated, false);
    // The two sides of the surface, whose normals are opposite.
    auto sides = on(p1);
    sides.add(0, val, 0, val, Side::inside, Gy).add(0, val, 0, val, Side::outside, Gx);
    check(where + "K and K' of the two sides", sides, false);
  }
}

TEST(BemSymmetry, SystemsOfSeveralFields) {
  const auto mesh = test::sphere<double>(2, 2);
  const Waves model = between(mesh, 3);
  const FunctionSpace<double, 2, 3> p0(mesh, Family::DG, 0), p1(mesh, Family::Lagrange, 1);
  const auto calderon = [&](C upper) {
    auto op = boundary_operator<C>(model, {{&p1}, {&p0}});
    op.add(0, curl, 0, curl, Side::outside, helmholtz())
        .add(0, val, 0, val, Side::outside, helmholtz(KernelPart::normals), C(-9))
        .add(0, val, 1, val, Side::outside, helmholtz(KernelPart::normal_x), upper)
        .add(1, val, 0, val, Side::outside, helmholtz(KernelPart::normal_y))
        .add(1, val, 1, val, Side::outside, helmholtz());
    op.add_local(0, val, 1, val, upper / 2.0).add_local(1, val, 0, val, C(0.5));
    return op;
  };
  const auto op = calderon(1), skew = calderon(-1);
  check("W, K', K and V", op, true);
  check("the same with -K'", skew, false);
  // Block by block: those of the diagonal, which keep the symmetry in the second system.
  for (const auto* system : {&op, &skew})
    for (int i = 0; i < 2; ++i)
      for (int j = 0; j < 2; ++j) EXPECT_EQ(detail::is_symmetric(*system, i, j), i == j);
  // Local terms alone: a mass matrix is symmetric, and one with other operators on each side is not.
  auto mass = boundary_operator<C>(model, {{&p1, 3}});
  mass.add_local(0, val, 0, val);
  EXPECT_TRUE(detail::is_symmetric(mass, -1, -1));
  // Other spaces, other numbers of copies, or a basis on one side.
  auto wide = boundary_operator<C>(model, {{&p1}}, {{&p0}});
  wide.add(0, val, 0, val, Side::outside, helmholtz());
  EXPECT_FALSE(detail::is_symmetric(wide, -1, -1));
  const Eigen::SparseMatrix<double> basis = Eigen::MatrixXd::Identity(p1.num_dofs(), p1.num_dofs()).sparseView();
  auto changed = boundary_operator<C>(model, {{&p1}}, {{&p1, 1, &basis}});
  changed.add(0, val, 0, val, Side::outside, helmholtz());
  EXPECT_FALSE(detail::is_symmetric(changed, -1, -1));
  auto own = boundary_operator<C>(model, {{&p1, 1, &basis}});
  own.add(0, val, 0, val, Side::outside, helmholtz());
  EXPECT_TRUE(detail::is_symmetric(own, -1, -1));
}

/// grad_x of the Laplace kernel of a user, who does not say that it is odd.
struct PlainGradient {
  using Scalar = double;
  int rows() const { return 3; }
  int cols() const { return 1; }
  KernelInfo<double> info() const { return {Singularity::strong, 0, false}; }
  void operator()(const KernelPoints<double, 3>& p, MatrixOut<double> values) const {
    Laplace<double, 3>{KernelPart::gradient_x}(p, values);
  }
};

TEST(BemSymmetry, VectorOperators) {
  const auto mesh = test::sphere<double>(1, 3);  // 32 triangles of order 3
  const Waves model = between(mesh, 2);
  const FunctionSpace<double, 2, 3> rt(mesh, Family::RT, 0), p1(mesh, Family::Lagrange, 1);
  auto T = boundary_operator<C>(model, {{&rt}});
  T.add(0, val, 0, val, Side::outside, helmholtz())
      .add(0, surface_div, 0, surface_div, Side::outside, helmholtz(), C(-0.25));
  check("T, RT_0", T, true);
  auto K = boundary_operator<C>(model, {{&rt}});
  K.add(0, val, 0, val, Side::outside, helmholtz(KernelPart::gradient_x), C(1), Product::cross);
  check("K of electromagnetism, RT_0", K, true);
  // The user's gradient gives a symmetric matrix too, which nothing tells: it is assembled whole.
  auto unknown = boundary_operator<double>(model, {{&rt}});
  unknown.add(0, val, 0, val, Side::outside, PlainGradient{}, 1.0, Product::cross);
  EXPECT_FALSE(detail::is_symmetric(unknown, -1, -1));
  // 3 x 3 kernels: the displacements, and the tractions at x and at y.
  const BemModel<double, 3, Medium<double>> solid(
      {Medium<double>::elastic(0, 0, 2, 1, 1), Medium<double>::elastic(1, 0, 2, 1, 1)}, {{&mesh, 1, 0}});
  auto U = boundary_operator<double>(solid, {{&p1, 3}});
  U.add(0, val, 0, val, Side::outside, lame());
  check("elastostatics, value", U, true);
  auto traction = boundary_operator<double>(solid, {{&p1, 3}});
  traction.add(0, val, 0, val, Side::outside, lame(KernelPart::normal_y));
  check("elastostatics, traction", traction, false);
}

TEST(BemSymmetry, TransmissionOfElectromagneticWaves) {
  const auto mesh = test::sphere<double>(1, 2);
  const double frequency = 299792458.0 / test::pi;  // k = 2 outside
  const Waves model({Medium<C>::electromagnetic(0, frequency, 1), Medium<C>::electromagnetic(1, frequency, C(2, 0.1))},
                    {{&mesh, 1, 0}});
  for (const bool loop_star : {false, true}) {
    MaxwellOptions options;
    options.loop_star = loop_star;
    const MaxwellFormulation<Waves> pmchwt(model, {}, options);
    Matrix<C> A;
    assemble(pmchwt.op(), A, small_clusters());
    const double gap = (A - A.transpose()).norm() / A.norm();
    const bool verdict = detail::is_symmetric(pmchwt.op(), -1, -1);
    std::printf("PMCHWT%s: A - A^T %.1e, recognized: %d\n", loop_star ? ", loops and stars" : "", gap, int(verdict));
    EXPECT_EQ(gap < 1e-12, verdict);
    // Block by block, as a block matrix stores it: those between the same functions are symmetric.
    const auto& op = pmchwt.op();
    for (int i = 0; i < op.num_tests(); ++i)
      for (int j = 0; j < op.num_trials(); ++j) {
        if (op.row_size(i) != op.col_size(j)) continue;
        const Matrix<C> block = A.block(op.row_offset(i), op.col_offset(j), op.row_size(i), op.col_size(j));
        const bool symmetric = (block - block.transpose()).norm() < 1e-12 * block.norm();
        const bool recognized = detail::is_symmetric(op, i, j);
        EXPECT_TRUE(symmetric || !recognized) << i << ", " << j;
        // The loops, or the stars, of J and of M are two bases, which the assembly does not compare.
        EXPECT_EQ(recognized, !loop_star || i == j) << i << ", " << j;
      }
  }
}

/// The Laplace kernel, which counts the pairs of points.
struct Counted {
  using Scalar = double;
  std::atomic<long long>* count;
  bool symmetric;
  int rows() const { return 1; }
  int cols() const { return 1; }
  KernelInfo<double> info() const { return {Singularity::weak, 0, symmetric}; }
  void operator()(const KernelPoints<double, 3>& p, MatrixOut<double> values) const {
    EXPECT_EQ(p.x.cols(), p.d.cols());  // this kernel does not say that it reads x - y alone
    *count += p.d.cols();
    Laplace<double, 3>{}(p, values);
  }
  friend bool operator==(const Counted& a, const Counted& b) { return a.count == b.count; }
};

TEST(BemSymmetry, HalfOfTheWork) {
  const auto mesh = test::sphere<double>(3, 1);
  const BemModel<double, 3, Medium<double>> model({Medium<double>::other(0), Medium<double>::other(1)},
                                                  {{&mesh, 1, 0}});
  const FunctionSpace<double, 2, 3> p0(mesh, Family::DG, 0);
  std::atomic<long long> count{0};
  long long pairs[2];
  for (const bool symmetric : {false, true}) {
    count = 0;
    auto V = boundary_operator<double>(model, {{&p0}});
    V.add(0, val, 0, val, Side::outside, Counted{&count, symmetric});
    HMatrix<double> H;
    assemble(V, H, small_clusters());
    pairs[symmetric] = count;
  }
  std::printf("pairs of points: %lld, and %lld with the symmetry (%.0f %%)\n", pairs[0], pairs[1],
              100.0 * double(pairs[1]) / double(pairs[0]));
  EXPECT_LT(pairs[1], 0.56 * double(pairs[0]));  // the cells with themselves are not halved
}

}  // namespace
}  // namespace fe
