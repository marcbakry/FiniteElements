// The whole chain against exact values: the integral of 1/|x - y| over the unit square squared, through the single
// layer of Laplace with constant functions, on triangles and quadrangles (every kind of pair of cells: identical, common
// edge, common vertex, close, near and distant) at the default orders and at 7 points per direction; the integral of
// -log|x - y| over the unit segment squared, on lines; both in float; and the double layer of a plane far from the
// origin, which x - y without cancellation keeps at the rounding of the mesh, and x - y through the shared face of
// touching cells, on curved triangles and quadrangles of order 1 to 4.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <limits>
#include <vector>

#include "bem_test_helpers.hpp"

namespace fe {
namespace {

/// 4 ln(1 + sqrt 2) - (4/3)(sqrt 2 - 1): the integral of 1 / |x - y| over [0, 1]^2 x [0, 1]^2.
const double square_integral = 4 * std::log(1 + std::sqrt(2.0)) - 4.0 / 3.0 * (std::sqrt(2.0) - 1);

TEST(BemBuild, UnitSquare) {
  for (const int n : {1, 2, 4}) {
    for (const bool quads : {false, true}) {
      const Mesh<double, 2, 3> mesh = quads ? test::unit_square_quads<double>(n) : test::unit_square<double>(n);
      const BemModel<double, 3> model({Medium<std::complex<double>>::other(0)}, {{&mesh, 0, 0}});
      const FunctionSpace<double, 2, 3> p0(mesh, Family::DG, 0);
      for (const int order : {5, 7}) {
        BemQuadrature q;
        q.singular_order = {order, order, order};
        auto V = boundary_operator<double>(model, {{&p0}}, q);
        V.add(0, Operator::value, 0, Operator::value, Side::inside, laplace());
        Matrix<double> A;
        const auto start = std::chrono::steady_clock::now();
        assemble(V, A);
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        const double sum = A.sum() * 4 * test::pi;
        std::printf("%s n = %d, order %d: error %.2e, %.3f s\n", quads ? "quadrangles" : "triangles", n, order,
                    std::abs(sum - square_integral) / square_integral, seconds);
        EXPECT_NEAR(sum, square_integral, (order == 5 ? 3e-5 : 1e-6) * square_integral);
      }
    }
  }
}

// The integral of -log|x - y| over [0, 1]^2 is 3/2: the logarithmic rules of the lines (identical cells and common
// vertices), with the single layer of Laplace in 2D, -log(r) / (2 pi).
TEST(BemBuild, UnitSegment) {
  for (const int n : {1, 3, 10}) {
    const Mesh<double, 1, 2> mesh = test::unit_segment<double>(n);
    const BemModel<double, 2> model({Medium<std::complex<double>>::other(0)}, {{&mesh, 0, 0}});
    const FunctionSpace<double, 1, 2> p0(mesh, Family::DG, 0);
    auto V = boundary_operator<double>(model, {{&p0}});
    V.add(0, Operator::value, 0, Operator::value, Side::inside, laplace());
    Matrix<double> A;
    assemble(V, A);
    const double error = std::abs(A.sum() * 2 * test::pi - 1.5) / 1.5;
    std::printf("segment, %d lines: error %.2e\n", n, error);
    EXPECT_LT(error, 1e-8);  // exact on one line (identical pair); 1e-9 to 4e-9 from the common vertices and the others
  }
}

// The pieces of the touching rules give x - y near the singular set as the integrals of DF o along segments through the
// shared face, with a Gauss rule exact for the degree of the maps, which is twice the order on quadrangles: against the
// difference of the points where that difference is accurate.
TEST(BemBuild, TouchingDifferences) {
  const auto worst_error = [](const Mesh<double, 2, 3>& mesh) {
    detail::singular::Settings settings;
    settings.p.n_pair[0] = settings.p.n_pair[1] = settings.p.n_pair[2] = 5;
    double worst = 0;
    Index rows = 0;
    for (Index c = 0; c < mesh.num_cells(); ++c) {
      const detail::singular::Contact contact = detail::topological_contact(mesh, 0, c);
      if (!contact.same_element && contact.shared_vertices.empty()) continue;
      const detail::singular::GeoView g1 = detail::cell_view(mesh, 0), g2 = detail::cell_view(mesh, c);
      for (const detail::singular::TouchingPiece& piece : detail::singular::touching_rule(g1, g2, contact, settings)->pieces) {
        const Index m = piece.s.size();
        const std::vector<Jacobian<double, 3, 2>> J1 = mesh.jacobians(0, Matrix<double>(piece.p1.transpose())),
                                                  J2 = mesh.jacobians(c, Matrix<double>(piece.p2.transpose()));
        const Matrix<double> x = mesh.map(0, Matrix<double>(piece.u.transpose())),
                             y = mesh.map(c, Matrix<double>(piece.v.transpose()));
        for (std::size_t r = 0; r < piece.close.size(); ++r) {
          Eigen::Vector3d d = Eigen::Vector3d::Zero();
          for (Index t = 0; t < m; ++t) {
            const auto j = static_cast<std::size_t>(m * Index(r) + t);
            d += piece.s(t) * (J1[j] * piece.o1.row(Index(r)).transpose() - J2[j] * piece.o2.row(Index(r)).transpose());
          }
          const Eigen::Vector3d e = x.col(piece.close[r]) - y.col(piece.close[r]);
          if (e.norm() < 1e-3) continue;  // there the difference of the points has lost more than 1e-13
          worst = std::max(worst, (d - e).norm() / e.norm());
          ++rows;
        }
      }
    }
    EXPECT_GT(rows, 1000);
    return worst;
  };
  for (const int order : {1, 2, 3, 4}) {
    const double triangles = worst_error(test::sphere<double>(1, order)), quadrangles = worst_error(test::quadrangle_cube<double>(2, order, true));
    std::printf("x - y through the shared face, order %d: triangles %.1e, quadrangles %.1e\n", order, triangles, quadrangles);
    EXPECT_LT(triangles, 1e-11) << order;
    EXPECT_LT(quadrangles, 1e-11) << order;
  }
}

template <class T>
class BemPrecision : public ::testing::Test {};
TYPED_TEST_SUITE(BemPrecision, test::Scalars);

// The same in float and double: the rules are built in double, the geometry, the values and the kernels are in T.
TYPED_TEST(BemPrecision, SquareAndSegment) {
  using T = TypeParam;
  const double tolerance = std::is_same_v<T, float> ? 1e-5 : 1e-6;
  const Mesh<T, 2, 3> square = test::unit_square<T>(2);
  const BemModel<T, 3> model3({Medium<std::complex<T>>::other(0)}, {{&square, 0, 0}});
  const FunctionSpace<T, 2, 3> p0(square, Family::DG, 0);
  BemQuadrature q;
  q.singular_order = {7, 7, 7};
  auto V = boundary_operator<T>(model3, {{&p0}}, q);
  V.add(0, Operator::value, 0, Operator::value, Side::inside, laplace());
  Matrix<T> A;
  assemble(V, A);
  EXPECT_NEAR(double(A.template cast<double>().sum()) * 4 * test::pi, square_integral, tolerance * square_integral);
  const Mesh<T, 1, 2> segment = test::unit_segment<T>(3);
  const BemModel<T, 2> model2({Medium<std::complex<T>>::other(0)}, {{&segment, 0, 0}});
  const FunctionSpace<T, 1, 2> q0(segment, Family::DG, 0);
  auto L = boundary_operator<T>(model2, {{&q0}});
  L.add(0, Operator::value, 0, Operator::value, Side::inside, laplace());
  Matrix<T> B;
  assemble(L, B);
  EXPECT_NEAR(double(B.template cast<double>().sum()) * 2 * test::pi, 1.5, tolerance * 1.5);
  // A complex operator in T: the Helmholtz single layer on the square is close to Laplace's for a small k.
  auto H = boundary_operator<std::complex<T>>(model3, {{&p0}}, q);
  H.add(0, Operator::value, 0, Operator::value, Side::inside, Helmholtz<T, 3>(std::complex<T>(T(1e-3), 0)));
  Matrix<std::complex<T>> h;
  assemble(H, h);
  EXPECT_NEAR(double(h.real().template cast<double>().sum()), double(A.template cast<double>().sum()), 1e-5);
}

// The double layer of a plane vanishes, (x - y) . n_y = 0, up to the rounding of the coordinates of the mesh, whose
// nodes at a distance L from the origin lie off the plane by eps L. The touching pairs bring points to a hundredth of a
// cell, where x - y computed from the points would lose eps L / |x - y| of its accuracy and the double layer with it
// (1.6e-11 in double, measured): d keeps the double layer below eps L / h (1.1e-12).
TYPED_TEST(BemPrecision, PlaneFarAway) {
  using T = TypeParam;
  const double L = std::is_same_v<T, float> ? 1e3 : 1e4, h = 0.5;
  const Eigen::Matrix3d R = Eigen::AngleAxisd(0.7, Eigen::Vector3d(1, 2, 3).normalized()).toRotationMatrix();
  std::vector<std::array<Eigen::Vector3d, 3>> flat;
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 2; ++j) {
      const Eigen::Vector3d a(i * h, j * h, 0), b((i + 1) * h, j * h, 0), c((i + 1) * h, (j + 1) * h, 0),
          d(i * h, (j + 1) * h, 0);
      flat.push_back({a, b, c});
      flat.push_back({a, c, d});
    }
  const Mesh<T, 2, 3> plane = test::triangle_mesh<T>(
      flat, 1, [&](const Eigen::Vector3d& x) { return Eigen::Vector3d(R * x + Eigen::Vector3d(L, L, L)); });
  const BemModel<T, 3> model({Medium<std::complex<T>>::other(0)}, {{&plane, 0, 0}});
  const FunctionSpace<T, 2, 3> p1(plane, Family::Lagrange, 1);
  auto V = boundary_operator<T>(model, {{&p1}});
  V.add(0, Operator::value, 0, Operator::value, Side::inside, laplace());
  auto K = boundary_operator<T>(model, {{&p1}});
  K.add(0, Operator::value, 0, Operator::value, Side::inside, laplace(KernelPart::normal_y));
  Matrix<T> v, k;
  assemble(V, v);
  assemble(K, k);
  const double ratio = double(k.cwiseAbs().maxCoeff() / v.cwiseAbs().maxCoeff());
  std::printf("%s: the double layer of a plane at %g from the origin, relative to the single layer: %.1e\n",
              std::is_same_v<T, float> ? "float" : "double", L, ratio);
  EXPECT_LT(ratio, double(std::numeric_limits<T>::epsilon()) * L / h);
}

}  // namespace
}  // namespace fe
