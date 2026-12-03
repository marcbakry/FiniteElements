// Tests of the projection onto a cell of fe::Mesh: inverse map, closest points of the cell or of its extension,
// surfaces and lines, robustness of the start (compared with a dense sampling of the cell).

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <random>
#include <utility>
#include <vector>

#include "fe/mesh/mesh.hpp"
#include "fe_test_helpers.hpp"
#include "test_meshes.hpp"

namespace {

using fe::Family;
using fe::Index;
using fe::IndexMatrix;
using fe::Shape;

template <class T>
class MeshProjection : public ::testing::Test {};
TYPED_TEST_SUITE(MeshProjection, fe::test::Scalars);

/// Random points of a reference element (uniform in the box, folded into the simplex).
template <class T, int Dim>
fe::PointMatrix<T, Dim> random_reference_points(Shape shape, int n, std::mt19937& generator) {
  std::uniform_real_distribution<double> uniform(0.05, 0.95);
  fe::PointMatrix<T, Dim> xi(Dim, n);
  for (int j = 0; j < n; ++j) {
    for (int a = 0; a < Dim; ++a) xi(a, j) = T(uniform(generator));
    if (fe::is_simplex(shape)) xi.col(j) /= T(1.05) * std::max(T(1), xi.col(j).sum());
    if (shape == Shape::prism) xi.col(j).template head<2>() /= T(1.05) * std::max(T(1), xi(0, j) + xi(1, j));
    if (shape == Shape::pyramid) xi.col(j).template head<2>() *= T(0.95) * (T(1) - xi(2, j));
  }
  return xi;
}

/// Projects points; returns (xi, projected) and checks that every point converged.
template <class T, int Dim, int SpaceDim>
std::pair<fe::Matrix<T>, fe::Matrix<T>> project(const fe::Mesh<T, Dim, SpaceDim>& mesh, Index cell,
                                                const fe::PointMatrix<T, SpaceDim>& x,
                                                const fe::ProjectionOptions<T>& options = {}) {
  fe::Matrix<T> xi(Dim, x.cols()), projected(SpaceDim, x.cols());
  EXPECT_EQ(mesh.project(cell, x, xi, projected, options), 0);
  return {xi, projected};
}

/// Distance to the closest of the points of a dense lattice of the reference element: an upper bound of the distance
/// to the cell, close to it.
template <class T, int Dim, int SpaceDim>
T sampled_distance(const fe::Mesh<T, Dim, SpaceDim>& mesh, Index cell, const Eigen::Matrix<T, SpaceDim, 1>& x, int steps) {
  std::vector<Eigen::Matrix<T, Dim, 1>> lattice;
  Eigen::Matrix<int, Dim, 1> index = Eigen::Matrix<int, Dim, 1>::Zero();
  while (true) {
    const Eigen::Matrix<T, Dim, 1> point = index.template cast<T>() / T(steps);
    if (!fe::is_simplex(mesh.cell_shape(cell)) || point.sum() <= T(1) + T(1e-6)) lattice.push_back(point);
    int a = 0;
    while (a < Dim && ++index(a) > steps) index(a++) = 0;
    if (a == Dim) break;
  }
  fe::PointMatrix<T, Dim> points(Dim, static_cast<Eigen::Index>(lattice.size()));
  for (std::size_t k = 0; k < lattice.size(); ++k) points.col(static_cast<Eigen::Index>(k)) = lattice[k];
  const fe::Matrix<T> images = mesh.map(cell, points);
  return std::sqrt((images.colwise() - x).colwise().squaredNorm().minCoeff());
}

/// One P2 cell whose nodes are its reference points mapped by `f`.
template <int Dim, int SpaceDim, class T, class F>
fe::Mesh<T, Dim, SpaceDim> curved_cell(Shape shape, int order, F f) {
  const fe::ElementKey key{Family::Lagrange, shape, order, {}};
  const fe::ScalarElement<T, Dim> element(key);
  fe::PointMatrix<T, SpaceDim> nodes(SpaceDim, element.size());
  for (int k = 0; k < element.size(); ++k) nodes.col(k) = f(Eigen::Matrix<T, Dim, 1>(element.dof_points().col(k)));
  fe::Mesh<T, Dim, SpaceDim> mesh(std::move(nodes));
  IndexMatrix cell(element.size(), 1);
  for (int k = 0; k < element.size(); ++k) cell(k, 0) = k;
  mesh.add_cells(key, cell);
  return mesh;
}

/// The projection of points of a cell gives them back: inverse map.
template <class T, int Dim, int SpaceDim>
void check_inverse_map(const fe::Mesh<T, Dim, SpaceDim>& mesh, std::mt19937& generator) {
  const T tol = fe::test::tolerance<T>(1000);
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    const fe::PointMatrix<T, Dim> xi = random_reference_points<T, Dim>(mesh.cell_shape(c), 12, generator);
    const fe::PointMatrix<T, SpaceDim> x = mesh.map(c, xi);
    const auto [found, projected] = project(mesh, c, x);
    EXPECT_LE((found - xi).cwiseAbs().maxCoeff(), tol) << "cell " << c;
    EXPECT_LE((projected - x).cwiseAbs().maxCoeff(), tol) << "cell " << c;
  }
}

}  // namespace

TYPED_TEST(MeshProjection, InverseMap) {
  using T = TypeParam;
  std::mt19937 generator(7);
  // A curved quadrangle, a curved triangle, the tetrahedra of a cube and a curved hexahedron.
  fe::Mesh<T, 2> quads = fe::test::quad_grid<T>(1, 1, 2);
  quads.nodes().col(4) += Eigen::Matrix<T, 2, 1>(T(0.1), T(-0.1));
  quads.nodes().col(7) += Eigen::Matrix<T, 2, 1>(T(0.05), T(0.1));
  fe::Mesh<T, 2> triangles = fe::test::triangle_grid<T>(1, 1, 2);
  triangles.nodes().col(1) += Eigen::Matrix<T, 2, 1>(T(0), T(-0.1));
  fe::Mesh<T, 3> hexahedra = fe::test::hex_grid<T>(1, 2);
  hexahedra.nodes().col(13) += Eigen::Matrix<T, 3, 1>(T(0.1), T(0.05), T(-0.1));
  check_inverse_map(quads, generator);
  check_inverse_map(triangles, generator);
  check_inverse_map(fe::test::kuhn_cube<T>(), generator);
  check_inverse_map(hexahedra, generator);
}

TYPED_TEST(MeshProjection, PrismsAndPyramids) {
  using T = TypeParam;
  const T tol = fe::test::tolerance<T>(1000);
  std::mt19937 generator(11);
  check_inverse_map(fe::test::mixed_3d<T>(), generator);
  for (int p = 1; p <= 2; ++p) {
    SCOPED_TRACE("order " + std::to_string(p));
    check_inverse_map(fe::test::one_cell<T, 3>({Family::Lagrange, Shape::prism, p, {}}), generator);
    check_inverse_map(fe::test::one_cell<T, 3>({Family::Lagrange, Shape::pyramid, p, {}}), generator);
  }
  // Points outside the reference prism and pyramid (the cells are their reference elements).
  const auto identity = [](const Eigen::Matrix<T, 3, 1>& xi) { return xi; };
  const auto prism = curved_cell<3, 3, T>(Shape::prism, 1, identity);
  fe::PointMatrix<T, 3> x(3, 3);
  x << 1, T(0.2), -1,
       1, T(0.2), T(0.3),
       T(0.5), 3, T(0.4);
  auto [xi, projected] = project(prism, 0, x);
  fe::Matrix<T> expected(3, 3);
  expected << T(0.5), T(0.2), 0,
              T(0.5), T(0.2), T(0.3),
              T(0.5), 1, T(0.4);
  EXPECT_LE((xi - expected).cwiseAbs().maxCoeff(), tol);
  EXPECT_LE((projected - expected).cwiseAbs().maxCoeff(), tol);
  // Above the apex, beyond the face x + z = 1, below the base.
  const auto pyramid = curved_cell<3, 3, T>(Shape::pyramid, 1, identity);
  x << 0, 1, T(0.3),
       0, T(0.2), T(0.4),
       2, 1, -1;
  std::tie(xi, projected) = project(pyramid, 0, x);
  expected << 0, T(0.5), T(0.3),
              0, T(0.2), T(0.4),
              1, T(0.5), 0;
  EXPECT_LE((xi - expected).cwiseAbs().maxCoeff(), tol);
  EXPECT_LE((projected - expected).cwiseAbs().maxCoeff(), tol);
}

TYPED_TEST(MeshProjection, ClosestPointsOfTheCell) {
  using T = TypeParam;
  const T tol = fe::test::tolerance<T>(1000);
  const fe::Mesh<T, 2> square = fe::test::quad_grid<T>(1, 1);
  fe::PointMatrix<T, 2> x(2, 4);
  x << 2, 2, -1, T(0.5),
       T(0.5), 3, T(0.3), T(0.5);
  auto [xi, projected] = project(square, 0, x);
  fe::Matrix<T> expected(2, 4);
  expected << 1, 1, 0, T(0.5),
              T(0.5), 1, T(0.3), T(0.5);
  EXPECT_LE((xi - expected).cwiseAbs().maxCoeff(), tol);
  EXPECT_LE((projected - expected).cwiseAbs().maxCoeff(), tol);

  // Lower triangle (0, 0), (1, 0), (1, 1): F(xi) = (xi1 + xi2, xi2).
  const fe::Mesh<T, 2> triangle = fe::test::triangle_grid<T>(1, 1);
  x << 0, 2, 2, T(0.6),
       1, -1, T(0.5), T(0.2);
  std::tie(xi, projected) = project(triangle, 0, x);
  expected << 0, 1, T(0.5), T(0.4),
              T(0.5), 0, T(0.5), T(0.2);  // reference points: on the diagonal, at a vertex, on the edge x = 1, inside
  EXPECT_LE((xi - expected).cwiseAbs().maxCoeff(), tol);
  fe::Matrix<T> closest(2, 4);
  closest << T(0.5), 1, 1, T(0.6),
             T(0.5), 0, T(0.5), T(0.2);
  EXPECT_LE((projected - closest).cwiseAbs().maxCoeff(), tol);
}

TYPED_TEST(MeshProjection, ClosestPointsOfTheExtension) {
  using T = TypeParam;
  const T tol = fe::test::tolerance<T>(1000);
  fe::ProjectionOptions<T> options;
  options.inside = false;
  const fe::Mesh<T, 2> triangle = fe::test::triangle_grid<T>(1, 1);
  fe::PointMatrix<T, 2> x(2, 2);
  x << 0, 3,
       1, -2;
  const auto [xi, projected] = project(triangle, 0, x, options);
  fe::Matrix<T> expected(2, 2);
  expected << -1, 5,
              1, -2;  // F is affine: the extension contains every point
  EXPECT_LE((xi - expected).cwiseAbs().maxCoeff(), tol);
  EXPECT_LE((projected - x).cwiseAbs().maxCoeff(), tol);
}

TYPED_TEST(MeshProjection, SurfacesAndLines) {
  using T = TypeParam;
  const T tol = fe::test::tolerance<T>(1000);
  // Above the centroid of each face of the octahedron, at distance 1/2 along its normal.
  const fe::Mesh<T, 2, 3> octahedron = fe::test::octahedron<T>();
  fe::PointMatrix<T, 2> centroid(2, 1);
  centroid << T(1) / 3, T(1) / 3;
  for (Index c = 0; c < octahedron.num_cells(); ++c) {
    const auto [x, n] = octahedron.normals(c, centroid);
    const fe::PointMatrix<T, 3> above = x + n / T(2);
    const auto [xi, projected] = project(octahedron, c, above);
    EXPECT_LE((xi - centroid).cwiseAbs().maxCoeff(), tol);
    EXPECT_TRUE(fe::test::near((projected - above).norm(), T(0.5), tol));
  }
  // A segment: foot of the perpendicular, or its end (inside), or the extension.
  fe::Mesh<T, 1, 2> segment(fe::PointMatrix<T, 2>::Identity(2, 2) * T(2));
  IndexMatrix ends(2, 1);
  ends << 0, 1;
  segment.add_cells({Family::Lagrange, Shape::line, 1, {}}, ends);  // from (2, 0) to (0, 2)
  fe::PointMatrix<T, 2> x(2, 2);
  x << 2, 4,
       2, -1;
  auto [xi, projected] = project(segment, 0, x);
  EXPECT_LE(std::abs(xi(0, 0) - T(0.5)), tol);  // (1, 1)
  EXPECT_LE(std::abs(xi(0, 1)), tol);           // beyond (2, 0)
  fe::ProjectionOptions<T> outside;
  outside.inside = false;
  std::tie(xi, projected) = project(segment, 0, x, outside);
  EXPECT_LE(std::abs(xi(0, 1) + T(0.75)), tol);  // (3.5, -1.5) on the extended line
}

TYPED_TEST(MeshProjection, ComparedWithADenseSampling) {
  using T = TypeParam;
  const T tol = fe::test::tolerance<T>(1000);
  std::mt19937 generator(11);
  std::uniform_real_distribution<double> uniform(-1.5, 2.5);
  // A parabola y = 1 - (x - 1)^2 from (0, 0) to (2, 0): points on its axis below the focal distance have two closest
  // points, not the apex where the search may start.
  const auto parabola = curved_cell<1, 2, T>(Shape::line, 2, [](const Eigen::Matrix<T, 1, 1>& t) {
    return Eigen::Matrix<T, 2, 1>(T(2) * t(0), T(4) * t(0) * (T(1) - t(0)));
  });
  // A piece of the unit sphere, and a curved quadrangle in the plane.
  const auto sphere = curved_cell<2, 3, T>(Shape::triangle, 2, [](const Eigen::Matrix<T, 2, 1>& s) {
    return Eigen::Matrix<T, 3, 1>(T(1) - s(0) - s(1), s(0), s(1)).normalized();
  });
  const auto quadrangle = curved_cell<2, 2, T>(Shape::quadrangle, 3, [](const Eigen::Matrix<T, 2, 1>& s) {
    return Eigen::Matrix<T, 2, 1>(s(0) + T(0.3) * s(1) * s(1), s(1) + T(0.2) * std::sin(T(3) * s(0)));
  });
  fe::PointMatrix<T, 2> axis(2, 3);
  axis << 1, 1, 1,
          T(0.2), T(-1), T(0.7);
  const auto [t, on_parabola] = project(parabola, 0, axis);
  for (Eigen::Index j = 0; j < 3; ++j) {
    const Eigen::Matrix<T, 2, 1> x = axis.col(j);
    EXPECT_LE((on_parabola.col(j) - x).norm(), sampled_distance(parabola, 0, x, 2000) + tol) << "point " << j;
  }
  for (int j = 0; j < 20; ++j) {
    const Eigen::Matrix<T, 3, 1> x(T(uniform(generator)), T(uniform(generator)), T(uniform(generator)));
    const auto [xi, image] = project(sphere, 0, fe::PointMatrix<T, 3>(x));
    EXPECT_LE((image - x).norm(), sampled_distance(sphere, 0, x, 120) + tol) << "point " << j;
    const Eigen::Matrix<T, 2, 1> y(T(uniform(generator)), T(uniform(generator)));
    const auto [eta, flat] = project(quadrangle, 0, fe::PointMatrix<T, 2>(y));
    EXPECT_LE((flat - y).norm(), sampled_distance(quadrangle, 0, y, 120) + tol) << "point " << j;
  }
}

TYPED_TEST(MeshProjection, VersionThatReturnsItsResult) {
  using T = TypeParam;
  const fe::Mesh<T, 2> square = fe::test::quad_grid<T>(1, 1, 2);
  fe::PointMatrix<T, 2> x(2, 3);
  x << 2, T(0.25), -1,
       T(0.5), T(0.75), -1;
  const auto [xi, points, failures] = square.project(0, x);
  fe::Matrix<T> eta(2, 3), image(2, 3);
  EXPECT_EQ(square.project(0, x, eta, image), failures);
  EXPECT_EQ(failures, 0);
  EXPECT_EQ(xi, eta);
  EXPECT_EQ(points, image);
  fe::ProjectionOptions<T> none;
  none.max_iterations = 0;
  EXPECT_EQ(square.project(0, x, none).failures, 3);
}

TYPED_TEST(MeshProjection, PointsAndFailures) {
  using T = TypeParam;
  // A mesh of points: every point goes to the node.
  fe::PointMatrix<T, 3> nodes = fe::PointMatrix<T, 3>::Random(3, 2);
  fe::Mesh<T, 0, 3> cloud(nodes);
  IndexMatrix single(1, 1);
  single << 1;
  cloud.add_cells({Family::Lagrange, Shape::point, 1, {}}, single);
  const fe::PointMatrix<T, 3> x = fe::PointMatrix<T, 3>::Random(3, 4);
  const auto [xi, projected] = project(cloud, 0, x);
  EXPECT_EQ(xi.rows(), 0);
  for (Eigen::Index j = 0; j < 4; ++j) EXPECT_EQ(projected.col(j), nodes.col(1));
  // Without iterations, no point converges; the counts are returned.
  const fe::Mesh<T, 2> square = fe::test::quad_grid<T>(1, 1, 2);
  fe::ProjectionOptions<T> none;
  none.max_iterations = 0;
  fe::Matrix<T> eta(2, 3), image(2, 3);
  EXPECT_EQ(square.project(0, fe::PointMatrix<T, 2>::Constant(2, 3, T(0.3)), eta, image, none), 3);
  EXPECT_EQ(square.project(0, fe::PointMatrix<T, 2>::Constant(2, 3, T(0.3)), eta, image), 0);
}
