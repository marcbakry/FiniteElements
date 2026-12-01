// Tests of the geometry of the cells of fe::Mesh: map, jacobians and normals, at arbitrary points and at the points of
// quadrature rules (bases kept by the mesh).

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include "fe/mesh/mesh.hpp"
#include "fe/reference/quadrature.hpp"
#include "fe_test_helpers.hpp"
#include "test_meshes.hpp"

namespace {

using fe::Family;
using fe::Index;
using fe::IndexMatrix;
using fe::Shape;

template <class T>
class MeshGeometry : public ::testing::Test {};
TYPED_TEST_SUITE(MeshGeometry, fe::test::Scalars);

/// Coordinates of the nodes of a cell, in its order.
template <class T, int Dim, int SpaceDim>
fe::Matrix<T> coordinates(const fe::Mesh<T, Dim, SpaceDim>& mesh, Index cell) {
  const fe::Span<Index> nodes = mesh.cell_nodes(cell);
  fe::Matrix<T> X(SpaceDim, nodes.size());
  for (Index k = 0; k < nodes.size(); ++k) X.col(k) = mesh.nodes().col(nodes[k]);
  return X;
}

/// True if |a - b| <= tol (1 + |b|) in the Frobenius norm.
template <class A, class B, class T>
bool close(const A& a, const B& b, T tol) {
  return (a - b).norm() <= tol * (T(1) + b.norm());
}

/// The map goes through the nodes: F(points of the element) = coordinates of the nodes.
template <class T, int Dim, int SpaceDim>
void check_interpolation(const fe::Mesh<T, Dim, SpaceDim>& mesh) {
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    const fe::Matrix<T> x = mesh.map(c, mesh.cell_element(c).dof_points());
    EXPECT_TRUE(close(x, coordinates(mesh, c), fe::test::tolerance<T>())) << "cell " << c;
  }
}

/// P2 triangle on the reference triangle, with the node in the middle of edge (1, 2) moved to (a, a).
template <class T>
fe::Mesh<T, 2> curved_triangle(T a) {
  const fe::ElementKey key{Family::Lagrange, Shape::triangle, 2, {}};
  const fe::ScalarElement<T, 2> element(key);
  fe::PointMatrix<T, 2> nodes = element.dof_points();
  for (Eigen::Index k = 0; k < nodes.cols(); ++k)
    if ((nodes.col(k) - Eigen::Matrix<T, 2, 1>(T(0.5), T(0.5))).norm() < T(1e-3)) nodes.col(k).setConstant(a);
  fe::Mesh<T, 2> mesh(std::move(nodes));
  IndexMatrix cell(element.size(), 1);
  for (int k = 0; k < element.size(); ++k) cell(k, 0) = k;
  mesh.add_cells(key, cell);
  return mesh;
}

/// Central differences of the map at points xi, with step h: exact for maps of degree 2 in each direction.
template <class T, int Dim, int SpaceDim>
void check_jacobians(const fe::Mesh<T, Dim, SpaceDim>& mesh, Index cell, const fe::PointMatrix<T, Dim>& xi, T h) {
  const std::vector<fe::Jacobian<T, SpaceDim, Dim>> J = mesh.jacobians(cell, xi);
  ASSERT_EQ(static_cast<Eigen::Index>(J.size()), xi.cols());
  for (int a = 0; a < Dim; ++a) {
    fe::PointMatrix<T, Dim> plus = xi, minus = xi;
    plus.row(a).array() += h;
    minus.row(a).array() -= h;
    const fe::Matrix<T> difference = (mesh.map(cell, plus) - mesh.map(cell, minus)) / (T(2) * h);
    for (Eigen::Index q = 0; q < xi.cols(); ++q)
      EXPECT_TRUE(close(J[static_cast<std::size_t>(q)].col(a), difference.col(q), fe::test::tolerance<T>(1000)));
  }
}

}  // namespace

TYPED_TEST(MeshGeometry, MapGoesThroughTheNodes) {
  using T = TypeParam;
  check_interpolation(fe::test::quad_grid<T>(2, 1, 3));
  check_interpolation(fe::test::triangle_grid<T>(2, 1, 2));
  check_interpolation(fe::test::hex_grid<T>(1, 2));
  check_interpolation(fe::test::kuhn_cube<T>());
  check_interpolation(fe::test::octahedron<T>());
  check_interpolation(curved_triangle<T>(T(0.7)));
}

TYPED_TEST(MeshGeometry, StraightCells) {
  using T = TypeParam;
  const T tol = fe::test::tolerance<T>();
  // Lower triangle (0, 0), (1, 0), (1, 1) of the unit square.
  const fe::Mesh<T, 2> mesh = fe::test::triangle_grid<T>(1, 1);
  fe::PointMatrix<T, 2> xi(2, 3);
  xi << T(1) / 3, 0, T(0.2),
        T(1) / 3, 0, T(0.7);
  const fe::Matrix<T> x = mesh.map(0, xi);
  EXPECT_TRUE(close(x.col(0), (Eigen::Matrix<T, 2, 1>(T(2) / 3, T(1) / 3)), tol));
  EXPECT_TRUE(close(x.col(1), (Eigen::Matrix<T, 2, 1>(0, 0)), tol));
  Eigen::Matrix<T, 2, 2> edges;
  edges << 1, 1,
           0, 1;  // edge vectors v1 - v0 and v2 - v0
  for (const fe::Jacobian<T, 2, 2>& J : mesh.jacobians(0, xi)) EXPECT_TRUE(close(J, edges, tol));
}

TYPED_TEST(MeshGeometry, JacobiansOfCurvedCells) {
  using T = TypeParam;
  fe::PointMatrix<T, 2> xi(2, 3);
  xi << T(0.2), T(0.5), T(0.3),
        T(0.3), T(0.25), T(0.1);
  check_jacobians(curved_triangle<T>(T(0.75)), 0, xi, T(0.125));
  // A biquadratic quadrangle with displaced nodes.
  fe::Mesh<T, 2> quads = fe::test::quad_grid<T>(1, 1, 2);
  quads.nodes().col(4) += Eigen::Matrix<T, 2, 1>(T(0.1), T(-0.2));
  quads.nodes().col(7) += Eigen::Matrix<T, 2, 1>(T(-0.15), T(0.05));
  check_jacobians(quads, 0, xi, T(0.125));
}

TYPED_TEST(MeshGeometry, RulesAndPointsAgree) {
  using T = TypeParam;
  const T tol = fe::test::tolerance<T>();
  const fe::Mesh<T, 2> triangles = fe::test::triangle_grid<T>(2, 1, 2);
  const fe::Mesh<T, 2> quads = fe::test::quad_grid<T>(2, 1, 2);
  for (int order : {2, 5}) {
    const auto& t_rule = fe::quadrature<T, 2>(Shape::triangle, order);
    const auto& q_rule = fe::quadrature<T, 2>(Shape::quadrangle, order);
    for (int pass = 0; pass < 2; ++pass)  // the second pass uses the kept bases
      for (Index c = 0; c < 4; ++c) {
        EXPECT_TRUE(close(triangles.map(c, t_rule), triangles.map(c, t_rule.points()), tol));
        const auto J1 = triangles.jacobians(c, t_rule);
        const auto J2 = triangles.jacobians(c, t_rule.points());
        for (std::size_t q = 0; q < J1.size(); ++q) EXPECT_TRUE(close(J1[q], J2[q], tol));
        if (c < 2) {
          EXPECT_TRUE(close(quads.map(c, q_rule), quads.map(c, q_rule.points()), tol));
          const auto Q1 = quads.jacobians(c, q_rule);
          const auto Q2 = quads.jacobians(c, q_rule.points());
          for (std::size_t q = 0; q < Q1.size(); ++q) EXPECT_TRUE(close(Q1[q], Q2[q], tol));
        }
      }
  }
  // A rule on a face of a tetrahedron: points in the coordinates of the tetrahedron.
  const fe::Mesh<T, 3> cube = fe::test::kuhn_cube<T>();
  const auto& face = fe::entity_quadrature<T, 3>(Shape::tetrahedron, 2, 1, 4);
  for (Index c = 0; c < cube.num_cells(); ++c) EXPECT_TRUE(close(cube.map(c, face), cube.map(c, face.points()), tol));
}

TYPED_TEST(MeshGeometry, AllocatingAndWritingVersionsAgree) {
  using T = TypeParam;
  const fe::Mesh<T, 2, 3> mesh = fe::test::octahedron<T>();
  const auto& rule = fe::quadrature<T, 2>(Shape::triangle, 3);
  fe::Matrix<T> x(3, rule.size()), n(3, rule.size()), y(3, rule.size());
  std::vector<fe::Jacobian<T, 3, 2>> J;
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    mesh.map(c, rule, y);
    EXPECT_EQ(y, mesh.map(c, rule));
    mesh.jacobians(c, rule, J);
    const auto K = mesh.jacobians(c, rule);
    ASSERT_EQ(J.size(), K.size());
    for (std::size_t q = 0; q < J.size(); ++q) EXPECT_EQ(J[q], K[q]);
    mesh.normals(c, rule, x, n);
    const auto [points, normals] = mesh.normals(c, rule);
    EXPECT_EQ(points, x);
    EXPECT_EQ(normals, n);
    EXPECT_EQ(points, y);
  }
}

TYPED_TEST(MeshGeometry, NormalsOfSurfaces) {
  using T = TypeParam;
  const T tol = fe::test::tolerance<T>();
  const fe::Mesh<T, 2, 3> mesh = fe::test::octahedron<T>();
  const auto& rule = fe::quadrature<T, 2>(Shape::triangle, 2);
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    const auto [x, n] = mesh.normals(c, rule.points());
    const auto J = mesh.jacobians(c, rule.points());
    for (Eigen::Index q = 0; q < x.cols(); ++q) {
      EXPECT_TRUE(fe::test::near(n.col(q).norm(), T(1), tol));
      EXPECT_LE(std::abs(n.col(q).dot(J[static_cast<std::size_t>(q)].col(0))), tol);
      EXPECT_LE(std::abs(n.col(q).dot(J[static_cast<std::size_t>(q)].col(1))), tol);
      EXPECT_GT(n.col(q).dot(x.col(q)), T(0)) << "the octahedron is oriented outwards";
      // On the face, n is (sx, sy, sz) / sqrt(3).
      EXPECT_TRUE(close(n.col(q), (x.col(q).array().sign().matrix() / std::sqrt(T(3))).eval(), tol));
    }
  }
}

TYPED_TEST(MeshGeometry, NormalsOfLines) {
  using T = TypeParam;
  const T tol = fe::test::tolerance<T>();
  // Boundary of the unit square, counterclockwise: the normals, to the right of the lines, point outwards.
  fe::PointMatrix<T, 2> corners(2, 4);
  corners << 0, 1, 1, 0,
             0, 0, 1, 1;
  fe::Mesh<T, 1, 2> mesh(std::move(corners));
  IndexMatrix segments(2, 4);
  segments << 0, 1, 2, 3,
              1, 2, 3, 0;
  mesh.add_cells({Family::Lagrange, Shape::line, 1, {}}, segments);
  fe::PointMatrix<T, 1> middle(1, 1);
  middle << T(0.5);
  const std::vector<Eigen::Matrix<T, 2, 1>> expected{{0, -1}, {1, 0}, {0, 1}, {-1, 0}};
  for (Index c = 0; c < 4; ++c) {
    const auto [x, n] = mesh.normals(c, middle);
    EXPECT_TRUE(close(n.col(0), expected[static_cast<std::size_t>(c)], tol));
  }
}

TYPED_TEST(MeshGeometry, NormalsNeedLinesInThePlaneOrSurfacesInSpace) {
  using T = TypeParam;
  const fe::Mesh<T, 2> plane = fe::test::triangle_grid<T>(1, 1);
  fe::PointMatrix<T, 2> xi = fe::PointMatrix<T, 2>::Zero(2, 1);
  EXPECT_THROW(plane.normals(0, xi), std::invalid_argument);
  fe::Mesh<T, 1, 3> wire(fe::PointMatrix<T, 3>::Identity(3, 2));
  IndexMatrix segment(2, 1);
  segment << 0, 1;
  wire.add_cells({Family::Lagrange, Shape::line, 1, {}}, segment);
  EXPECT_THROW(wire.normals(0, fe::PointMatrix<T, 1>::Zero(1, 1)), std::invalid_argument);
  EXPECT_THROW(plane.map(5, xi), std::invalid_argument);
}

TYPED_TEST(MeshGeometry, MeshOfPoints) {
  using T = TypeParam;
  fe::PointMatrix<T, 2> nodes(2, 2);
  nodes << 1, 3,
           2, 4;
  fe::Mesh<T, 0, 2> mesh(std::move(nodes));
  IndexMatrix points(1, 2);
  points << 1, 0;
  mesh.add_cells({Family::Lagrange, Shape::point, 1, {}}, points);
  const fe::PointMatrix<T, 0> xi(0, 3);
  const fe::Matrix<T> x = mesh.map(0, xi);
  for (Eigen::Index q = 0; q < 3; ++q) EXPECT_EQ(x.col(q), (Eigen::Matrix<T, 2, 1>(3, 4)));
  EXPECT_EQ(mesh.jacobians(1, xi).size(), 3u);
  EXPECT_EQ(fe::determinants(mesh.jacobians(1, xi)), fe::Vector<T>::Ones(3));
}

TYPED_TEST(MeshGeometry, ConcurrentUseOfARule) {
  using T = TypeParam;
  const fe::Mesh<T, 3> mesh = fe::test::hex_grid<T>(2, 2);
  const auto& rule = fe::quadrature<T, 3>(Shape::hexahedron, 4);
  std::vector<std::vector<fe::Vector<T>>> results(4);
  std::vector<std::thread> threads;
  for (std::size_t k = 0; k < results.size(); ++k)
    threads.emplace_back([&, k] {
      std::vector<fe::Jacobian<T, 3, 3>> J;
      for (Index c = 0; c < mesh.num_cells(); ++c) {
        mesh.jacobians(c, rule, J);
        results[k].push_back(fe::determinants(J));
      }
    });
  for (std::thread& thread : threads) thread.join();
  for (const auto& result : results) {
    ASSERT_EQ(result.size(), 8u);
    for (const fe::Vector<T>& det : result)
      for (Eigen::Index q = 0; q < det.size(); ++q) EXPECT_TRUE(fe::test::near(det(q), T(1), fe::test::tolerance<T>()));
  }
}
