// Tests of the measures, sizes and quality indicators of the cells of fe::Mesh.

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

#include "fe/mesh/mesh.hpp"
#include "fe_test_helpers.hpp"
#include "test_meshes.hpp"

namespace {

using fe::CellSize;
using fe::Family;
using fe::Index;
using fe::IndexMatrix;
using fe::Quality;
using fe::Shape;

template <class T>
class MeshMeasures : public ::testing::Test {};
TYPED_TEST_SUITE(MeshMeasures, fe::test::Scalars);

/// One cell of order 1 with these vertices.
template <class T, int Dim, int SpaceDim>
fe::Mesh<T, Dim, SpaceDim> single_cell(Shape shape, const fe::PointMatrix<T, SpaceDim>& vertices) {
  fe::Mesh<T, Dim, SpaceDim> mesh(vertices);
  IndexMatrix cell(vertices.cols(), 1);
  for (Eigen::Index k = 0; k < vertices.cols(); ++k) cell(k, 0) = k;
  mesh.add_cells({Family::Lagrange, shape, 1, {}}, cell);
  return mesh;
}

/// Equilateral triangle of side 2 and regular tetrahedron of side 2 sqrt(2).
template <class T>
fe::PointMatrix<T, 2> equilateral() {
  fe::PointMatrix<T, 2> v(2, 3);
  v << 0, 2, 1,
       0, 0, std::sqrt(T(3));
  return v;
}
template <class T>
fe::PointMatrix<T, 3> regular_tetrahedron() {
  fe::PointMatrix<T, 3> v(3, 4);
  v << 1, -1, 1, -1,
       1, 1, -1, -1,
       1, -1, -1, 1;  // positively oriented
  return v;
}

/// Sum of the measures of the cells.
template <class T, int Dim, int SpaceDim>
T total_measure(const fe::Mesh<T, Dim, SpaceDim>& mesh) {
  T total = T(0);
  for (Index c = 0; c < mesh.num_cells(); ++c) total += mesh.measure(c);
  return total;
}

}  // namespace

TYPED_TEST(MeshMeasures, StraightCells) {
  using T = TypeParam;
  const T tol = fe::test::tolerance<T>();
  const fe::Mesh<T, 2> quads = fe::test::quad_grid<T>(2, 1, 2);
  for (Index c = 0; c < quads.num_cells(); ++c) EXPECT_TRUE(fe::test::near(quads.measure(c), T(1), tol));
  const fe::Mesh<T, 2> triangles = fe::test::triangle_grid<T>(2, 2, 3);
  for (Index c = 0; c < triangles.num_cells(); ++c) EXPECT_TRUE(fe::test::near(triangles.measure(c), T(0.5), tol));
  const fe::Mesh<T, 3> tetrahedra = fe::test::kuhn_cube<T>();  // positively and negatively oriented cells
  for (Index c = 0; c < tetrahedra.num_cells(); ++c)
    EXPECT_TRUE(fe::test::near(tetrahedra.measure(c), T(1) / T(6), tol));
  EXPECT_TRUE(fe::test::near(total_measure(fe::test::hex_grid<T>(2, 2)), T(8), tol));
  // The faces of the octahedron are equilateral triangles of side sqrt(2).
  const fe::Mesh<T, 2, 3> surface = fe::test::octahedron<T>();
  EXPECT_TRUE(fe::test::near(total_measure(surface), T(4) * std::sqrt(T(3)), tol));
  // A wire of lengths 5 and 2, and points.
  fe::PointMatrix<T, 3> points(3, 3);
  points << 0, 3, 3,
            0, 4, 4,
            0, 0, 2;
  fe::Mesh<T, 1, 3> wire(points);
  IndexMatrix segments(2, 2);
  segments << 0, 1,
              1, 2;
  wire.add_cells({Family::Lagrange, Shape::line, 1, {}}, segments);
  EXPECT_TRUE(fe::test::near(wire.measure(0), T(5), tol));
  EXPECT_TRUE(fe::test::near(wire.measure(1), T(2), tol));
  fe::Mesh<T, 0, 3> cloud(points);
  IndexMatrix single(1, 1);
  single << 2;
  cloud.add_cells({Family::Lagrange, Shape::point, 1, {}}, single);
  EXPECT_EQ(cloud.measure(0), T(1));
  EXPECT_EQ(cloud.size(0), T(0));
}

TYPED_TEST(MeshMeasures, CurvedCells) {
  using T = TypeParam;
  // P2 triangle on the reference triangle whose edge (1, 2) bulges to (r, r), r = sqrt(2) / 2: the area is
  // 1/2 + (2/3) (sqrt(2) - 1), the triangle plus a parabolic segment.
  const fe::ElementKey key{Family::Lagrange, Shape::triangle, 2, {}};
  const fe::ScalarElement<T, 2> element(key);
  fe::PointMatrix<T, 2> nodes = element.dof_points();
  for (Eigen::Index k = 0; k < nodes.cols(); ++k)
    if ((nodes.col(k) - Eigen::Matrix<T, 2, 1>(T(0.5), T(0.5))).norm() < T(1e-3)) nodes.col(k).setConstant(std::sqrt(T(2)) / 2);
  fe::Mesh<T, 2> mesh(std::move(nodes));
  IndexMatrix cell(element.size(), 1);
  for (int k = 0; k < element.size(); ++k) cell(k, 0) = k;
  mesh.add_cells(key, cell);
  EXPECT_TRUE(fe::test::near(mesh.measure(0), T(0.5) + T(2) / T(3) * (std::sqrt(T(2)) - T(1)), fe::test::tolerance<T>()));
  // Its diameter uses every node: the bulging node is at distance 1 from the origin, like vertices 1 and 2.
  EXPECT_TRUE(fe::test::near(mesh.size(0), std::sqrt(T(2)), fe::test::tolerance<T>()));
}

TYPED_TEST(MeshMeasures, CellsInSpace) {
  using T = TypeParam;
  const T tol = fe::test::tolerance<T>();
  // A unit square rotated in space, and a triangle of area 3 in space.
  fe::PointMatrix<T, 3> square(3, 4);
  const T c = std::sqrt(T(0.5));
  square << 0, c, c, 0,
            0, c, c, 0,
            0, 0, 1, 1;
  square.row(1) *= T(-1);
  EXPECT_TRUE(fe::test::near((single_cell<T, 2, 3>(Shape::quadrangle, square).measure(0)), T(1), tol));
  fe::PointMatrix<T, 3> triangle(3, 3);
  triangle << 0, 2, 0,
              0, 0, 0,
              1, 1, 4;
  EXPECT_TRUE(fe::test::near((single_cell<T, 2, 3>(Shape::triangle, triangle).measure(0)), T(3), tol));
}

TYPED_TEST(MeshMeasures, Sizes) {
  using T = TypeParam;
  const T tol = fe::test::tolerance<T>();
  const fe::Mesh<T, 2> square = fe::test::quad_grid<T>(1, 1);
  EXPECT_TRUE(fe::test::near(square.size(0), std::sqrt(T(2)), tol));  // diameter by default
  EXPECT_TRUE(fe::test::near(square.size(0, CellSize::min_edge), T(1), tol));
  EXPECT_TRUE(fe::test::near(square.size(0, CellSize::equivalent), T(1), tol));
  const fe::Mesh<T, 2> triangle = fe::test::triangle_grid<T>(1, 1);
  EXPECT_TRUE(fe::test::near(triangle.size(0, CellSize::min_edge), T(1), tol));
  EXPECT_TRUE(fe::test::near(triangle.size(0, CellSize::equivalent), std::sqrt(T(0.5)), tol));
  const fe::Mesh<T, 3> cube = fe::test::hex_grid<T>(1);
  EXPECT_TRUE(fe::test::near(cube.size(0), std::sqrt(T(3)), tol));
  EXPECT_TRUE(fe::test::near(cube.size(0, CellSize::equivalent), T(1), tol));
}

TYPED_TEST(MeshMeasures, QualityOfIdealCells) {
  using T = TypeParam;
  const T tol = fe::test::tolerance<T>();
  for (Quality q : {Quality::scaled_jacobian, Quality::mean_ratio, Quality::edge_ratio, Quality::radius_ratio}) {
    EXPECT_TRUE(fe::test::near((single_cell<T, 2, 2>(Shape::triangle, equilateral<T>()).quality(q)(0)), T(1), tol));
    EXPECT_TRUE(fe::test::near((single_cell<T, 3, 3>(Shape::tetrahedron, regular_tetrahedron<T>()).quality(q)(0)), T(1), tol));
    // In space too.
    fe::PointMatrix<T, 3> lifted = fe::PointMatrix<T, 3>::Ones(3, 3);
    lifted.topRows(2) = equilateral<T>();
    EXPECT_TRUE(fe::test::near((single_cell<T, 2, 3>(Shape::triangle, lifted).quality(q)(0)), T(1), tol));
  }
  for (Quality q : {Quality::scaled_jacobian, Quality::mean_ratio, Quality::edge_ratio}) {
    EXPECT_TRUE(fe::test::near(fe::test::quad_grid<T>(1, 1, 2).quality(q)(0), T(1), tol));
    EXPECT_TRUE(fe::test::near(fe::test::hex_grid<T>(1, 2).quality(q)(0), T(1), tol));
  }
}

TYPED_TEST(MeshMeasures, PrismsAndPyramids) {
  using T = TypeParam;
  const T tol = fe::test::tolerance<T>(100);
  const fe::Mesh<T, 3> mesh = fe::test::mixed_3d<T>();
  for (Index c = 0; c < 6; ++c) EXPECT_TRUE(fe::test::near(mesh.measure(c), T(1) / T(6), tol)) << "pyramid " << c;
  EXPECT_TRUE(fe::test::near(mesh.measure(6), T(1), tol));
  EXPECT_TRUE(fe::test::near(mesh.measure(7), T(0.5), tol));
  EXPECT_TRUE(fe::test::near(mesh.measure(8), T(1) / T(6), tol));
  const fe::Vector<T> scaled = mesh.quality(Quality::scaled_jacobian);
  for (Index c = 0; c < mesh.num_cells(); ++c) EXPECT_TRUE(fe::test::near(scaled(c), T(1), tol)) << "cell " << c;
  // The pyramids have edges 1 and sqrt(3) / 2.
  EXPECT_TRUE(fe::test::near(mesh.quality(Quality::edge_ratio)(0), std::sqrt(T(3)) / T(2), tol));
  EXPECT_THROW(mesh.quality(Quality::mean_ratio), std::invalid_argument);
  EXPECT_THROW(mesh.quality(Quality::radius_ratio), std::invalid_argument);
  // The ideal prism: an equilateral triangle of side 2, height 2.
  fe::PointMatrix<T, 3> vertices(3, 6);
  vertices.topLeftCorner(2, 3) = equilateral<T>();
  vertices.topRightCorner(2, 3) = equilateral<T>();
  vertices.row(2) << 0, 0, 0, 2, 2, 2;
  const auto prism = single_cell<T, 3, 3>(Shape::prism, vertices);
  EXPECT_TRUE(fe::test::near(prism.measure(0), T(2) * std::sqrt(T(3)), tol));
  for (Quality q : {Quality::scaled_jacobian, Quality::mean_ratio, Quality::edge_ratio})
    EXPECT_TRUE(fe::test::near(prism.quality(q)(0), T(1), tol));
  // Twice as high: each corner gives diag(2, 2, 4), whose mean ratio is 3 * 16^(2/3) / 24 = 2^(2/3) / 2.
  vertices.row(2) << 0, 0, 0, 4, 4, 4;
  const auto tall = single_cell<T, 3, 3>(Shape::prism, vertices);
  EXPECT_TRUE(fe::test::near(tall.quality(Quality::mean_ratio)(0), std::cbrt(T(4)) / T(2), tol));
  // A bent pyramid of order 2 keeps a positive measure.
  const auto pyramid = fe::test::one_cell<T, 3>({Family::Lagrange, Shape::pyramid, 2, {}});
  EXPECT_GT(pyramid.measure(0), T(0));
}

TYPED_TEST(MeshMeasures, QualityOfDistortedAndInvertedCells) {
  using T = TypeParam;
  const T tol = fe::test::tolerance<T>(1000);
  // Right isosceles triangle: mean ratio sqrt(3)/2, radius ratio 2 (sqrt(2) - 1), edge ratio 1/sqrt(2).
  const fe::Mesh<T, 2> right = fe::test::triangle_grid<T>(1, 1);
  EXPECT_TRUE(fe::test::near(right.quality(Quality::mean_ratio)(0), std::sqrt(T(3)) / T(2), tol));
  EXPECT_TRUE(fe::test::near(right.quality(Quality::radius_ratio)(0), T(2) * (std::sqrt(T(2)) - T(1)), tol));
  EXPECT_TRUE(fe::test::near(right.quality(Quality::edge_ratio)(0), std::sqrt(T(0.5)), tol));
  // Rectangle 2 x 1: corners diag(2, 1), mean ratio 2 * 2 / 5; constant Jacobian.
  fe::PointMatrix<T, 2> rectangle(2, 4);
  rectangle << 0, 2, 2, 0,
               0, 0, 1, 1;
  const auto box = single_cell<T, 2, 2>(Shape::quadrangle, rectangle);
  EXPECT_TRUE(fe::test::near(box.quality(Quality::mean_ratio)(0), T(0.8), tol));
  EXPECT_TRUE(fe::test::near(box.quality(Quality::edge_ratio)(0), T(0.5), tol));
  EXPECT_TRUE(fe::test::near(box.quality(Quality::scaled_jacobian)(0), T(1), tol));
  // Trapezoid: the Jacobian varies, from 1 to 3 (bottom side 1, top side 3, height 1... affine in x).
  fe::PointMatrix<T, 2> trapezoid(2, 4);
  trapezoid << 0, 1, 2, -1,
               0, 0, 1, 1;
  EXPECT_TRUE(fe::test::near((single_cell<T, 2, 2>(Shape::quadrangle, trapezoid).quality(Quality::scaled_jacobian)(0)),
                             T(1) / T(3), tol));
  // An inverted (clockwise) triangle.
  fe::PointMatrix<T, 2> clockwise = equilateral<T>();
  clockwise.col(1).swap(clockwise.col(2));
  const auto inverted = single_cell<T, 2, 2>(Shape::triangle, clockwise);
  EXPECT_TRUE(fe::test::near(inverted.quality(Quality::scaled_jacobian)(0), T(-1), tol));
  EXPECT_TRUE(fe::test::near(inverted.quality(Quality::mean_ratio)(0), T(-1), tol));
  EXPECT_TRUE(fe::test::near(inverted.quality(Quality::radius_ratio)(0), T(1), tol));  // orientation does not matter
  // The radius ratio needs simplices.
  EXPECT_THROW(box.quality(Quality::radius_ratio), std::invalid_argument);
  // Both versions agree.
  const fe::Mesh<T, 2> grid = fe::test::triangle_grid<T>(2, 2);
  fe::Vector<T> out(grid.num_cells());
  grid.quality(Quality::mean_ratio, out);
  EXPECT_EQ(out, grid.quality(Quality::mean_ratio));
}
