// Tests of fe::extrude: points into lines, lines into quadrangles, quadrangles into hexahedra, in layers, with the
// orders of the cells and the order along the direction, and the colours of the swept entities.

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "fe/mesh/mesh.hpp"
#include "fe/mesh/operations.hpp"
#include "fe/mesh/refinement.hpp"
#include "fe/reference/reference_element.hpp"
#include "fe_test_helpers.hpp"
#include "test_files.hpp"
#include "test_hanging.hpp"
#include "test_meshes.hpp"

namespace {

using fe::Index;
using fe::Shape;
using fe::test::error_of;

template <class T>
class MeshExtrude : public ::testing::Test {};
TYPED_TEST_SUITE(MeshExtrude, fe::test::Scalars);

/// Determinant of the Jacobian at the centroid of a cell (Dim = SpaceDim).
template <class T, int Dim>
T centroid_determinant(const fe::Mesh<T, Dim>& mesh, Index cell) {
  return mesh.jacobians(cell, fe::reference_element<T, Dim>(mesh.cell_shape(cell)).centroid())[0].determinant();
}

TYPED_TEST(MeshExtrude, LinesIntoQuadrangles) {
  using T = TypeParam;
  const T tol = fe::test::tolerance<T>(1000);
  // Three lines along x, extruded to their left (+y) in two layers: positive quadrangles
  fe::PointMatrix<T, 2> nodes(2, 4);
  nodes << 0, 1, 2, 3, 0, 0, 0, 0;
  fe::Mesh<T, 1, 2> line(nodes);
  fe::IndexMatrix cells(2, 3);
  cells << 0, 1, 2, 1, 2, 3;
  line.add_cells(fe::test::lagrange(Shape::line, 1), cells);
  const fe::Mesh<T, 2> strip = fe::extrude<2>(line, Eigen::Matrix<T, 2, 1>(0, 2), 2);
  ASSERT_EQ(strip.num_cells(), 6);
  EXPECT_EQ(strip.num_nodes(), 12);
  T area = T(0);
  for (Index c = 0; c < strip.num_cells(); ++c) {
    EXPECT_GT(centroid_determinant(strip, c), T(0));
    area += strip.measure(c);
  }
  EXPECT_TRUE(fe::test::near(area, T(6), tol));
  // Cell 3: layer 1, source cell 0, the square [0, 1] x [1, 2]
  const fe::Span<Index> square = strip.cell_nodes(3);
  EXPECT_TRUE(strip.nodes().col(square[0]) == (Eigen::Matrix<T, 2, 1>(0, 1)));
  EXPECT_TRUE(strip.nodes().col(square[2]) == (Eigen::Matrix<T, 2, 1>(1, 2)));
  // Extruded out of the plane, in space
  const fe::Mesh<T, 2, 3> wall = fe::extrude<3>(line, Eigen::Matrix<T, 3, 1>(0, 0, 1), 1, 2);
  EXPECT_TRUE(wall.cell_key(0) == fe::normalize(fe::test::lagrange(Shape::quadrangle, fe::Orders{1, 2})));
  EXPECT_EQ(wall.num_nodes(), 12);
  for (Index c = 0; c < wall.num_cells(); ++c) EXPECT_TRUE(fe::test::near(wall.measure(c), T(1), tol));
}

TYPED_TEST(MeshExtrude, QuadranglesIntoHexahedra) {
  using T = TypeParam;
  const T tol = fe::test::tolerance<T>(1000);
  for (int p = 1; p <= 2; ++p)
    for (int order = 1; order <= 3; order += 2) {
      SCOPED_TRACE("order " + std::to_string(p) + ", " + std::to_string(order) + " along the direction");
      auto plate = fe::test::quad_grid<T>(2, 1, p);
      fe::test::bend(plate);
      const fe::Mesh<T, 3> slab = fe::extrude<3>(plate, Eigen::Matrix<T, 3, 1>(0, 0, 3), 3, order);
      ASSERT_EQ(slab.num_cells(), 6);
      EXPECT_EQ(slab.num_nodes(), plate.num_nodes() * (3 * order + 1));
      EXPECT_TRUE(slab.cell_key(0) == fe::normalize(fe::test::lagrange(Shape::hexahedron, fe::Orders{p, p, order})));
      T volume = T(0), area = T(0);
      for (Index c = 0; c < slab.num_cells(); ++c) {
        EXPECT_GT(centroid_determinant(slab, c), T(0));
        volume += slab.measure(c);
      }
      for (Index c = 0; c < plate.num_cells(); ++c) area += plate.measure(c);
      EXPECT_TRUE(fe::test::near(volume, T(3) * area, tol));
      // Cell layer * 2 + c is cell c of the plate between z = layer and z = layer + 1: same map at the same xi.
      fe::Matrix<T> xi(3, 2);
      xi << T(0.2), T(0.7), T(0.6), T(0.1), T(0.3), T(0.9);
      for (Index c = 0; c < slab.num_cells(); ++c) {
        const fe::Matrix<T> x = slab.map(c, xi);
        const fe::Matrix<T> y = plate.map(c % 2, xi.topRows(2));
        for (int j = 0; j < 2; ++j) {
          EXPECT_TRUE(fe::test::near(x(0, j), y(0, j), tol));
          EXPECT_TRUE(fe::test::near(x(1, j), y(1, j), tol));
          EXPECT_TRUE(fe::test::near(x(2, j), T(c / 2) + xi(2, j), tol));
        }
      }
    }
}

TYPED_TEST(MeshExtrude, TrianglesIntoPrisms) {
  using T = TypeParam;
  const T tol = fe::test::tolerance<T>(1000);
  for (int p = 1; p <= 3; ++p) {
    SCOPED_TRACE("order " + std::to_string(p));
    auto plate = fe::test::triangle_grid<T>(2, 1, p);
    fe::test::bend(plate);
    const fe::Mesh<T, 3> slab = fe::extrude<3>(plate, Eigen::Matrix<T, 3, 1>(0, 0, 2), 2, p);
    ASSERT_EQ(slab.num_cells(), 8);
    EXPECT_EQ(slab.num_nodes(), plate.num_nodes() * (2 * p + 1));
    EXPECT_TRUE(slab.cell_key(0) == fe::normalize(fe::test::lagrange(Shape::prism, p)));
    T volume = T(0), area = T(0);
    for (Index c = 0; c < slab.num_cells(); ++c) {
      EXPECT_GT(centroid_determinant(slab, c), T(0));
      volume += slab.measure(c);
    }
    for (Index c = 0; c < plate.num_cells(); ++c) area += plate.measure(c);
    EXPECT_TRUE(fe::test::near(volume, T(2) * area, tol));
    // Cell layer * 4 + c is cell c of the plate between z = layer and z = layer + 1.
    fe::Matrix<T> xi(3, 2);
    xi << T(0.2), T(0.5), T(0.6), T(0.1), T(0.3), T(0.9);
    for (Index c = 0; c < slab.num_cells(); ++c) {
      const fe::Matrix<T> x = slab.map(c, xi);
      const fe::Matrix<T> y = plate.map(c % 4, xi.topRows(2));
      for (int j = 0; j < 2; ++j) {
        EXPECT_TRUE(fe::test::near(x(0, j), y(0, j), tol));
        EXPECT_TRUE(fe::test::near(x(1, j), y(1, j), tol));
        EXPECT_TRUE(fe::test::near(x(2, j), T(c / 4) + xi(2, j), tol));
      }
    }
    // Conforming: no face is shared by more than two prisms.
    for (Index f = 0; f < slab.num_entities(2); ++f) EXPECT_LE(slab.entity_cells(2, f).size(), 2);
  }
}

TYPED_TEST(MeshExtrude, PointsIntoLines) {
  using T = TypeParam;
  fe::PointMatrix<T, 1> nodes(1, 2);
  nodes << 0, 5;
  fe::Mesh<T, 0, 1> points(nodes);
  fe::IndexMatrix cells(1, 2);
  cells << 0, 1;
  points.add_cells(fe::test::lagrange(Shape::point, 1), cells, {4, 6});
  points.color_names(0)[4] = "four";
  const fe::Mesh<T, 1, 2> lines = fe::extrude<2>(points, Eigen::Matrix<T, 2, 1>(0, 3), 3, 2);
  ASSERT_EQ(lines.num_cells(), 6);
  EXPECT_EQ(lines.num_nodes(), 14);
  EXPECT_EQ(lines.colors(1), (std::vector<int>{4, 6, 4, 6, 4, 6}));
  EXPECT_EQ(lines.colors(0)[0], 4);  // the source points keep their colours
  EXPECT_EQ(lines.colors(0)[1], 6);
  EXPECT_EQ(fe::test::count(lines.colors(0), fe::no_color), 12);
  EXPECT_EQ(lines.color_names(1).at(4), "four");
  for (Index c = 0; c < lines.num_cells(); ++c)
    EXPECT_TRUE(fe::test::near(lines.measure(c), T(1), fe::test::tolerance<T>(100)));
}

TYPED_TEST(MeshExtrude, NodesOfTheElementAlongTheDirection) {
  using T = TypeParam;
  const T tol = fe::test::tolerance<T>(1000);
  // Gauss-Lobatto quadrangle of order 4: the levels along the direction are its points, so the map is affine there.
  const fe::ElementKey gll{fe::Family::Lagrange, Shape::quadrangle, 4, {fe::NodeFamily::gauss_lobatto, {}}};
  const auto plate = fe::test::lift<3>(fe::test::one_cell<T, 2>(gll));
  const fe::Mesh<T, 3> slab = fe::extrude<3>(plate, Eigen::Matrix<T, 3, 1>(0, 0, 2), 2, 4);
  EXPECT_EQ(slab.cell_key(0).options.nodes, fe::NodeFamily::gauss_lobatto);
  fe::Matrix<T> xi(3, 3);
  xi << T(0.3), T(0.3), T(0.3), T(0.6), T(0.6), T(0.6), T(0), T(0.37), T(1);
  const fe::Matrix<T> x = slab.map(1, xi);
  for (int j = 0; j < 3; ++j) EXPECT_TRUE(fe::test::near(x(2, j), T(1) + xi(2, j), tol));
  EXPECT_TRUE((x.col(1).template head<2>() - x.col(0).template head<2>()).norm() <= tol);
}

TYPED_TEST(MeshExtrude, ColoursOfTheSweptEntities) {
  using T = TypeParam;
  auto plate = fe::test::quad_grid<T>(2, 1);
  plate.colors(2) << 1, 2;
  // The edge from (0, 0) to (1, 0) and the vertex (2, 1)
  Index bottom = -1;
  for (Index e = 0; e < plate.num_entities(1); ++e)
    if (plate.entity_vertices(1, e)[0] == 0 && plate.entity_vertices(1, e)[1] == 1) bottom = e;
  ASSERT_GE(bottom, 0);
  plate.colors(1)[bottom] = 7;
  plate.colors(0)[5] = 9;
  plate.color_names(2)[1] = "one";
  plate.color_names(1)[7] = "seven";
  plate.color_names(0)[9] = "nine";
  const fe::Mesh<T, 3> slab = fe::extrude<3>(plate, Eigen::Matrix<T, 3, 1>(0, 0, 2), 2);
  EXPECT_EQ(slab.colors(3), (std::vector<int>{1, 2, 1, 2}));
  // Faces swept by the edge: y = 0, 0 < x < 1, in both layers; vertical edges swept by the vertex: x = 2, y = 1.
  for (Index f = 0; f < slab.num_entities(2); ++f) {
    bool swept = true;
    for (Index v : slab.entity_vertices(2, f)) swept = swept && slab.nodes()(1, v) == T(0) && slab.nodes()(0, v) <= T(1);
    EXPECT_EQ(slab.colors(2)[static_cast<std::size_t>(f)], swept ? 7 : fe::no_color) << "face " << f;
  }
  for (Index e = 0; e < slab.num_entities(1); ++e) {
    const fe::Span<Index> v = slab.entity_vertices(1, e);
    const bool vertical = slab.nodes()(2, v[0]) != slab.nodes()(2, v[1]);
    const bool swept = vertical && slab.nodes()(0, v[0]) == T(2) && slab.nodes()(1, v[0]) == T(1);
    EXPECT_EQ(slab.colors(1)[static_cast<std::size_t>(e)], swept ? 9 : fe::no_color) << "edge " << e;
  }
  // The nodes of the first level keep their colours, the others have none.
  EXPECT_EQ(slab.colors(0)[5], 9);
  EXPECT_EQ(fe::test::count(slab.colors(0), 9), 1);
  EXPECT_EQ(slab.color_names(3).at(1), "one");
  EXPECT_EQ(slab.color_names(2).at(7), "seven");
  EXPECT_EQ(slab.color_names(1).at(9), "nine");
  EXPECT_EQ(slab.color_names(0).at(9), "nine");
}

TYPED_TEST(MeshExtrude, Errors) {
  using T = TypeParam;
  const Eigen::Matrix<T, 3, 1> up(0, 0, 1);
  const auto expect = [](const std::string& message, const std::string& expected) {
    EXPECT_NE(message.find(expected), std::string::npos) << message;
  };
  expect(error_of([&] { fe::extrude<3>(fe::test::triangle_grid<T>(1, 1), up, 1, 2); }), "a prism has a single order");
  fe::Mesh<T, 2> serendipity(fe::test::quad_grid<T>(1, 1, 2).nodes());
  fe::IndexMatrix cell(8, 1);
  cell << 0, 2, 8, 6, 1, 5, 7, 3;
  serendipity.add_cells(fe::test::serendipity(Shape::quadrangle, 2), cell);
  expect(error_of([&] { fe::extrude<3>(serendipity, up, 1); }), "serendipity cells of order 2 or more");
  const auto plate = fe::test::quad_grid<T>(1, 1);
  expect(error_of([&] { fe::extrude<3>(plate, up, 0); }), "0 layers");
  expect(error_of([&] { fe::extrude<3>(plate, up, 1, 0); }), "order 0 along the direction");
  expect(error_of([&] { fe::extrude<3>(plate, Eigen::Matrix<T, 3, 1>::Zero().eval(), 1); }), "the direction is zero");
}

TYPED_TEST(MeshExtrude, HangingEdgesBecomeHangingFaces) {
  using T = TypeParam;
  // Square 0 of a row of two refined, then 2 layers along z: cell 4 of each layer (cells 4 and 9) has its face x = 1
  // (facet 0) covered by two cells of the layer
  const auto squares = fe::refine(fe::test::quad_grid<T>(2, 1), {0}, fe::Conformity::non_conforming).mesh;
  const auto cubes = fe::extrude<3>(squares, Eigen::Matrix<T, 3, 1>(T(0), T(0), T(1)), 2);
  EXPECT_FALSE(cubes.conforming());
  EXPECT_EQ(fe::test::hanging_facets(cubes).size(), 4u);
  fe::test::check_hanging_facets(cubes);
  EXPECT_EQ(cubes.neighbours(4, 0).size(), 2);
  EXPECT_EQ(cubes.neighbours(9, 0).size(), 2);
  EXPECT_EQ(fe::boundary(cubes).mesh.num_cells(), 2 * 9 + 2 * 5);
}

}  // namespace
