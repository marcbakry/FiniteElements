// Tests of the colours of fe::Mesh: cells, faces, edges and nodes, physical names, writable views, and colours kept
// when the connectivity changes.

#include <gtest/gtest.h>

#include <algorithm>
#include <stdexcept>
#include <type_traits>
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
using fe::test::to_vector;
using std::as_const;

template <class T>
class MeshColors : public ::testing::Test {};
TYPED_TEST_SUITE(MeshColors, fe::test::Scalars);

/// Entity of dimension d with these vertices (node numbers, any order), or -1.
template <class T, int Dim, int SpaceDim>
Index find_entity(const fe::Mesh<T, Dim, SpaceDim>& mesh, int d, std::vector<Index> vertices) {
  std::sort(vertices.begin(), vertices.end());
  for (Index e = 0; e < mesh.num_entities(d); ++e)
    if (to_vector(mesh.entity_vertices(d, e)) == vertices) return e;
  return -1;
}

/// Number of entities of dimension d with colour `color`.
template <class T, int Dim, int SpaceDim>
std::ptrdiff_t count(const fe::Mesh<T, Dim, SpaceDim>& mesh, int d, int color) {
  const std::vector<int>& colors = mesh.colors(d);
  return std::count(colors.begin(), colors.end(), color);
}

}  // namespace

TYPED_TEST(MeshColors, NoColourByDefault) {
  using T = TypeParam;
  const fe::Mesh<T, 3> mesh = fe::test::hex_grid<T>(1, 2);
  EXPECT_EQ(mesh.colors(), std::vector<int>(1, fe::no_color));
  EXPECT_EQ(mesh.colors(3), mesh.colors());
  EXPECT_EQ(mesh.colors(2), std::vector<int>(6, fe::no_color));
  EXPECT_EQ(mesh.colors(1), std::vector<int>(12, fe::no_color));
  EXPECT_EQ(mesh.colors(0), std::vector<int>(27, fe::no_color));  // every node, high-order nodes included
  EXPECT_TRUE(mesh.color_names().empty());
}

TYPED_TEST(MeshColors, ColoursOfEveryDimension) {
  using T = TypeParam;
  fe::Mesh<T, 2> mesh = fe::test::quad_grid<T>(2, 1);
  mesh.colors() << 1, 2;
  const Index edge = find_entity(mesh, 1, {1, 4});  // the edge between the two cells
  ASSERT_GE(edge, 0);
  mesh.colors(1)[edge] = 7;
  mesh.colors(0)[5] = -4;  // any int is a colour
  const fe::Mesh<T, 2>& view = mesh;
  EXPECT_EQ(view.colors(), (std::vector<int>{1, 2}));
  EXPECT_EQ(view.colors(1)[static_cast<std::size_t>(edge)], 7);
  EXPECT_EQ(count(view, 1, fe::no_color), 6);
  EXPECT_EQ(view.colors(0)[5], -4);
  // The colour of a vertex is the colour of its node.
  for (Index v = 0; v < view.num_vertices(); ++v)
    EXPECT_EQ(view.colors(0)[static_cast<std::size_t>(view.vertex_node(v))], view.vertex_node(v) == 5 ? -4 : fe::no_color);
}

TYPED_TEST(MeshColors, WritableViewsHaveAFixedSize) {
  using T = TypeParam;
  fe::Mesh<T, 2> mesh = fe::test::quad_grid<T>(2, 1);
  static_assert(std::is_same_v<decltype(mesh.colors(1)), Eigen::Ref<Eigen::VectorXi>>);
  static_assert(std::is_same_v<decltype(as_const(mesh).colors(1)), const std::vector<int>&>);
  Eigen::Ref<Eigen::VectorXi> edges = mesh.colors(1);
  EXPECT_EQ(edges.size(), mesh.num_entities(1));
  edges.setConstant(3);
  EXPECT_EQ(as_const(mesh).colors(1), std::vector<int>(7, 3));
  mesh.colors(0).setConstant(2);  // through a temporary view
  EXPECT_EQ(as_const(mesh).colors(0), std::vector<int>(6, 2));
  for (int& color : mesh.colors()) color = 8;
  EXPECT_EQ(as_const(mesh).colors(), std::vector<int>(2, 8));
}

TYPED_TEST(MeshColors, ColoursGivenWithTheCells) {
  using T = TypeParam;
  fe::Mesh<T, 2> mesh(fe::PointMatrix<T, 2>::Zero(2, 5));
  IndexMatrix quad(4, 1), tri(3, 2);
  quad << 0, 1, 2, 3;
  tri << 1, 1,
         4, 2,
         2, 3;
  mesh.add_cells({Family::Lagrange, Shape::quadrangle, 1, {}}, quad, {3});
  mesh.add_cells({Family::Lagrange, Shape::triangle, 1, {}}, tri);
  EXPECT_EQ(as_const(mesh).colors(), (std::vector<int>{3, fe::no_color, fe::no_color}));
}

TYPED_TEST(MeshColors, EdgeAndNodeColoursSurviveNewCells) {
  using T = TypeParam;
  fe::Mesh<T, 2> mesh(fe::PointMatrix<T, 2>::Zero(2, 5));
  IndexMatrix quad(4, 1), tri(3, 1);
  quad << 0, 1, 2, 3;
  tri << 1, 4, 2;
  mesh.add_cells({Family::Lagrange, Shape::quadrangle, 1, {}}, quad, {2});
  // Colour every edge of the quadrangle, and node 4 (not used yet).
  for (Index e = 0; e < 4; ++e) mesh.colors(1)[e] = 10 + static_cast<int>(e);
  mesh.colors(0)[4] = 9;
  const std::vector<Index> shared = to_vector(mesh.entity_vertices(1, 3));
  mesh.add_cells({Family::Lagrange, Shape::triangle, 1, {}}, tri, {1});
  ASSERT_EQ(mesh.num_entities(1), 6);
  for (Index e = 0; e < 4; ++e) EXPECT_EQ(mesh.colors(1)[e], 10 + e);
  EXPECT_EQ(mesh.colors(1)[4], fe::no_color);
  EXPECT_EQ(mesh.colors(1)[5], fe::no_color);
  EXPECT_EQ(find_entity(mesh, 1, shared), 3);
  EXPECT_EQ(mesh.colors(0)[4], 9);
  EXPECT_EQ(as_const(mesh).colors(), (std::vector<int>{2, 1}));
}

TYPED_TEST(MeshColors, FaceColoursSurviveNewCells) {
  using T = TypeParam;
  // Three of the six tetrahedra of the cube, then the three others.
  const fe::Mesh<T, 3> cube = fe::test::kuhn_cube<T>();
  fe::Mesh<T, 3> mesh(cube.nodes());
  IndexMatrix first(4, 3), second(4, 3);
  for (Index t = 0; t < 3; ++t)
    for (Index k = 0; k < 4; ++k) {
      first(k, t) = cube.cell_nodes(t)[k];
      second(k, t) = cube.cell_nodes(t + 3)[k];
    }
  mesh.add_cells({Family::Lagrange, Shape::tetrahedron, 1, {}}, first);
  std::vector<std::vector<Index>> coloured;
  for (Index f = 0; f < mesh.num_entities(2); ++f) {
    mesh.colors(2)[f] = 100 + static_cast<int>(f);
    coloured.push_back(to_vector(mesh.entity_vertices(2, f)));
  }
  mesh.add_cells({Family::Lagrange, Shape::tetrahedron, 1, {}}, second);
  EXPECT_EQ(mesh.num_entities(2), 18);
  for (std::size_t f = 0; f < coloured.size(); ++f) {
    const Index e = find_entity(mesh, 2, coloured[f]);
    ASSERT_GE(e, 0);
    EXPECT_EQ(mesh.colors(2)[e], 100 + static_cast<int>(f));
  }
  EXPECT_EQ(count(mesh, 2, fe::no_color), 18 - static_cast<std::ptrdiff_t>(coloured.size()));
}

TYPED_TEST(MeshColors, ColoursSurviveRemoveUnusedNodes) {
  using T = TypeParam;
  fe::PointMatrix<T, 2> nodes(2, 6);
  nodes << 5, 0, 1, 9, 1, 0,
           5, 0, 0, 9, 1, 1;
  fe::Mesh<T, 2> mesh(std::move(nodes));
  IndexMatrix quad(4, 1);
  quad << 1, 2, 4, 5;
  mesh.add_cells({Family::Lagrange, Shape::quadrangle, 1, {}}, quad);
  const Index top = find_entity(mesh, 1, {4, 5});
  mesh.colors(1)[top] = 3;
  mesh.colors(0)[4] = 6;
  mesh.remove_unused_nodes();  // nodes 0 and 3 go: 1, 2, 4, 5 become 0, 1, 2, 3
  const Index moved = find_entity(mesh, 1, {2, 3});
  ASSERT_GE(moved, 0);
  EXPECT_EQ(mesh.colors(1)[moved], 3);
  EXPECT_EQ(count(mesh, 1, 3), 1);
  EXPECT_EQ(as_const(mesh).colors(0), (std::vector<int>{fe::no_color, fe::no_color, 6, fe::no_color}));
}

TYPED_TEST(MeshColors, NamesPerDimension) {
  using T = TypeParam;
  fe::Mesh<T, 3> mesh = fe::test::kuhn_cube<T>();
  mesh.color_names()[1] = "fluid";
  mesh.color_names(2)[1] = "inlet";
  mesh.color_names(0)[1] = "corner";
  const fe::Mesh<T, 3>& view = mesh;
  EXPECT_EQ(view.color_names(3).at(1), "fluid");
  EXPECT_EQ(view.color_names(2).at(1), "inlet");
  EXPECT_EQ(view.color_names(0).at(1), "corner");
  EXPECT_TRUE(view.color_names(1).empty());
}

TYPED_TEST(MeshColors, CloneCopiesTheColours) {
  using T = TypeParam;
  fe::Mesh<T, 2> mesh = fe::test::triangle_grid<T>(1, 1);
  mesh.colors() << 4, 5;
  mesh.colors(1)[2] = 6;
  mesh.colors(0)[3] = 7;
  mesh.color_names()[4] = "left";
  fe::Mesh<T, 2> copy = mesh.clone();
  copy.colors()[0] = 0;
  copy.colors(1)[2] = 0;
  copy.colors(0)[3] = 0;
  copy.color_names()[4] = "changed";
  EXPECT_EQ(as_const(mesh).colors(), (std::vector<int>{4, 5}));
  EXPECT_EQ(mesh.colors(1)[2], 6);
  EXPECT_EQ(mesh.colors(0)[3], 7);
  EXPECT_EQ(mesh.color_names().at(4), "left");
  EXPECT_EQ(copy.colors(1)[2], 0);
}

TYPED_TEST(MeshColors, InvalidDimensionThrows) {
  using T = TypeParam;
  fe::Mesh<T, 2> mesh = fe::test::quad_grid<T>(1, 1);
  EXPECT_THROW(mesh.colors(3), std::invalid_argument);
  EXPECT_THROW(mesh.colors(-1), std::invalid_argument);
  EXPECT_THROW(mesh.color_names(3), std::invalid_argument);
  EXPECT_THROW(as_const(mesh).colors(5), std::invalid_argument);
}
