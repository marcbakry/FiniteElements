// Tests of fe::label_longest_edges: vertex 0 of each triangle opposite its longest edge, with the geometry, the
// orientation, the colours and the hanging facets kept, and the shorter closure of conforming refinement.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <string>
#include <utility>
#include <vector>

#include "fe/mesh/mesh.hpp"
#include "fe/mesh/refinement.hpp"
#include "fe_test_helpers.hpp"
#include "test_files.hpp"
#include "test_hanging.hpp"
#include "test_meshes.hpp"

namespace {

using fe::Index;
using fe::Shape;

template <class T>
class MeshLabelLongestEdges : public ::testing::Test {};
TYPED_TEST_SUITE(MeshLabelLongestEdges, fe::test::Scalars);

/// Node of local vertex v of a cell.
template <class T, int Dim, int SpaceDim>
Index vertex_node(const fe::Mesh<T, Dim, SpaceDim>& mesh, Index cell, int v) {
  return mesh.cell_nodes(cell)[mesh.cell_element(cell).entity_dofs(0, v)[0]];
}

/// Length of the edge of a triangle opposite its vertex v.
template <class T, int SpaceDim>
T opposite(const fe::Mesh<T, 2, SpaceDim>& mesh, Index cell, int v) {
  return (mesh.nodes().col(vertex_node(mesh, cell, (v + 1) % 3)) - mesh.nodes().col(vertex_node(mesh, cell, (v + 2) % 3)))
      .norm();
}

TYPED_TEST(MeshLabelLongestEdges, VertexZeroFacesTheLongestEdge) {
  using T = TypeParam;
  // In triangle_grid, vertex 0 is at an angle of 45 degrees: every triangle turns, to face its diagonal
  auto mesh = fe::test::triangle_grid<T>(2, 2);
  EXPECT_EQ(fe::label_longest_edges(mesh), 8);
  for (Index c = 0; c < mesh.num_cells(); ++c)
    for (int v = 1; v < 3; ++v) EXPECT_GT(opposite(mesh, c, 0), opposite(mesh, c, v)) << "cell " << c;
  EXPECT_EQ(fe::label_longest_edges(mesh), 0);
}

TYPED_TEST(MeshLabelLongestEdges, GeometryAndOrientationAreKept) {
  using T = TypeParam;
  const T tol = fe::test::tolerance<T>(1000);
  fe::PointMatrix<T, 2> xi(2, 3);
  xi << T(0.2), T(0.1), T(0.3), T(0.1), T(0.6), T(0.3);
  const fe::PointMatrix<T, 2>& corners = fe::reference_element<T, 2>(Shape::triangle).vertices();
  for (int p = 1; p <= 3; ++p) {
    SCOPED_TRACE("order " + std::to_string(p));
    auto before = fe::test::triangle_grid<T>(2, 1, p);
    fe::test::bend(before);
    before.reverse_orientation(1);
    auto mesh = before.clone();
    EXPECT_EQ(fe::label_longest_edges(mesh), 4);
    for (Index c = 0; c < mesh.num_cells(); ++c) {
      // The old vertex that became vertex 0, and the map of the new reference triangle onto the old one
      int k = 0;
      while (vertex_node(before, c, k) != vertex_node(mesh, c, 0)) ++k;
      for (int v = 0; v < 3; ++v) EXPECT_EQ(vertex_node(mesh, c, v), vertex_node(before, c, (v + k) % 3));
      fe::AffineMap<T, 2, 2> turn;
      turn.origin = corners.col(k);
      turn.jacobian.col(0) = corners.col((k + 1) % 3) - corners.col(k);
      turn.jacobian.col(1) = corners.col((k + 2) % 3) - corners.col(k);
      const fe::PointMatrix<T, 2> old_xi = (turn.jacobian * xi).colwise() + turn.origin;
      EXPECT_LE((mesh.map(c, xi) - before.map(c, old_xi)).norm(), tol) << "cell " << c;
      std::vector<Index> a = fe::test::to_vector(mesh.cell_nodes(c)), b = fe::test::to_vector(before.cell_nodes(c));
      std::sort(a.begin(), a.end());
      std::sort(b.begin(), b.end());
      EXPECT_TRUE(a == b);
      const auto centroid = fe::reference_element<T, 2>(Shape::triangle).centroid();
      EXPECT_EQ(mesh.jacobians(c, centroid)[0].determinant() > 0, before.jacobians(c, centroid)[0].determinant() > 0);
      EXPECT_TRUE(fe::test::near(mesh.measure(c), before.measure(c), tol));
    }
  }
}

TYPED_TEST(MeshLabelLongestEdges, TiesColoursAndOtherCells) {
  using T = TypeParam;
  // Two longest edges, (1, 2) and (0, 2): the second has the smaller nodes, so node 1 becomes vertex 0
  fe::PointMatrix<T, 2> nodes(2, 5);
  nodes << 0, 2, 1, T(-0.5), -1, 0, 0, 3, 2, 1;
  fe::Mesh<T, 2> mesh(nodes);
  fe::IndexMatrix triangle(3, 1), quadrangle(4, 1);
  triangle << 0, 1, 2;
  quadrangle << 0, 2, 3, 4;  // on the other side of the edge (0, 2)
  mesh.add_cells(fe::test::lagrange(Shape::triangle, 1), triangle, {7});
  mesh.add_cells(fe::test::lagrange(Shape::quadrangle, 1), quadrangle, {8});
  mesh.colors(0)[2] = 5;
  Index edge = -1;  // the edge (0, 1) of the triangle
  for (Index e = 0; e < mesh.num_entities(1); ++e)
    if (fe::test::to_vector(mesh.entity_vertices(1, e)) == std::vector<Index>({0, 1})) edge = e;
  ASSERT_GE(edge, 0);
  mesh.colors(1)[edge] = 9;
  EXPECT_EQ(fe::label_longest_edges(mesh), 1);
  EXPECT_TRUE(fe::test::to_vector(mesh.cell_nodes(0)) == std::vector<Index>({1, 2, 0}));
  EXPECT_TRUE(fe::test::to_vector(mesh.cell_nodes(1)) == std::vector<Index>({0, 2, 3, 4}));
  EXPECT_TRUE(std::as_const(mesh).colors() == std::vector<int>({7, 8}));
  EXPECT_EQ(std::as_const(mesh).colors(0)[2], 5);
  for (Index e = 0; e < mesh.num_entities(1); ++e) {
    const bool is_edge = fe::test::to_vector(mesh.entity_vertices(1, e)) == std::vector<Index>({0, 1});
    EXPECT_EQ(std::as_const(mesh).colors(1)[static_cast<std::size_t>(e)], is_edge ? 9 : fe::no_color);
  }
  // No triangle: nothing changes
  auto cubes = fe::test::hex_grid<T>(1);
  EXPECT_EQ(fe::label_longest_edges(cubes), 0);
  auto tetrahedra = fe::test::kuhn_cube<T>();
  EXPECT_EQ(fe::label_longest_edges(tetrahedra), 0);
  auto squares = fe::test::quad_grid<T>(2, 2);
  EXPECT_EQ(fe::label_longest_edges(squares), 0);
}

TYPED_TEST(MeshLabelLongestEdges, HangingFacetsAreKept) {
  using T = TypeParam;
  auto mesh = fe::refine(fe::test::triangle_grid<T>(2, 2), {3}, fe::Conformity::non_conforming).mesh;
  const std::size_t records = fe::test::hanging_facets(mesh).size();
  ASSERT_GT(records, 0u);
  EXPECT_GT(fe::label_longest_edges(mesh), 0);
  EXPECT_EQ(fe::test::hanging_facets(mesh).size(), records);
  fe::test::check_hanging_facets(mesh);
}

TYPED_TEST(MeshLabelLongestEdges, ShorterClosure) {
  using T = TypeParam;
  // With the labels, refining one triangle refines it in 4, the triangle across its diagonal in 2, the one across its
  // right side in 3 and the one across the diagonal of that one in 2: 11 cells for 4
  const auto grid = fe::test::triangle_grid<T>(20, 20);
  auto labelled = grid.clone();
  fe::label_longest_edges(labelled);
  EXPECT_EQ(fe::refine(labelled, {0}, fe::Conformity::conforming).mesh.num_cells(), 800 - 4 + 11);
  std::vector<Index> some;
  for (Index c = 0; c < grid.num_cells(); c += 10) some.push_back(c);
  EXPECT_LT(fe::refine(labelled, some, fe::Conformity::conforming).mesh.num_cells(),
            fe::refine(grid, some, fe::Conformity::conforming).mesh.num_cells());
}

}  // namespace
