// Tests of fe::submesh and fe::submesh_of_colors: the listed cells with their nodes, colours and links.

#include <gtest/gtest.h>

#include <algorithm>
#include <string>
#include <vector>

#include "fe/mesh/mesh.hpp"
#include "fe/mesh/operations.hpp"
#include "fe/mesh/refinement.hpp"
#include "fe_test_helpers.hpp"
#include "test_files.hpp"
#include "test_hanging.hpp"
#include "test_meshes.hpp"

namespace {

using fe::Index;
using fe::test::error_of;

template <class T>
class MeshSubmesh : public ::testing::Test {};
TYPED_TEST_SUITE(MeshSubmesh, fe::test::Scalars);

/// Checks that each cell of a submesh is its source cell: same kind, same nodes at the same places.
template <class T, int Dim, int SpaceDim>
void check_cells(const fe::Mesh<T, Dim, SpaceDim>& mesh, const fe::DerivedMesh<T, Dim, SpaceDim>& sub) {
  ASSERT_EQ(sub.link.cell.size(), static_cast<std::size_t>(sub.mesh.num_cells()));
  ASSERT_EQ(sub.link.node.size(), static_cast<std::size_t>(sub.mesh.num_nodes()));
  EXPECT_TRUE(std::is_sorted(sub.link.node.begin(), sub.link.node.end()));
  EXPECT_TRUE(sub.link.entity.empty());
  for (Index c = 0; c < sub.mesh.num_cells(); ++c) {
    const Index source = sub.link.cell[static_cast<std::size_t>(c)];
    EXPECT_TRUE(sub.mesh.cell_key(c) == mesh.cell_key(source));
    const fe::Span<Index> nodes = sub.mesh.cell_nodes(c);
    for (Index k = 0; k < nodes.size(); ++k) {
      EXPECT_EQ(sub.link.node[static_cast<std::size_t>(nodes[k])], mesh.cell_nodes(source)[k]);
      EXPECT_TRUE(sub.mesh.nodes().col(nodes[k]) == mesh.nodes().col(mesh.cell_nodes(source)[k]));
    }
    EXPECT_EQ(sub.mesh.colors(Dim)[static_cast<std::size_t>(c)], mesh.colors(Dim)[static_cast<std::size_t>(source)]);
  }
}

TYPED_TEST(MeshSubmesh, ListedCells) {
  using T = TypeParam;
  auto mesh = fe::test::quad_grid<T>(3, 2, 2);
  mesh.colors(2) << 1, 2, 3, 4, 5, 6;
  const auto sub = fe::submesh(mesh, {4, 1});  // cells (1, 1) and (1, 0): one edge in common
  EXPECT_EQ(sub.link.cell, (std::vector<Index>{4, 1}));
  EXPECT_EQ(sub.mesh.num_nodes(), 15);
  EXPECT_EQ(sub.mesh.colors(2), (std::vector<int>{5, 2}));
  check_cells(mesh, sub);
  // Mixed shapes and orders
  auto mixed = fe::test::triangle_grid<T>(2, 1, 3);
  const auto two = fe::submesh(mixed, {3, 0});
  check_cells(mixed, two);
  const auto none = fe::submesh(mixed, {});
  EXPECT_EQ(none.mesh.num_cells(), 0);
  EXPECT_EQ(none.mesh.num_nodes(), 0);
}

TYPED_TEST(MeshSubmesh, CellsOfColours) {
  using T = TypeParam;
  auto mesh = fe::test::triangle_grid<T>(2, 2);
  mesh.colors(2) << 1, 2, 5, 2, 7, 5, 1, 2;
  const auto sub = fe::submesh_of_colors(mesh, {2, 5});
  EXPECT_EQ(sub.link.cell, (std::vector<Index>{1, 2, 3, 5, 7}));
  check_cells(mesh, sub);
  EXPECT_EQ(fe::submesh_of_colors(mesh, {9}).mesh.num_cells(), 0);
}

TYPED_TEST(MeshSubmesh, ColoursOfTheEntities) {
  using T = TypeParam;
  auto mesh = fe::test::hex_grid<T>(2, 2);
  for (Index f = 0; f < mesh.num_entities(2); ++f) mesh.colors(2)[f] = static_cast<int>(f);
  for (Index e = 0; e < mesh.num_entities(1); ++e) mesh.colors(1)[e] = static_cast<int>(1000 + e);
  for (Index i = 0; i < mesh.num_nodes(); ++i) mesh.colors(0)[i] = static_cast<int>(5000 + i);
  mesh.color_names(1)[1000] = "edge";
  mesh.color_names(3)[0] = "volume";
  const auto sub = fe::submesh(mesh, {6, 3});
  check_cells(mesh, sub);
  // The faces and edges of the submesh are those of the mesh: same vertices, same colours.
  for (int d = 1; d <= 2; ++d)
    for (Index e = 0; e < sub.mesh.num_entities(d); ++e) {
      std::vector<Index> vertices;
      for (Index v : sub.mesh.entity_vertices(d, e)) vertices.push_back(sub.link.node[static_cast<std::size_t>(v)]);
      std::sort(vertices.begin(), vertices.end());
      Index source = -1;
      for (Index s = 0; s < mesh.num_entities(d) && source < 0; ++s) {
        const fe::Span<Index> w = mesh.entity_vertices(d, s);
        if (std::vector<Index>(w.begin(), w.end()) == vertices) source = s;
      }
      ASSERT_GE(source, 0);
      EXPECT_EQ(sub.mesh.colors(d)[static_cast<std::size_t>(e)], mesh.colors(d)[static_cast<std::size_t>(source)]);
    }
  for (Index i = 0; i < sub.mesh.num_nodes(); ++i)
    EXPECT_EQ(sub.mesh.colors(0)[static_cast<std::size_t>(i)], 5000 + sub.link.node[static_cast<std::size_t>(i)]);
  for (int d = 0; d <= 3; ++d) EXPECT_EQ(sub.mesh.color_names(d), mesh.color_names(d));
}

TYPED_TEST(MeshSubmesh, Errors) {
  using T = TypeParam;
  const auto mesh = fe::test::quad_grid<T>(2, 1);
  EXPECT_NE(error_of([&] { fe::submesh(mesh, {2}); }).find("cell 2 out of range (the mesh has 2 cells)"),
            std::string::npos);
  EXPECT_NE(error_of([&] { fe::submesh(mesh, {-1}); }).find("out of range"), std::string::npos);
  EXPECT_NE(error_of([&] { fe::submesh(mesh, {1, 0, 1}); }).find("cell 1 listed twice"), std::string::npos);
}

TYPED_TEST(MeshSubmesh, KeepsTheHangingFacetsThatStillApply) {
  using T = TypeParam;
  // Square 0 of a 2 x 2 grid refined: cells 0 to 3 are its children, cells 4, 5 and 6 the other squares
  const auto mesh = fe::refine(fe::test::quad_grid<T>(2, 2), {0}, fe::Conformity::non_conforming).mesh;
  const auto all = fe::submesh(mesh, {6, 5, 4, 3, 2, 1, 0});
  EXPECT_FALSE(all.mesh.conforming());
  EXPECT_EQ(fe::test::hanging_facets(all.mesh).size(), 4u);
  fe::test::check_hanging_facets(all.mesh);
  // Cell 4 and the children along its left edge
  const auto right = fe::submesh(mesh, {1, 3, 4});
  EXPECT_EQ(fe::test::hanging_facets(right.mesh).size(), 2u);
  fe::test::check_hanging_facets(right.mesh);
  EXPECT_EQ(right.mesh.neighbours(2, 2).size(), 2);
  // Without the coarse cells, nothing hangs
  EXPECT_TRUE(fe::submesh(mesh, {0, 1, 2, 3}).mesh.conforming());
}

}  // namespace
