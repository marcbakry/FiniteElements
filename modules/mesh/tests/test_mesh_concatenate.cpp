// Tests of fe::concatenate: the cells of several meshes in one, the nodes closer than the tolerance merged, the
// colours and names of the merged entities, the links.

#include <gtest/gtest.h>

#include <limits>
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
using fe::test::Warnings;

template <class T>
class MeshConcatenate : public ::testing::Test {};
TYPED_TEST_SUITE(MeshConcatenate, fe::test::Scalars);

/// Number of boundary facets of a mesh.
template <class T, int Dim, int SpaceDim>
Index boundary_facets(const fe::Mesh<T, Dim, SpaceDim>& mesh) {
  Index count = 0;
  for (Index f = 0; f < mesh.num_entities(Dim - 1); ++f) count += mesh.entity_cells(Dim - 1, f).size() == 1;
  return count;
}

/// Two grids of 2 x 1 quadrangles of order p: [0, 2] x [0, 1] and [2, 4] x [0, 1] (shifted by `shift` along x).
template <class T>
std::pair<fe::Mesh<T, 2>, fe::Mesh<T, 2>> two_grids(int p, T shift = T(0)) {
  auto left = fe::test::quad_grid<T>(2, 1, p);
  auto right = fe::test::quad_grid<T>(2, 1, p);
  right.translate(Eigen::Matrix<T, 2, 1>(T(2) + shift, T(0)));
  return {std::move(left), std::move(right)};
}

TYPED_TEST(MeshConcatenate, TouchingSubdomainsBecomeConforming) {
  using T = TypeParam;
  for (int p = 1; p <= 2; ++p) {
    SCOPED_TRACE("order " + std::to_string(p));
    const auto [left, right] = two_grids<T>(p);
    const auto both = fe::concatenate({&left, &right});
    const Index n = left.num_nodes();
    EXPECT_EQ(both.mesh.num_nodes(), 2 * n - (p + 1));
    EXPECT_EQ(both.mesh.num_cells(), 4);
    EXPECT_EQ(both.link.mesh, (std::vector<int>{0, 0, 1, 1}));
    EXPECT_EQ(both.link.cell, (std::vector<Index>{0, 1, 0, 1}));
    EXPECT_TRUE(both.link.entity.empty());
    // Nodes: those of the left grid, then those of the right grid that are not on the common edge (numbers n + j)
    ASSERT_EQ(both.link.node.size(), static_cast<std::size_t>(both.mesh.num_nodes()));
    for (Index i = 0; i < n; ++i) EXPECT_EQ(both.link.node[static_cast<std::size_t>(i)], i);
    for (std::size_t i = static_cast<std::size_t>(n); i < both.link.node.size(); ++i) {
      const Index j = both.link.node[i] - n;
      ASSERT_GE(j, 0);
      EXPECT_TRUE(both.mesh.nodes().col(static_cast<Index>(i)) == right.nodes().col(j));
      EXPECT_GT(right.nodes()(0, j), T(2));
    }
    // One conforming mesh: the common edge is inside.
    EXPECT_EQ(boundary_facets(both.mesh), 10);
    for (Index c = 0; c < 4; ++c) {
      const auto& source = both.link.mesh[static_cast<std::size_t>(c)] == 0 ? left : right;
      const Index sc = both.link.cell[static_cast<std::size_t>(c)];
      for (Index k = 0; k < source.cell_nodes(sc).size(); ++k)
        EXPECT_TRUE(both.mesh.nodes().col(both.mesh.cell_nodes(c)[k]) == source.nodes().col(source.cell_nodes(sc)[k]));
    }
    // A negative tolerance merges nothing: the common edge is twice on the boundary.
    const auto apart = fe::concatenate({&left, &right}, T(-1));
    EXPECT_EQ(apart.mesh.num_nodes(), 2 * n);
    EXPECT_EQ(boundary_facets(apart.mesh), 12);
  }
}

TYPED_TEST(MeshConcatenate, NearNodesMergeInFloatAndDouble) {
  using T = TypeParam;
  // The right grid shifted by 4 machine epsilons of the size of the box: still merged, even in float, where the default
  // tolerance 1e-10 is below the precision.
  const auto [left, right] = two_grids<T>(1, T(16) * std::numeric_limits<T>::epsilon());
  EXPECT_EQ(fe::concatenate({&left, &right}).mesh.num_nodes(), 10);
  const auto [far, away] = two_grids<T>(1, T(1e-3));
  EXPECT_EQ(fe::concatenate({&far, &away}).mesh.num_nodes(), 12);
  EXPECT_EQ(fe::concatenate({&far, &away}, T(1e-2)).mesh.num_nodes(), 10);
}

TYPED_TEST(MeshConcatenate, ColoursAndNames) {
  using T = TypeParam;
  auto [left, right] = two_grids<T>(1);
  left.colors(2) << 1, 2;
  right.colors(2) << 3, 4;
  // Nodes of the common edge: (2, 0) is node 2 of the left grid and node 0 of the right one, (2, 1) nodes 5 and 3.
  left.colors(0)[2] = 10;
  right.colors(0)[0] = 11;  // a different colour: the left one wins, with a warning
  right.colors(0)[3] = 12;  // no colour on the left: the right one is kept
  // The common edge: no colour on the left, 7 on the right; another edge of the right grid
  const auto edge_between = [](const fe::Mesh<T, 2>& mesh, Index a, Index b) {
    for (Index e = 0; e < mesh.num_entities(1); ++e) {
      const fe::Span<Index> v = mesh.entity_vertices(1, e);
      if (v[0] == std::min(a, b) && v[1] == std::max(a, b)) return e;
    }
    return Index(-1);
  };
  right.colors(1)[edge_between(right, 0, 3)] = 7;
  right.colors(1)[edge_between(right, 1, 2)] = 8;
  left.color_names(2)[1] = "left";
  right.color_names(2)[1] = "right";  // the left name wins
  right.color_names(2)[3] = "third";
  Warnings warnings;
  const auto both = fe::concatenate({&left, &right});
  EXPECT_TRUE(warnings.contains("concatenate: 2 merged entities or names differ between the meshes"));
  EXPECT_EQ(both.mesh.colors(2), (std::vector<int>{1, 2, 3, 4}));
  const auto node_at = [&](T x, T y) {
    for (Index i = 0; i < both.mesh.num_nodes(); ++i)
      if (both.mesh.nodes()(0, i) == x && both.mesh.nodes()(1, i) == y) return i;
    return Index(-1);
  };
  EXPECT_EQ(both.mesh.colors(0)[static_cast<std::size_t>(node_at(2, 0))], 10);
  EXPECT_EQ(both.mesh.colors(0)[static_cast<std::size_t>(node_at(2, 1))], 12);
  EXPECT_EQ(both.mesh.colors(1)[static_cast<std::size_t>(edge_between(both.mesh, node_at(2, 0), node_at(2, 1)))], 7);
  EXPECT_EQ(both.mesh.colors(1)[static_cast<std::size_t>(edge_between(both.mesh, node_at(3, 0), node_at(4, 0)))], 8);
  EXPECT_EQ(both.mesh.color_names(2).at(1), "left");
  EXPECT_EQ(both.mesh.color_names(2).at(3), "third");
}

TYPED_TEST(MeshConcatenate, SeveralMeshesAndNone) {
  using T = TypeParam;
  const auto a = fe::test::triangle_grid<T>(1, 1, 2);
  auto b = fe::test::quad_grid<T>(1, 1, 2);
  b.translate(Eigen::Matrix<T, 2, 1>(1, 0));
  auto c = fe::test::triangle_grid<T>(1, 1, 2);
  c.translate(Eigen::Matrix<T, 2, 1>(2, 0));
  const auto all = fe::concatenate({&a, &b, &c});
  EXPECT_EQ(all.link.mesh, (std::vector<int>{0, 0, 1, 2, 2}));
  EXPECT_EQ(all.mesh.num_nodes(), 3 * 9 - 2 * 3);
  EXPECT_EQ(boundary_facets(all.mesh), 8);
  const auto none = fe::concatenate<T, 2, 2>({});
  EXPECT_EQ(none.mesh.num_cells(), 0);
  EXPECT_EQ(none.mesh.num_nodes(), 0);
}

TYPED_TEST(MeshConcatenate, Errors) {
  using T = TypeParam;
  const auto mesh = fe::test::quad_grid<T>(2, 1);
  const std::string message = error_of([&] { fe::concatenate({&mesh}, T(0.5)); });
  EXPECT_NE(message.find("two vertices of cell 0 of mesh 0 are closer than the tolerance"), std::string::npos) << message;
  const fe::Mesh<T, 2>* missing = nullptr;
  const std::string null = error_of([&] { fe::concatenate({&mesh, missing}); });
  EXPECT_NE(null.find("concatenate: mesh 1 is a null pointer"), std::string::npos) << null;
}

TYPED_TEST(MeshConcatenate, KeepsTheHangingFacets) {
  using T = TypeParam;
  // Square 0 of a 2 x 2 grid refined, and its mirror image about x = 2: they share the edges of their coarse cells
  const auto a = fe::refine(fe::test::quad_grid<T>(2, 2), {0}, fe::Conformity::non_conforming).mesh;
  auto b = a.clone();
  b.transform(Eigen::DiagonalMatrix<T, 2>(T(-1), T(1)).toDenseMatrix(), Eigen::Matrix<T, 2, 1>(T(4), T(0)));
  const auto both = fe::concatenate({&a, &b});
  EXPECT_EQ(both.mesh.num_nodes(), 2 * 14 - 3);
  EXPECT_EQ(both.mesh.num_cells(), 14);
  EXPECT_EQ(fe::test::hanging_facets(both.mesh).size(), 8u);
  fe::test::check_hanging_facets(both.mesh);
  int coarse = 0;
  for (fe::Index c = 0; c < both.mesh.num_cells(); ++c)
    for (int k = 0; k < 4; ++k) coarse += both.mesh.neighbours(c, k).size() == 2;
  EXPECT_EQ(coarse, 4);
  EXPECT_EQ(fe::boundary(both.mesh).mesh.num_cells(), 2 * 10 - 4);
}

}  // namespace
