// Tests of fe::refine(mesh, cells, Conformity::non_conforming, max_level_difference): the children and the kept cells,
// the hanging facets and the neighbours across them, the level difference, repeated calls, and the colours.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "fe/mesh/mesh.hpp"
#include "fe/mesh/operations.hpp"
#include "fe/mesh/refinement.hpp"
#include "fe_test_helpers.hpp"
#include "test_files.hpp"
#include "test_hanging.hpp"
#include "test_meshes.hpp"

namespace {

using fe::Conformity;
using fe::Index;
using fe::Shape;
using fe::Span;

constexpr Conformity non_conforming = Conformity::non_conforming;

template <class T>
class MeshRefineLocal : public ::testing::Test {};
TYPED_TEST_SUITE(MeshRefineLocal, fe::test::Scalars);

/// Reference points inside every shape of dimension Dim.
template <class T, int Dim>
fe::PointMatrix<T, Dim> inner_points() {
  fe::PointMatrix<T, Dim> xi(Dim, 3);
  if constexpr (Dim == 1)
    xi << T(0.2), T(0.5), T(0.9);
  else if constexpr (Dim == 2)
    xi << T(0.2), T(0.1), T(0.3), T(0.1), T(0.6), T(0.3);
  else
    xi << T(0.1), T(0.3), T(0.2), T(0.2), T(0.1), T(0.2), T(0.3), T(0.2), T(0.2);
  return xi;
}

/// Source cells that a refinement split.
template <class T, int Dim, int SpaceDim>
std::vector<Index> refined(const fe::Refinement<T, Dim, SpaceDim>& r) {
  std::vector<Index> out;
  for (std::size_t c = 0; c < r.parent.size(); ++c)
    if ((c == 0 || r.parent[c] != r.parent[c - 1]) && !r.child[c].jacobian.isIdentity()) out.push_back(r.parent[c]);
  return out;
}

/// Checks a local refinement: each source cell replaced by its 2^Dim children or kept as it is, in the order of the
/// source cells, the children with the geometry of their parent; the source nodes keep their numbers.
template <class T, int Dim, int SpaceDim>
void check_refinement(const fe::Mesh<T, Dim, SpaceDim>& mesh, const fe::Refinement<T, Dim, SpaceDim>& r) {
  const T tol = fe::test::tolerance<T>(4000);
  ASSERT_EQ(r.parent.size(), static_cast<std::size_t>(r.mesh.num_cells()));
  ASSERT_EQ(r.child.size(), r.parent.size());
  for (Index i = 0; i < mesh.num_nodes(); ++i) EXPECT_TRUE(r.mesh.nodes().col(i) == mesh.nodes().col(i)) << "node " << i;
  const fe::PointMatrix<T, Dim> xi = inner_points<T, Dim>();
  std::vector<T> measures(static_cast<std::size_t>(mesh.num_cells()), T(0));
  std::vector<int> count(static_cast<std::size_t>(mesh.num_cells()), 0);
  for (Index c = 0; c < r.mesh.num_cells(); ++c) {
    const Index parent = r.parent[static_cast<std::size_t>(c)];
    if (c > 0) ASSERT_GE(parent, r.parent[static_cast<std::size_t>(c) - 1]);
    EXPECT_TRUE(r.mesh.cell_key(c) == mesh.cell_key(parent));
    const auto& map = r.child[static_cast<std::size_t>(c)];
    const fe::PointMatrix<T, Dim> in_parent = (map.jacobian * xi).colwise() + map.origin;
    EXPECT_LE((r.mesh.map(c, xi) - mesh.map(parent, in_parent)).norm(), tol) << "cell " << c;
    measures[static_cast<std::size_t>(parent)] += r.mesh.measure(c);
    ++count[static_cast<std::size_t>(parent)];
  }
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    const int n = count[static_cast<std::size_t>(c)];
    EXPECT_TRUE(n == 1 || n == (1 << Dim)) << "cell " << c;
    if (n == 1) {
      const auto kept = std::find(r.parent.begin(), r.parent.end(), c) - r.parent.begin();
      EXPECT_TRUE(fe::test::to_vector(r.mesh.cell_nodes(kept)) == fe::test::to_vector(mesh.cell_nodes(c)));
      EXPECT_TRUE(r.child[static_cast<std::size_t>(kept)].jacobian.isIdentity());
    }
    EXPECT_TRUE(fe::test::near(measures[static_cast<std::size_t>(c)], mesh.measure(c), tol)) << "cell " << c;
  }
}

/// Cells across a facet, sorted.
template <class T, int Dim, int SpaceDim>
std::vector<Index> neighbour_cells(const fe::Mesh<T, Dim, SpaceDim>& mesh, Index cell, int facet) {
  std::vector<Index> out;
  for (const fe::CellEntity& other : mesh.neighbours(cell, facet)) out.push_back(other.cell);
  std::sort(out.begin(), out.end());
  return out;
}

/// True if no facet is in more than two cells.
template <class T, int Dim, int SpaceDim>
bool at_most_two_cells_per_facet(const fe::Mesh<T, Dim, SpaceDim>& mesh) {
  for (Index f = 0; f < mesh.num_entities(Dim - 1); ++f)
    if (mesh.entity_cells(Dim - 1, f).size() > 2) return false;
  return true;
}

TYPED_TEST(MeshRefineLocal, QuadranglesWithHangingEdges) {
  using T = TypeParam;
  const auto grid = fe::test::quad_grid<T>(2, 2);
  EXPECT_TRUE(grid.conforming());
  const auto r = fe::refine(grid, {0}, non_conforming);
  check_refinement(grid, r);
  fe::test::check_hanging_facets(r.mesh);
  EXPECT_TRUE(r.parent == std::vector<Index>({0, 0, 0, 0, 1, 2, 3}));
  EXPECT_EQ(r.mesh.num_nodes(), 9 + 5);
  EXPECT_FALSE(r.mesh.conforming());
  EXPECT_EQ(fe::test::hanging_facets(r.mesh).size(), 4u);
  EXPECT_EQ(fe::test::max_depth(r.mesh), 1);
  // Cell 4, the square [1, 2] x [0, 1]: its left edge (facet 2) is covered by the right edges (facet 3) of children
  // 1 and 3 of cell 0
  EXPECT_TRUE(neighbour_cells(r.mesh, 4, 2) == std::vector<Index>({1, 3}));
  for (Index c : {1, 3}) {
    ASSERT_EQ(r.mesh.neighbours(c, 3).size(), 1);
    EXPECT_EQ(r.mesh.neighbours(c, 3)[0].cell, 4);
    EXPECT_EQ(r.mesh.neighbours(c, 3)[0].entity, 2);
  }
  // The children share their inner edges; the boundary: the 8 edges of the grid, 2 of them split
  EXPECT_TRUE(neighbour_cells(r.mesh, 0, 3) == std::vector<Index>({1}));
  EXPECT_EQ(fe::boundary(r.mesh).mesh.num_cells(), 10);
}

TYPED_TEST(MeshRefineLocal, TrianglesAndTetrahedra) {
  using T = TypeParam;
  // Two triangles: the diagonal of the upper one (its facet 2) is covered by two children of the lower one
  const auto square = fe::test::triangle_grid<T>(1, 1);
  const auto r = fe::refine(square, {0}, non_conforming);
  check_refinement(square, r);
  fe::test::check_hanging_facets(r.mesh);
  EXPECT_EQ(r.mesh.num_cells(), 5);
  EXPECT_EQ(fe::test::hanging_facets(r.mesh).size(), 2u);
  EXPECT_EQ(r.mesh.neighbours(4, 2).size(), 2);
  EXPECT_EQ(fe::boundary(r.mesh).mesh.num_cells(), 6);
  // Kuhn cube: tetrahedron 0 has two inner faces, each covered by 4 triangles, and two boundary faces
  const auto cube = fe::test::kuhn_cube<T>();
  const auto t = fe::refine(cube, {0}, non_conforming);
  check_refinement(cube, t);
  fe::test::check_hanging_facets(t.mesh);
  EXPECT_EQ(t.mesh.num_cells(), 8 + 5);
  EXPECT_EQ(fe::test::hanging_facets(t.mesh).size(), 8u);
  EXPECT_EQ(fe::boundary(t.mesh).mesh.num_cells(), 12 - 2 + 8);
  // A surface in space: triangle 3 has two inner edges
  const auto surface = fe::test::lift<3>(fe::test::triangle_grid<T>(2, 1));
  const auto s = fe::refine(surface, {3}, non_conforming);
  check_refinement(surface, s);
  fe::test::check_hanging_facets(s.mesh);
  EXPECT_EQ(fe::test::hanging_facets(s.mesh).size(), 4u);
}

TYPED_TEST(MeshRefineLocal, PrismsAndPyramidsThrow) {
  using T = TypeParam;
  // Even a cell of another shape: the refinement could spread to the prisms and pyramids.
  const auto mixed = fe::test::mixed_3d<T>();
  for (Index c : {0, 6, 7, 8}) {
    EXPECT_THROW(fe::refine(mixed, {c}, non_conforming), std::invalid_argument);
    EXPECT_THROW(fe::refine(mixed, {c}, Conformity::conforming), std::invalid_argument);
  }
}

TYPED_TEST(MeshRefineLocal, Hexahedra) {
  using T = TypeParam;
  const auto grid = fe::test::hex_grid<T>(2);
  const auto r = fe::refine(grid, {0}, non_conforming);
  check_refinement(grid, r);
  fe::test::check_hanging_facets(r.mesh);
  EXPECT_EQ(r.mesh.num_cells(), 15);
  EXPECT_EQ(r.mesh.num_nodes(), 27 + 19);
  // Cell 0 has 3 inner faces, each covered by 4 faces of its children
  EXPECT_EQ(fe::test::hanging_facets(r.mesh).size(), 12u);
  // Cell 8, the cube [1, 2] x [0, 1] x [0, 1]: its face x = 1 (facet 0) is covered by children 1, 3, 5 and 7
  EXPECT_TRUE(neighbour_cells(r.mesh, 8, 0) == std::vector<Index>({1, 3, 5, 7}));
  EXPECT_EQ(fe::boundary(r.mesh).mesh.num_cells(), 24 - 3 + 12);
}

TYPED_TEST(MeshRefineLocal, TwoToOneRule) {
  using T = TypeParam;
  // A row of three squares: cell 0 refined, then its child 1, next to the square [1, 2] x [0, 1] (cell 4)
  const auto row = fe::test::quad_grid<T>(3, 1);
  const auto first = fe::refine(row, {0}, non_conforming);
  ASSERT_EQ(first.mesh.num_cells(), 6);
  const auto balanced = fe::refine(first.mesh, {1}, non_conforming);
  check_refinement(first.mesh, balanced);
  fe::test::check_hanging_facets(balanced.mesh);
  EXPECT_TRUE(refined(balanced) == std::vector<Index>({1, 4}));
  EXPECT_EQ(fe::test::max_depth(balanced.mesh), 1);
  EXPECT_TRUE(refined(fe::refine(first.mesh, {1}, non_conforming, 2)) == std::vector<Index>({1}));
  // No limit: the edge of cell 4 is covered by 3 cells of two levels (cell 7 of the result)
  const auto deep = fe::refine(first.mesh, {1}, non_conforming, -1);
  check_refinement(first.mesh, deep);
  fe::test::check_hanging_facets(deep.mesh);
  EXPECT_TRUE(refined(deep) == std::vector<Index>({1}));
  EXPECT_EQ(fe::test::max_depth(deep.mesh), 2);
  EXPECT_TRUE(neighbour_cells(deep.mesh, 7, 2) == std::vector<Index>({2, 4, 6}));
  // That depth is not made deeper: refining cell 2, next to cell 7, refines cell 7 too; refining cell 0 does not
  EXPECT_TRUE(refined(fe::refine(deep.mesh, {2}, non_conforming)) == std::vector<Index>({2, 7}));
  const auto kept = fe::refine(deep.mesh, {0}, non_conforming);
  EXPECT_TRUE(refined(kept) == std::vector<Index>({0}));
  EXPECT_EQ(fe::test::max_depth(kept.mesh), 2);
  // No level difference: every connected cell
  const auto all = fe::refine(row, {0}, non_conforming, 0);
  EXPECT_EQ(all.mesh.num_cells(), 12);
  EXPECT_TRUE(all.mesh.conforming());
}

TYPED_TEST(MeshRefineLocal, EdgeRuleInThreeDimensions) {
  using T = TypeParam;
  // 2 x 2 x 2 cubes: cell 0 refined, then its child 3, along the edge x = y = 1 of cells 8 and 9 (cubes 1 and 2 of
  // the grid, which share a face with it) and of cell 10 (cube 3, which shares only that edge)
  const auto grid = fe::test::hex_grid<T>(2);
  const auto first = fe::refine(grid, {0}, non_conforming);
  const auto second = fe::refine(first.mesh, {3}, non_conforming);
  check_refinement(first.mesh, second);
  fe::test::check_hanging_facets(second.mesh);
  EXPECT_TRUE(refined(second) == std::vector<Index>({3, 8, 9, 10}));
  EXPECT_EQ(fe::test::max_depth(second.mesh), 1);
  const auto deep = fe::refine(first.mesh, {3}, non_conforming, -1);
  check_refinement(first.mesh, deep);
  fe::test::check_hanging_facets(deep.mesh);
  EXPECT_TRUE(refined(deep) == std::vector<Index>({3}));
  EXPECT_EQ(fe::test::max_depth(deep.mesh), 2);
}

TYPED_TEST(MeshRefineLocal, RepeatedCallsReuseTheHangingNodes) {
  using T = TypeParam;
  // Refining the coarse side of the hanging facets afterwards gives the uniform refinement
  for (int p = 1; p <= 2; ++p) {
    SCOPED_TRACE("order " + std::to_string(p));
    const auto quadrangles = fe::test::quad_grid<T>(2, 1, p);
    const auto q = fe::refine(fe::refine(quadrangles, {0}, non_conforming).mesh, {4}, non_conforming);
    EXPECT_TRUE(q.mesh.conforming());
    EXPECT_EQ(q.mesh.num_nodes(), fe::refine(quadrangles).mesh.num_nodes());
    EXPECT_EQ(fe::boundary(q.mesh).mesh.num_cells(), 12);
    const auto triangles = fe::test::triangle_grid<T>(1, 1, p);
    const auto t = fe::refine(fe::refine(triangles, {0}, non_conforming).mesh, {4}, non_conforming);
    EXPECT_TRUE(t.mesh.conforming());
    EXPECT_EQ(t.mesh.num_nodes(), fe::refine(triangles).mesh.num_nodes());
    const auto hexahedra = fe::test::hex_grid<T>(2, p);
    const auto h = fe::refine(fe::refine(hexahedra, {0}, non_conforming).mesh, {8, 9, 10, 11, 12, 13, 14}, non_conforming);
    EXPECT_TRUE(h.mesh.conforming());
    EXPECT_EQ(h.mesh.num_nodes(), fe::refine(hexahedra).mesh.num_nodes());
    EXPECT_TRUE(at_most_two_cells_per_facet(h.mesh));
  }
  const auto cube = fe::test::kuhn_cube<T>();
  const auto first = fe::refine(cube, {0}, non_conforming);
  const auto second = fe::refine(first.mesh, {8, 9, 10, 11, 12}, non_conforming);
  check_refinement(first.mesh, second);
  EXPECT_TRUE(second.mesh.conforming());
  EXPECT_EQ(second.mesh.num_nodes(), 27);
  EXPECT_TRUE(at_most_two_cells_per_facet(second.mesh));
  // Two levels, then the coarse cell: the depth goes down by one, and the nodes on its edge are shared
  const auto row = fe::test::quad_grid<T>(2, 1);
  const auto deep = fe::refine(fe::refine(row, {0}, non_conforming).mesh, {1}, non_conforming, -1);
  const auto last = fe::refine(deep.mesh, {7}, non_conforming);
  check_refinement(deep.mesh, last);
  fe::test::check_hanging_facets(last.mesh);
  EXPECT_EQ(fe::test::max_depth(last.mesh), 1);
  EXPECT_EQ(last.mesh.num_nodes(), deep.mesh.num_nodes() + 4);
}

/// Checks a mesh of [0, n]^Dim after refinements: no two used nodes at one place, every facet without neighbours on
/// the boundary of the box, and the boundary measure of the box.
template <class T, int Dim>
void check_box(const fe::Mesh<T, Dim>& mesh, int n) {
  const T tol = fe::test::tolerance<T>(1000);
  std::vector<Index> used;
  for (Index c = 0; c < mesh.num_cells(); ++c)
    for (Index node : mesh.cell_nodes(c)) used.push_back(node);
  std::sort(used.begin(), used.end());
  used.erase(std::unique(used.begin(), used.end()), used.end());
  std::sort(used.begin(), used.end(), [&mesh](Index a, Index b) { return mesh.nodes()(0, a) < mesh.nodes()(0, b); });
  for (std::size_t i = 0; i < used.size(); ++i)
    for (std::size_t j = i + 1; j < used.size() && mesh.nodes()(0, used[j]) - mesh.nodes()(0, used[i]) < tol; ++j)
      EXPECT_GT((mesh.nodes().col(used[i]) - mesh.nodes().col(used[j])).norm(), tol)
          << "nodes " << used[i] << " and " << used[j] << " at one place";
  const auto outside = fe::boundary(mesh);
  T measure = 0;
  for (Index f = 0; f < outside.mesh.num_cells(); ++f) {
    measure += outside.mesh.measure(f);
    const Span<Index> nodes = outside.mesh.cell_nodes(f);
    bool on_side = false;
    for (int a = 0; a < Dim; ++a)
      for (T side : {T(0), T(n)}) {
        bool all = true;
        for (Index node : nodes) all = all && std::abs(outside.mesh.nodes()(a, node) - side) < tol;
        on_side = on_side || all;
      }
    EXPECT_TRUE(on_side) << "boundary facet " << f << " inside the box";
  }
  EXPECT_TRUE(fe::test::near(measure, T(2 * Dim) * std::pow(T(n), T(Dim - 1)), tol));
}

TYPED_TEST(MeshRefineLocal, RandomRefinements) {
  using T = TypeParam;
  unsigned state = 12345;
  const auto pick = [&state](const auto& mesh) {
    std::vector<Index> cells;
    for (Index c = 0; c < mesh.num_cells(); ++c) {
      state = state * 1103515245u + 12345u;
      if ((state >> 16) % 5 == 0) cells.push_back(c);
    }
    return cells;
  };
  for (int limit : {1, -1}) {
    SCOPED_TRACE("limit " + std::to_string(limit));
    std::vector<fe::Mesh<T, 2>> planes;
    planes.push_back(fe::test::quad_grid<T>(3, 3));
    planes.push_back(fe::test::triangle_grid<T>(3, 3));
    for (auto& mesh : planes)
      for (int round = 0; round < 4; ++round) {
        auto r = fe::refine(mesh, pick(mesh), non_conforming, limit);
        check_refinement(mesh, r);
        fe::test::check_hanging_facets(r.mesh);
        if (limit == 1) EXPECT_LE(fe::test::max_depth(r.mesh), 1);
        mesh = std::move(r.mesh);
        check_box(mesh, 3);
      }
    std::vector<fe::Mesh<T, 3>> volumes;
    volumes.push_back(fe::test::hex_grid<T>(2));
    volumes.push_back(fe::test::kuhn_cube<T>());
    for (std::size_t v = 0; v < volumes.size(); ++v)
      for (int round = 0; round < 4; ++round) {
        auto& mesh = volumes[v];
        auto r = fe::refine(mesh, pick(mesh), non_conforming, limit);
        check_refinement(mesh, r);
        fe::test::check_hanging_facets(r.mesh);
        if (limit == 1) EXPECT_LE(fe::test::max_depth(r.mesh), 1);
        mesh = std::move(r.mesh);
        check_box(mesh, v == 0 ? 2 : 1);
      }
  }
}

TYPED_TEST(MeshRefineLocal, CurvedCellsKeepTheGeometry) {
  using T = TypeParam;
  for (int p = 1; p <= 3; ++p) {
    SCOPED_TRACE("order " + std::to_string(p));
    auto quadrangles = fe::test::quad_grid<T>(2, 2, p);
    fe::test::bend(quadrangles);
    const auto q = fe::refine(quadrangles, {0, 3}, non_conforming);
    check_refinement(quadrangles, q);
    check_refinement(q.mesh, fe::refine(q.mesh, {8, 9}, non_conforming));
    auto triangles = fe::test::triangle_grid<T>(2, 1, p);
    fe::test::bend(triangles);
    triangles.reverse_orientation(1);
    const auto t = fe::refine(triangles, {1}, non_conforming);
    check_refinement(triangles, t);
    check_refinement(t.mesh, fe::refine(t.mesh, {0, 5}, non_conforming));
    auto hexahedra = fe::test::hex_grid<T>(p == 3 ? 1 : 2, p);
    fe::test::bend(hexahedra);
    check_refinement(hexahedra, fe::refine(hexahedra, {0}, non_conforming));
    auto surface = fe::test::lift<3>(fe::test::triangle_grid<T>(1, 1, p));
    fe::test::bend(surface);
    check_refinement(surface, fe::refine(surface, {0}, non_conforming));
  }
}

TYPED_TEST(MeshRefineLocal, OrientationAndNodeNumbersKeepTheHangingFacets) {
  using T = TypeParam;
  // A grid of 2 x 2 squares whose nodes come after an unused node
  const auto grid = fe::test::quad_grid<T>(2, 2);
  fe::PointMatrix<T, 2> nodes(2, grid.num_nodes() + 1);
  nodes.col(0) << T(-5), T(-5);
  nodes.rightCols(grid.num_nodes()) = grid.nodes();
  fe::Mesh<T, 2> shifted(std::move(nodes));
  fe::IndexMatrix cells(4, 4);
  for (Index c = 0; c < 4; ++c)
    for (Index k = 0; k < 4; ++k) cells(k, c) = grid.cell_nodes(c)[k] + 1;
  shifted.add_cells(grid.cell_key(0), cells);
  auto mesh = fe::refine(shifted, {0}, non_conforming).mesh;
  EXPECT_TRUE(mesh.remove_unused_nodes().front() == 1);
  fe::test::check_hanging_facets(mesh);
  EXPECT_EQ(fe::test::hanging_facets(mesh).size(), 4u);
  EXPECT_TRUE(neighbour_cells(mesh, 4, 2) == std::vector<Index>({1, 3}));
  // Reversed cells: the left edge of cell 4 becomes its facet 3
  mesh.reverse_orientation();
  fe::test::check_hanging_facets(mesh);
  EXPECT_TRUE(neighbour_cells(mesh, 4, 3) == std::vector<Index>({1, 3}));
  EXPECT_EQ(mesh.orient(), 7);
  fe::test::check_hanging_facets(mesh);
  const auto copy = mesh.clone();
  EXPECT_FALSE(copy.conforming());
  fe::test::check_hanging_facets(copy);
  // A reflection reverses the cells too
  mesh.transform(Eigen::DiagonalMatrix<T, 2>(T(-1), T(1)).toDenseMatrix());
  fe::test::check_hanging_facets(mesh);
  EXPECT_EQ(fe::boundary(mesh).mesh.num_cells(), 10);
}

TYPED_TEST(MeshRefineLocal, ColoursListsAndErrors) {
  using T = TypeParam;
  auto grid = fe::test::quad_grid<T>(2, 2);
  grid.colors() << 1, 2, 3, 4;
  // The edge x = 1, 0 <= y <= 1 (nodes 1 and 4), between cells 0 and 1
  Index between = -1;
  for (Index e = 0; e < grid.num_entities(1); ++e)
    if (fe::test::to_vector(grid.entity_vertices(1, e)) == std::vector<Index>({1, 4})) between = e;
  ASSERT_GE(between, 0);
  grid.colors(1)[between] = 7;
  const auto r = fe::refine(grid, {0, 0}, non_conforming);  // listed twice: once
  EXPECT_EQ(r.mesh.num_cells(), 7);
  EXPECT_TRUE(std::as_const(r.mesh).colors() == std::vector<int>({1, 1, 1, 1, 2, 3, 4}));
  // The coarse edge and the two edges that cover it keep its colour; the other edges have none
  int colored = 0;
  for (Index e = 0; e < r.mesh.num_entities(1); ++e) {
    const int color = std::as_const(r.mesh).colors(1)[static_cast<std::size_t>(e)];
    if (color == fe::no_color) continue;
    EXPECT_EQ(color, 7);
    const auto vertices = fe::test::to_vector(r.mesh.entity_vertices(1, e));
    for (Index v : vertices) EXPECT_EQ(r.mesh.nodes()(0, v), T(1));
    ++colored;
  }
  EXPECT_EQ(colored, 3);
  // Nothing listed: the same cells
  const auto none = fe::refine(grid, {}, non_conforming);
  EXPECT_EQ(none.mesh.num_cells(), 4);
  EXPECT_TRUE(none.mesh.conforming());
  EXPECT_THROW(fe::refine(grid, {4}, non_conforming), std::invalid_argument);
  EXPECT_THROW(fe::refine(grid, {-1}, non_conforming), std::invalid_argument);
}

TYPED_TEST(MeshRefineLocal, LinesAndPoints) {
  using T = TypeParam;
  // Lines: nothing hangs, whatever the limit
  fe::PointMatrix<T, 2> nodes(2, 4);
  nodes << 0, 1, 2, 3, 0, 0, 1, 1;
  fe::Mesh<T, 1, 2> wire(nodes);
  fe::IndexMatrix lines(2, 3);
  lines << 0, 1, 2, 1, 2, 3;
  wire.add_cells(fe::test::lagrange(Shape::line, 1), lines);
  for (int limit : {-1, 0, 1}) {
    const auto r = fe::refine(wire, {1}, non_conforming, limit);
    check_refinement(wire, r);
    EXPECT_EQ(r.mesh.num_cells(), 4);
    EXPECT_EQ(r.mesh.num_nodes(), 5);
    EXPECT_TRUE(r.mesh.conforming());
  }
  // Points: no cell changes
  fe::Mesh<T, 0, 2> points(nodes);
  fe::IndexMatrix ids(1, 2);
  ids << 0, 3;
  points.add_cells(fe::test::lagrange(Shape::point, 1), ids);
  const auto p = fe::refine(points, {1}, non_conforming);
  EXPECT_EQ(p.mesh.num_cells(), 2);
  EXPECT_TRUE(p.parent == std::vector<Index>({0, 1}));
}

}  // namespace
