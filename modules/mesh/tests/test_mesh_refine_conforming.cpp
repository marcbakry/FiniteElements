// Tests of fe::refine(mesh, cells, Conformity::conforming): newest-vertex bisection of triangles, quadrangles split or
// closed by triangles, the conformity and the hierarchy of the result, repeated calls, colours and errors.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "fe/mesh/mesh.hpp"
#include "fe/mesh/operations.hpp"
#include "fe/mesh/refinement.hpp"
#include "fe_test_helpers.hpp"
#include "test_files.hpp"
#include "test_meshes.hpp"

namespace {

using fe::Conformity;
using fe::Index;
using fe::Shape;

constexpr Conformity conforming = Conformity::conforming;

template <class T>
class MeshRefineConforming : public ::testing::Test {};
TYPED_TEST_SUITE(MeshRefineConforming, fe::test::Scalars);

/// Reference points inside every shape of dimension Dim (inside the triangle and the square for Dim = 2).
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

/// Type of a marked tetrahedron in the paper of Arnold, Mukherjee and Pouly: 'u' planar without flag, 'f' planar with
/// flag, 'A' adjacent, 'O' opposite, 'M' mixed.
char type(const fe::detail::TetrahedronMarks& marks) {
  const auto at = [&marks](Index node) {
    return static_cast<std::size_t>(std::find(marks.vertices.begin(), marks.vertices.end(), node) - marks.vertices.begin());
  };
  const Index a = marks.refinement[0], b = marks.refinement[1];
  const std::array<Index, 2>& opposite_a = marks.faces[at(a)];  // in the face (b, c, d)
  const std::array<Index, 2>& opposite_b = marks.faces[at(b)];  // in the face (a, c, d)
  const auto other = [](const std::array<Index, 2>& edge, Index end) { return edge[0] == end ? edge[1] : edge[0]; };
  const bool touch_a = opposite_a[0] == b || opposite_a[1] == b;
  const bool touch_b = opposite_b[0] == a || opposite_b[1] == a;
  if (touch_a && touch_b) {
    if (other(opposite_a, b) == other(opposite_b, a)) return marks.flag ? 'f' : 'u';
    return 'A';
  }
  return touch_a || touch_b ? 'M' : 'O';
}

/// The shape of a tetrahedron of order 1: its sorted edge lengths divided by the largest, rounded to 1e-6.
template <class T>
std::array<long, 6> shape(const fe::Mesh<T, 3>& mesh, Index c) {
  std::array<double, 6> lengths{};
  std::size_t k = 0;
  for (int i = 0; i < 4; ++i)
    for (int j = i + 1; j < 4; ++j)
      lengths[k++] = static_cast<double>((mesh.nodes().col(mesh.cell_nodes(c)[i]) - mesh.nodes().col(mesh.cell_nodes(c)[j])).norm());
  std::sort(lengths.begin(), lengths.end());
  std::array<long, 6> out{};
  for (std::size_t i = 0; i < 6; ++i) out[i] = std::lround(lengths[i] / lengths[5] * 1e6);
  return out;
}

/// Total measure of the boundary of a mesh.
template <class T, int Dim, int SpaceDim>
T boundary_measure(const fe::Mesh<T, Dim, SpaceDim>& mesh) {
  const auto facets = fe::boundary(mesh);
  T measure = 0;
  for (Index f = 0; f < facets.mesh.num_cells(); ++f) measure += facets.mesh.measure(f);
  return measure;
}

/// Checks a conforming refinement: the pieces of each source cell follow each other, positively oriented in it; those
/// of its kind keep its geometry (all of them if `exact`), and then cover it; no facet hangs, and the boundary is that
/// of the source; no two used nodes are at one place.
template <class T, int Dim, int SpaceDim>
void check_conforming(const fe::Mesh<T, Dim, SpaceDim>& mesh, const fe::Refinement<T, Dim, SpaceDim>& r,
                      bool exact = true) {
  const T tol = fe::test::tolerance<T>(4000);
  ASSERT_EQ(r.parent.size(), static_cast<std::size_t>(r.mesh.num_cells()));
  ASSERT_EQ(r.child.size(), r.parent.size());
  for (Index i = 0; i < mesh.num_nodes(); ++i) EXPECT_TRUE(r.mesh.nodes().col(i) == mesh.nodes().col(i)) << "node " << i;
  const fe::PointMatrix<T, Dim> xi = inner_points<T, Dim>();
  std::vector<T> measures(static_cast<std::size_t>(mesh.num_cells()), T(0));
  std::vector<char> other_kind(static_cast<std::size_t>(mesh.num_cells()), 0);
  for (Index c = 0; c < r.mesh.num_cells(); ++c) {
    const Index parent = r.parent[static_cast<std::size_t>(c)];
    if (c > 0) ASSERT_GE(parent, r.parent[static_cast<std::size_t>(c) - 1]);
    const auto& map = r.child[static_cast<std::size_t>(c)];
    EXPECT_GT(map.jacobian.determinant(), T(0)) << "cell " << c;
    measures[static_cast<std::size_t>(parent)] += r.mesh.measure(c);
    const bool same = r.mesh.cell_key(c) == mesh.cell_key(parent);
    if (!same) other_kind[static_cast<std::size_t>(parent)] = 1;
    if (!same && !exact) continue;
    const fe::PointMatrix<T, Dim> in_parent = (map.jacobian * xi).colwise() + map.origin;
    EXPECT_LE((r.mesh.map(c, xi) - mesh.map(parent, in_parent)).norm(), tol) << "cell " << c;
  }
  for (Index c = 0; c < mesh.num_cells(); ++c)
    if (exact || !other_kind[static_cast<std::size_t>(c)])
      EXPECT_TRUE(fe::test::near(measures[static_cast<std::size_t>(c)], mesh.measure(c), tol)) << "cell " << c;
  EXPECT_TRUE(r.mesh.conforming());
  for (Index f = 0; f < r.mesh.num_entities(Dim - 1); ++f) EXPECT_LE(r.mesh.entity_cells(Dim - 1, f).size(), 2);
  // A hanging facet would count twice in the boundary; curved facets are measured by quadrature only to about 1e-9
  EXPECT_TRUE(fe::test::near(boundary_measure(r.mesh), boundary_measure(mesh), std::max(tol, T(1e-6))));
  std::vector<Index> used;
  for (Index c = 0; c < r.mesh.num_cells(); ++c)
    for (Index node : r.mesh.cell_nodes(c)) used.push_back(node);
  std::sort(used.begin(), used.end());
  used.erase(std::unique(used.begin(), used.end()), used.end());
  for (std::size_t i = 0; i < used.size(); ++i)
    for (std::size_t j = i + 1; j < used.size(); ++j)
      EXPECT_GT((r.mesh.nodes().col(used[i]) - r.mesh.nodes().col(used[j])).norm(), tol)
          << "nodes " << used[i] << " and " << used[j] << " at one place";
}

/// Number of cells of a shape.
template <class T, int Dim, int SpaceDim>
Index count(const fe::Mesh<T, Dim, SpaceDim>& mesh, Shape shape) {
  Index n = 0;
  for (Index c = 0; c < mesh.num_cells(); ++c) n += mesh.cell_shape(c) == shape;
  return n;
}

/// The angles of a triangle of order 1, sorted and rounded to 0.01 degree.
template <class T>
std::array<long, 3> angles(const fe::Mesh<T, 2>& mesh, Index c) {
  std::array<long, 3> out{};
  for (int v = 0; v < 3; ++v) {
    const auto a = mesh.nodes().col(mesh.cell_nodes(c)[v]);
    const auto b = mesh.nodes().col(mesh.cell_nodes(c)[(v + 1) % 3]);
    const auto d = mesh.nodes().col(mesh.cell_nodes(c)[(v + 2) % 3]);
    const double cosine = static_cast<double>((b - a).dot(d - a) / ((b - a).norm() * (d - a).norm()));
    out[static_cast<std::size_t>(v)] = std::lround(std::acos(cosine) * 180 / 3.14159265358979323846 * 100);
  }
  std::sort(out.begin(), out.end());
  return out;
}

TYPED_TEST(MeshRefineConforming, TrianglesAreBisectedTwice) {
  using T = TypeParam;
  // One triangle: 4 pieces in the order of the bisections, with a new node as vertex 0
  fe::PointMatrix<T, 2> nodes(2, 3);
  nodes << 0, 1, 0, 0, 0, 1;
  fe::Mesh<T, 2> one(nodes);
  fe::IndexMatrix triangle(3, 1);
  triangle << 0, 1, 2;
  one.add_cells(fe::test::lagrange(Shape::triangle, 1), triangle);
  const auto r = fe::refine(one, {0}, conforming);
  check_conforming(one, r);
  ASSERT_EQ(r.mesh.num_cells(), 4);
  EXPECT_EQ(r.mesh.num_nodes(), 6);
  const std::array<std::array<T, 2>, 4> peaks{{{T(0.5), T(0)}, {T(0.5), T(0)}, {T(0), T(0.5)}, {T(0), T(0.5)}}};
  for (Index c = 0; c < 4; ++c) {
    EXPECT_GE(r.mesh.cell_nodes(c)[0], 3) << "piece " << c;
    EXPECT_EQ(r.child[static_cast<std::size_t>(c)].origin(0), peaks[static_cast<std::size_t>(c)][0]);
    EXPECT_EQ(r.child[static_cast<std::size_t>(c)].origin(1), peaks[static_cast<std::size_t>(c)][1]);
    EXPECT_NEAR(r.child[static_cast<std::size_t>(c)].jacobian.determinant(), T(0.25), fe::test::tolerance<T>());
  }
  // Two triangles of a square: the lower one in 4; the upper one has its diagonal (v0, v1) split, so its refinement
  // edge (the top) too: 3 pieces
  const auto square = fe::test::triangle_grid<T>(1, 1);
  const auto s = fe::refine(square, {0}, conforming);
  check_conforming(square, s);
  EXPECT_EQ(s.mesh.num_cells(), 4 + 3);
  EXPECT_EQ(s.mesh.num_nodes(), 4 + 4);
  // Nothing listed: the same cells
  EXPECT_EQ(fe::refine(square, {}, conforming).mesh.num_cells(), 2);
}

TYPED_TEST(MeshRefineConforming, ClosureFollowsTheRefinementEdges) {
  using T = TypeParam;
  // In triangle_grid, the refinement edge of a lower triangle is its right side, that of an upper triangle its top
  // (square (i, j) has the lower triangle 2 (i + 4 j) and the upper one 2 (i + 4 j) + 1). Refining the lower triangle
  // of square (0, 0) splits its right side, the left side of the upper triangle of square (1, 0), hence the top of that
  // one, the bottom of the lower triangle of square (1, 1), and so on up to the boundary; likewise from its diagonal
  const auto grid = fe::test::triangle_grid<T>(4, 4);
  const auto r = fe::refine(grid, {0}, conforming);
  check_conforming(grid, r);
  std::set<Index> refined;
  for (std::size_t c = 0; c < r.parent.size(); ++c)
    if (!r.child[c].jacobian.isIdentity()) refined.insert(r.parent[c]);
  EXPECT_TRUE(refined == std::set<Index>({0, 1, 3, 10, 13, 20, 23, 30, 8, 11, 18, 21, 28, 31}));
  // Two triangles whose refinement edge is their common diagonal (vertex 0 opposite it): the closure stops there
  fe::PointMatrix<T, 2> nodes(2, 4);
  nodes << 0, 1, 1, 0, 0, 0, 1, 1;
  fe::Mesh<T, 2> square(nodes);
  fe::IndexMatrix cells(3, 2);
  cells << 1, 3, 2, 0, 0, 2;
  square.add_cells(fe::test::lagrange(Shape::triangle, 1), cells);
  const auto t = fe::refine(square, {0}, conforming);
  check_conforming(square, t);
  EXPECT_EQ(t.mesh.num_cells(), 4 + 2);
}

TYPED_TEST(MeshRefineConforming, QuadranglesAreSplitOrClosedByTriangles) {
  using T = TypeParam;
  const auto grid = fe::test::quad_grid<T>(3, 3);
  // The middle square in 4; each of its 4 neighbours closed by 5 triangles around its middle; the corners kept
  const auto r = fe::refine(grid, {4}, conforming);
  check_conforming(grid, r);
  EXPECT_EQ(r.mesh.num_cells(), 4 + 4 * 5 + 4);
  EXPECT_EQ(count(r.mesh, Shape::quadrangle), 8);
  EXPECT_EQ(r.mesh.num_nodes(), 16 + 5 + 4);
  // Cells 1 to 5: the triangles of square 1, [1, 2] x [0, 1], from its bottom counterclockwise; its top is split
  const std::array<std::array<T, 4>, 5> pieces{{{1, 0, 2, 0}, {2, 0, 2, 1}, {2, 1, T(1.5), 1}, {T(1.5), 1, 1, 1}, {1, 1, 1, 0}}};
  for (Index c = 1; c <= 5; ++c) {
    ASSERT_EQ(r.mesh.cell_shape(c), Shape::triangle);
    const auto node = [&](int k) { return r.mesh.nodes().col(r.mesh.cell_nodes(c)[k]); };
    EXPECT_EQ(node(0)(0), T(1.5));
    EXPECT_EQ(node(0)(1), T(0.5));
    const auto& piece = pieces[static_cast<std::size_t>(c - 1)];
    EXPECT_EQ(node(1)(0), piece[0]);
    EXPECT_EQ(node(1)(1), piece[1]);
    EXPECT_EQ(node(2)(0), piece[2]);
    EXPECT_EQ(node(2)(1), piece[3]);
  }
  // The 4 neighbours refined: the middle square has its 4 edges split and gives 4 squares, each corner 6 triangles
  const auto ring = fe::refine(grid, {1, 3, 5, 7}, conforming);
  check_conforming(grid, ring);
  EXPECT_EQ(ring.mesh.num_cells(), 4 * 4 + 4 + 4 * 6);
  EXPECT_EQ(count(ring.mesh, Shape::quadrangle), 20);
}

TYPED_TEST(MeshRefineConforming, TrianglesAndQuadranglesTogether) {
  using T = TypeParam;
  // The square [0, 1]^2 and the triangle (1, 0), (2, 0), (1, 1), whose edge (v0, v2) is the right side of the square
  fe::PointMatrix<T, 2> nodes(2, 5);
  nodes << 0, 1, 1, 0, 2, 0, 0, 1, 1, 0;
  fe::Mesh<T, 2> mixed(nodes);
  fe::IndexMatrix triangle(3, 1), quadrangle(4, 1);
  triangle << 1, 4, 2;
  quadrangle << 0, 1, 2, 3;
  mixed.add_cells(fe::test::lagrange(Shape::triangle, 1), triangle);
  mixed.add_cells(fe::test::lagrange(Shape::quadrangle, 1), quadrangle);
  // The square in 4: the triangle gets 3 pieces
  const auto square = fe::refine(mixed, {1}, conforming);
  check_conforming(mixed, square);
  EXPECT_EQ(square.mesh.num_cells(), 3 + 4);
  // The triangle in 4: the square is closed by 5 triangles
  const auto triangles = fe::refine(mixed, {0}, conforming);
  check_conforming(mixed, triangles);
  EXPECT_EQ(triangles.mesh.num_cells(), 4 + 5);
  EXPECT_EQ(count(triangles.mesh, Shape::quadrangle), 0);
}

TYPED_TEST(MeshRefineConforming, CurvedCells) {
  using T = TypeParam;
  for (int p = 1; p <= 3; ++p) {
    SCOPED_TRACE("order " + std::to_string(p));
    // Bisected triangles keep the geometry exactly
    auto triangles = fe::test::triangle_grid<T>(2, 1, p);
    fe::test::bend(triangles);
    triangles.reverse_orientation(2);
    const auto t = fe::refine(triangles, {1}, conforming);
    check_conforming(triangles, t);
    check_conforming(t.mesh, fe::refine(t.mesh, {0, 3}, conforming));
    // The children of quadrangles too; the triangles that close them interpolate their map
    auto quadrangles = fe::test::quad_grid<T>(2, 2, p);
    const auto straight = fe::refine(quadrangles, {0}, conforming);
    check_conforming(quadrangles, straight);  // parallelograms: exact
    fe::test::bend(quadrangles);
    const auto bent = fe::refine(quadrangles, {0}, conforming);
    check_conforming(quadrangles, bent, false);
    for (Index c = 0; c < bent.mesh.num_cells(); ++c)
      if (bent.mesh.cell_shape(c) == Shape::triangle) {
        EXPECT_TRUE(bent.mesh.cell_key(c) == fe::normalize(fe::test::lagrange(Shape::triangle, p)));
      }
    // Surfaces in space
    auto surface = fe::test::lift<3>(fe::test::triangle_grid<T>(2, 2, p));
    fe::test::bend(surface);
    check_conforming(surface, fe::refine(surface, {3}, conforming));
  }
}

TYPED_TEST(MeshRefineConforming, RepeatedCalls) {
  using T = TypeParam;
  unsigned state = 2024;
  const auto pick = [&state](const auto& mesh) {
    std::vector<Index> cells;
    for (Index c = 0; c < mesh.num_cells(); ++c) {
      state = state * 1103515245u + 12345u;
      if ((state >> 16) % 6 == 0) cells.push_back(c);
    }
    return cells;
  };
  // Newest-vertex bisection gives at most 4 shapes of triangles from each shape it starts with (Sewell, Mitchell):
  // all the triangles of triangle_grid have one shape
  auto triangles = fe::test::triangle_grid<T>(3, 3);
  for (int round = 0; round < 6; ++round) {
    auto r = fe::refine(triangles, pick(triangles), conforming);
    check_conforming(triangles, r);
    triangles = std::move(r.mesh);
  }
  EXPECT_GT(triangles.num_cells(), 100);
  std::set<std::array<long, 3>> shapes;
  for (Index c = 0; c < triangles.num_cells(); ++c) shapes.insert(angles(triangles, c));
  EXPECT_LE(shapes.size(), 4u);
  // Quadrangles, then the triangles that close them
  auto quadrangles = fe::test::quad_grid<T>(3, 3);
  for (int round = 0; round < 5; ++round) {
    auto r = fe::refine(quadrangles, pick(quadrangles), conforming);
    check_conforming(quadrangles, r);
    quadrangles = std::move(r.mesh);
  }
  EXPECT_GT(count(quadrangles, Shape::triangle), 0);
  EXPECT_GT(count(quadrangles, Shape::quadrangle), 0);
  // Two levels composed: the map of each cell is that of its source cell through the two child maps
  const auto mesh = fe::test::triangle_grid<T>(2, 2, 2);
  const auto first = fe::refine(mesh, {1, 4}, conforming);
  const auto second = fe::refine(first.mesh, {0, 2, 5}, conforming);
  const fe::PointMatrix<T, 2> xi = inner_points<T, 2>();
  for (Index g = 0; g < second.mesh.num_cells(); ++g) {
    const Index c = second.parent[static_cast<std::size_t>(g)];
    const auto& a = second.child[static_cast<std::size_t>(g)];
    const auto& b = first.child[static_cast<std::size_t>(c)];
    const fe::PointMatrix<T, 2> in_root = (b.jacobian * ((a.jacobian * xi).colwise() + a.origin)).colwise() + b.origin;
    EXPECT_LE((second.mesh.map(g, xi) - mesh.map(first.parent[static_cast<std::size_t>(c)], in_root)).norm(),
              fe::test::tolerance<T>(4000));
  }
}

TYPED_TEST(MeshRefineConforming, Colours) {
  using T = TypeParam;
  auto grid = fe::test::quad_grid<T>(2, 1);
  grid.colors() << 5, 6;
  // The edge x = 1 (nodes 1 and 4), between the two squares
  Index between = -1;
  for (Index e = 0; e < grid.num_entities(1); ++e)
    if (fe::test::to_vector(grid.entity_vertices(1, e)) == std::vector<Index>({1, 4})) between = e;
  ASSERT_GE(between, 0);
  grid.colors(1)[between] = 7;
  grid.colors(0)[0] = 3;
  const auto r = fe::refine(grid, {0}, conforming);
  check_conforming(grid, r);
  // 4 squares of colour 5, then the 5 triangles of square 1 with its colour
  EXPECT_TRUE(std::as_const(r.mesh).colors() == std::vector<int>({5, 5, 5, 5, 6, 6, 6, 6, 6}));
  EXPECT_EQ(std::as_const(r.mesh).colors(0)[0], 3);
  // The two halves of the coloured edge keep its colour; the edges inside the squares have none
  int colored = 0;
  for (Index e = 0; e < r.mesh.num_entities(1); ++e) {
    const int color = std::as_const(r.mesh).colors(1)[static_cast<std::size_t>(e)];
    if (color == fe::no_color) continue;
    EXPECT_EQ(color, 7);
    for (Index v : r.mesh.entity_vertices(1, e)) EXPECT_EQ(r.mesh.nodes()(0, v), T(1));
    ++colored;
  }
  EXPECT_EQ(colored, 2);
}

TYPED_TEST(MeshRefineConforming, LinesPointsAndErrors) {
  using T = TypeParam;
  fe::PointMatrix<T, 2> nodes(2, 4);
  nodes << 0, 1, 2, 3, 0, 0, 1, 1;
  fe::Mesh<T, 1, 2> wire(nodes);
  fe::IndexMatrix lines(2, 3);
  lines << 0, 1, 2, 1, 2, 3;
  wire.add_cells(fe::test::lagrange(Shape::line, 1), lines);
  const auto w = fe::refine(wire, {1}, conforming);
  EXPECT_EQ(w.mesh.num_cells(), 4);
  EXPECT_EQ(w.mesh.num_nodes(), 5);
  fe::Mesh<T, 0, 2> points(nodes);
  fe::IndexMatrix ids(1, 2);
  ids << 0, 3;
  points.add_cells(fe::test::lagrange(Shape::point, 1), ids);
  EXPECT_EQ(fe::refine(points, {1}, conforming).mesh.num_cells(), 2);
  // Hexahedra throw; with nothing listed, nothing changes
  const auto cubes = fe::test::hex_grid<T>(2);
  EXPECT_THROW(fe::refine(cubes, {0}, conforming), std::invalid_argument);
  EXPECT_EQ(fe::refine(cubes, {}, conforming).mesh.num_cells(), 8);
  // A tetrahedron whose bisection reaches the edges it shares with a hexahedron
  fe::PointMatrix<T, 3> corners(3, 9);
  for (int v = 0; v < 8; ++v) corners.col(v) << T(v & 1), T((v >> 1) & 1), T((v >> 2) & 1);
  corners.col(8) << 2, 0, 0;
  fe::Mesh<T, 3> mixed(corners);
  fe::IndexMatrix cube(8, 1), tetrahedron(4, 1);
  cube << 0, 1, 3, 2, 4, 5, 7, 6;
  tetrahedron << 1, 8, 3, 5;
  mixed.add_cells(fe::test::lagrange(Shape::hexahedron, 1), cube);
  mixed.add_cells(fe::test::lagrange(Shape::tetrahedron, 1), tetrahedron);
  EXPECT_THROW(fe::refine(mixed, {1}, conforming), std::invalid_argument);
  // A mesh with hanging facets, a cell out of range
  const auto hanging = fe::refine(fe::test::quad_grid<T>(2, 1), {0}, Conformity::non_conforming).mesh;
  EXPECT_THROW(fe::refine(hanging, {4}, conforming), std::invalid_argument);
  EXPECT_THROW(fe::refine(fe::test::quad_grid<T>(2, 1), {2}, conforming), std::invalid_argument);
}

TYPED_TEST(MeshRefineConforming, TetrahedraAreBisectedThreeTimes) {
  using T = TypeParam;
  // The reference tetrahedron: the ties between its longest edges (1, 2), (1, 3) and (2, 3) give the refinement edge
  // (1, 2) and a planar marking without flag (type P_u); three bisections give 8 tetrahedra and split its 6 edges,
  // with the 25 edges of figure 7 of the paper, all of type P_u (lemma 3.2)
  fe::PointMatrix<T, 3> nodes(3, 4);
  nodes << 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1;
  fe::Mesh<T, 3> one(nodes);
  fe::IndexMatrix cell(4, 1);
  cell << 0, 1, 2, 3;
  one.add_cells(fe::test::lagrange(Shape::tetrahedron, 1), cell);
  const auto r = fe::refine(one, {0}, conforming);
  check_conforming(one, r);
  EXPECT_EQ(r.mesh.num_cells(), 8);
  EXPECT_EQ(r.mesh.num_nodes(), 10);
  EXPECT_EQ(r.mesh.num_entities(1), 25);
  for (Index c = 0; c < 8; ++c) EXPECT_NEAR(r.mesh.measure(c), T(1) / T(48), fe::test::tolerance<T>());
  const auto& marks = fe::detail::MeshAccess::marks(r.mesh);
  ASSERT_EQ(marks.size(), 8u);
  for (const auto& m : marks) EXPECT_EQ(type(m), 'u');
  // A tetrahedron of the Kuhn cube is of type A, and so are its 8 descendants
  const auto kuhn = fe::submesh(fe::test::kuhn_cube<T>(), {0}).mesh;
  const auto k = fe::refine(kuhn, {0}, conforming);
  check_conforming(kuhn, k);
  EXPECT_EQ(k.mesh.num_cells(), 8);
  for (const auto& m : fe::detail::MeshAccess::marks(k.mesh)) EXPECT_EQ(type(m), 'A');
  // Curved tetrahedra of orders 1 to 3 keep their geometry
  for (int p = 1; p <= 3; ++p) {
    SCOPED_TRACE("order " + std::to_string(p));
    const auto curved = fe::test::one_cell<T, 3>(fe::test::lagrange(Shape::tetrahedron, p));
    check_conforming(curved, fe::refine(curved, {0}, conforming));
  }
}

TYPED_TEST(MeshRefineConforming, ClosureOfTetrahedra) {
  using T = TypeParam;
  // The 6 tetrahedra of the Kuhn cube share their refinement edge, the diagonal: refining one bisects all of them
  const auto cube = fe::test::kuhn_cube<T>();
  const auto r = fe::refine(cube, {0}, conforming);
  check_conforming(cube, r);
  std::set<Index> refined;
  for (std::size_t c = 0; c < r.parent.size(); ++c)
    if (!r.child[c].jacobian.isIdentity()) refined.insert(r.parent[c]);
  EXPECT_EQ(refined.size(), 6u);
  EXPECT_EQ(fe::detail::MeshAccess::marks(r.mesh).size(), static_cast<std::size_t>(r.mesh.num_cells()));
  // Again, from a piece; the hierarchy composes
  const auto again = fe::refine(r.mesh, {3}, conforming);
  check_conforming(r.mesh, again);
}

TYPED_TEST(MeshRefineConforming, RepeatedRefinementOfTetrahedra) {
  using T = TypeParam;
  unsigned state = 7;
  const auto pick = [&state](const auto& mesh) {
    std::vector<Index> cells;
    for (Index c = 0; c < mesh.num_cells(); ++c) {
      state = state * 1103515245u + 12345u;
      if ((state >> 16) % 8 == 0) cells.push_back(c);
    }
    if (cells.empty()) cells.push_back(0);
    return cells;
  };
  // The Kuhn cube: congruent tetrahedra of type A, whose descendants have at most 36 shapes (section 4 of the paper)
  auto cube = fe::test::kuhn_cube<T>();
  for (int round = 0; round < 5; ++round) {
    auto r = fe::refine(cube, pick(cube), conforming);
    check_conforming(cube, r);
    cube = std::move(r.mesh);
  }
  EXPECT_GT(cube.num_cells(), 200);
  std::set<std::array<long, 6>> shapes;
  for (Index c = 0; c < cube.num_cells(); ++c) shapes.insert(shape(cube, c));
  EXPECT_LE(shapes.size(), 36u);
  // A mesh refined uniformly first (red refinement: no marks, so they are made anew)
  auto red = fe::refine(fe::test::kuhn_cube<T>()).mesh;
  EXPECT_TRUE(fe::detail::MeshAccess::marks(red).empty());
  for (int round = 0; round < 3; ++round) {
    auto r = fe::refine(red, pick(red), conforming);
    check_conforming(red, r);
    red = std::move(r.mesh);
  }
}

TYPED_TEST(MeshRefineConforming, MarksOfTetrahedra) {
  using T = TypeParam;
  const auto refined = fe::refine(fe::test::kuhn_cube<T>(), {0}, conforming).mesh;
  const std::size_t n = fe::detail::MeshAccess::marks(refined).size();
  ASSERT_EQ(n, static_cast<std::size_t>(refined.num_cells()));
  // Kept by clone, submesh and concatenate; lost by non-conforming refinement
  EXPECT_EQ(fe::detail::MeshAccess::marks(refined.clone()).size(), n);
  EXPECT_EQ(fe::detail::MeshAccess::marks(fe::submesh(refined, {0, 2, 4}).mesh).size(), 3u);
  auto moved = refined.clone();
  moved.translate(Eigen::Matrix<T, 3, 1>(T(3), T(0), T(0)));
  EXPECT_EQ(fe::detail::MeshAccess::marks(fe::concatenate({&refined, &moved}).mesh).size(), 2 * n);
  EXPECT_TRUE(fe::detail::MeshAccess::marks(fe::refine(refined, {0}, Conformity::non_conforming).mesh).empty());
  // Reversed cells keep their marks, which follow the nodes
  auto reversed = refined.clone();
  reversed.reverse_orientation();
  const auto a = fe::refine(refined, {1}, conforming);
  const auto b = fe::refine(reversed, {1}, conforming);
  EXPECT_EQ(a.mesh.num_cells(), b.mesh.num_cells());
  EXPECT_EQ(a.mesh.num_nodes(), b.mesh.num_nodes());
  // A mesh with marked and unmarked tetrahedra (apart) is marked anew, and stays conforming
  auto far = fe::test::kuhn_cube<T>();
  far.translate(Eigen::Matrix<T, 3, 1>(T(3), T(0), T(0)));
  const auto joined = fe::concatenate({&refined, &far}).mesh;
  EXPECT_EQ(fe::detail::MeshAccess::marks(joined).size(), n);
  const auto r = fe::refine(joined, {joined.num_cells() - 1}, conforming);
  check_conforming(joined, r);
  EXPECT_EQ(fe::detail::MeshAccess::marks(r.mesh).size(), static_cast<std::size_t>(r.mesh.num_cells()));
}

}  // namespace
