// Tests of fe::refine (every cell): the children of each cell, their geometry (the map of their parent), the hierarchy,
// the conformity of the result, the new nodes and the colours.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

#include "fe/mesh/mesh.hpp"
#include "fe/mesh/refinement.hpp"
#include "fe_test_helpers.hpp"
#include "test_files.hpp"
#include "test_meshes.hpp"

namespace {

using fe::Index;
using fe::Shape;

template <class T>
class MeshRefine : public ::testing::Test {};
TYPED_TEST_SUITE(MeshRefine, fe::test::Scalars);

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

/// Number of facets of a mesh in one cell only.
template <class T, int Dim, int SpaceDim>
Index boundary_facets(const fe::Mesh<T, Dim, SpaceDim>& mesh) {
  Index count = 0;
  for (Index f = 0; f < mesh.num_entities(Dim - 1); ++f) count += mesh.entity_cells(Dim - 1, f).size() == 1;
  return count;
}

/// Checks a refinement of every cell: 2^Dim children per cell, of the kind of their parent, positively oriented in it,
/// with its geometry (the same map at the same points); the source nodes keep their numbers; the result is conforming.
template <class T, int Dim, int SpaceDim>
void check_refinement(const fe::Mesh<T, Dim, SpaceDim>& mesh, const fe::Refinement<T, Dim, SpaceDim>& r) {
  constexpr int children = 1 << Dim;
  const T tol = fe::test::tolerance<T>(4000);
  ASSERT_EQ(r.mesh.num_cells(), children * mesh.num_cells());
  ASSERT_EQ(r.parent.size(), static_cast<std::size_t>(r.mesh.num_cells()));
  ASSERT_EQ(r.child.size(), static_cast<std::size_t>(r.mesh.num_cells()));
  for (Index i = 0; i < mesh.num_nodes(); ++i) EXPECT_TRUE(r.mesh.nodes().col(i) == mesh.nodes().col(i)) << "node " << i;
  const fe::PointMatrix<T, Dim> xi = inner_points<T, Dim>();
  std::vector<T> measures(static_cast<std::size_t>(mesh.num_cells()), T(0));
  for (Index c = 0; c < r.mesh.num_cells(); ++c) {
    const Index parent = r.parent[static_cast<std::size_t>(c)];
    ASSERT_EQ(parent, c / children);
    EXPECT_TRUE(r.mesh.cell_key(c) == mesh.cell_key(parent));
    const auto& map = r.child[static_cast<std::size_t>(c)];
    EXPECT_NEAR(map.jacobian.determinant(), T(1) / T(children), tol) << "cell " << c;
    const fe::PointMatrix<T, Dim> in_parent = (map.jacobian * xi).colwise() + map.origin;
    EXPECT_LE((r.mesh.map(c, xi) - mesh.map(parent, in_parent)).norm(), tol) << "cell " << c;
    measures[static_cast<std::size_t>(parent)] += r.mesh.measure(c);
  }
  for (Index c = 0; c < mesh.num_cells(); ++c)
    EXPECT_TRUE(fe::test::near(measures[static_cast<std::size_t>(c)], mesh.measure(c), tol)) << "cell " << c;
  for (Index f = 0; f < r.mesh.num_entities(Dim - 1); ++f) EXPECT_LE(r.mesh.entity_cells(Dim - 1, f).size(), 2);
  EXPECT_EQ(boundary_facets(r.mesh), (children / 2) * boundary_facets(mesh));
}

TYPED_TEST(MeshRefine, ChildrenKeepTheGeometry) {
  using T = TypeParam;
  for (int p = 1; p <= 3; ++p) {
    SCOPED_TRACE("order " + std::to_string(p));
    auto triangles = fe::test::triangle_grid<T>(2, 2, p);
    fe::test::bend(triangles);
    triangles.reverse_orientation(3);
    check_refinement(triangles, fe::refine(triangles));
    auto quadrangles = fe::test::quad_grid<T>(2, 1, p);
    fe::test::bend(quadrangles);
    check_refinement(quadrangles, fe::refine(quadrangles));
    auto hexahedra = fe::test::hex_grid<T>(p == 3 ? 1 : 2, p);
    fe::test::bend(hexahedra);
    check_refinement(hexahedra, fe::refine(hexahedra));
    const auto tetrahedron = fe::test::one_cell<T, 3>(fe::test::lagrange(Shape::tetrahedron, p));
    check_refinement(tetrahedron, fe::refine(tetrahedron));
    // Lines in the plane, a surface in space
    const auto line = fe::test::one_cell<T, 1>(fe::test::lagrange(Shape::line, p));
    check_refinement(line, fe::refine(line));
    auto surface = fe::test::lift<3>(fe::test::triangle_grid<T>(1, 1, p));
    fe::test::bend(surface);
    check_refinement(surface, fe::refine(surface));
  }
  const auto cube = fe::test::kuhn_cube<T>();
  check_refinement(cube, fe::refine(cube));
  // Mixed triangles and quadrangles
  fe::PointMatrix<T, 2> nodes(2, 5);
  nodes << 0, 1, 1, 0, 2, 0, 0, 1, 1, 0;
  fe::Mesh<T, 2> mixed(nodes);
  fe::IndexMatrix triangle(3, 1), quadrangle(4, 1);
  triangle << 1, 4, 2;
  quadrangle << 0, 1, 2, 3;
  mixed.add_cells(fe::test::lagrange(Shape::triangle, 1), triangle);
  mixed.add_cells(fe::test::lagrange(Shape::quadrangle, 1), quadrangle);
  check_refinement(mixed, fe::refine(mixed));
}

/// Checks a refinement of prisms and pyramids (and other cells): the children keep the geometry of their parent, their
/// measures add up to its measure, and the result is conforming (each boundary facet of the parent gives 4).
template <class T>
void check_prisms_and_pyramids(const fe::Mesh<T, 3>& mesh, const fe::Refinement<T, 3, 3>& r) {
  const T tol = fe::test::tolerance<T>(4000);
  const fe::PointMatrix<T, 3> xi = inner_points<T, 3>();  // inside every shape, tetrahedra included
  std::vector<T> measures(static_cast<std::size_t>(mesh.num_cells()), T(0));
  std::vector<int> children(static_cast<std::size_t>(mesh.num_cells()), 0);
  for (Index c = 0; c < r.mesh.num_cells(); ++c) {
    const Index parent = r.parent[static_cast<std::size_t>(c)];
    ++children[static_cast<std::size_t>(parent)];
    const auto& map = r.child[static_cast<std::size_t>(c)];
    EXPECT_GT(map.jacobian.determinant(), T(0)) << "cell " << c;
    const fe::PointMatrix<T, 3> in_parent = (map.jacobian * xi).colwise() + map.origin;
    EXPECT_LE((r.mesh.map(c, xi) - mesh.map(parent, in_parent)).norm(), tol) << "cell " << c;
    measures[static_cast<std::size_t>(parent)] += r.mesh.measure(c);
  }
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    const Shape shape = mesh.cell_shape(c);
    EXPECT_EQ(children[static_cast<std::size_t>(c)], shape == Shape::pyramid ? 10 : 8) << "cell " << c;
    EXPECT_TRUE(fe::test::near(measures[static_cast<std::size_t>(c)], mesh.measure(c), tol)) << "cell " << c;
  }
  for (Index f = 0; f < r.mesh.num_entities(2); ++f) EXPECT_LE(r.mesh.entity_cells(2, f).size(), 2);
  EXPECT_EQ(boundary_facets(r.mesh), 4 * boundary_facets(mesh));
}

TYPED_TEST(MeshRefine, PrismsAndPyramids) {
  using T = TypeParam;
  for (int p = 1; p <= 2; ++p) {
    SCOPED_TRACE("order " + std::to_string(p));
    const auto prism = fe::test::one_cell<T, 3>(fe::test::lagrange(Shape::prism, p));
    const auto r = fe::refine(prism);
    check_prisms_and_pyramids(prism, r);
    for (Index c = 0; c < r.mesh.num_cells(); ++c) EXPECT_TRUE(r.mesh.cell_key(c) == prism.cell_key(0));
    const auto pyramid = fe::test::one_cell<T, 3>(fe::test::lagrange(Shape::pyramid, p));
    const auto s = fe::refine(pyramid);
    check_prisms_and_pyramids(pyramid, s);
    // 6 pyramids (1/8 of the volume of the reference element each), then 4 tetrahedra (1/16 each).
    for (Index c = 0; c < s.mesh.num_cells(); ++c) {
      const auto& key = s.mesh.cell_key(c);
      EXPECT_TRUE(key == (c < 6 ? pyramid.cell_key(0) : fe::normalize(fe::test::lagrange(Shape::tetrahedron, p))));
      EXPECT_NEAR(s.child[static_cast<std::size_t>(c)].jacobian.determinant(), T(1) / T(8), fe::test::tolerance<T>());
    }
  }
  const auto mixed = fe::test::mixed_3d<T>();
  const auto r = fe::refine(mixed);
  check_prisms_and_pyramids(mixed, r);
  // New nodes: the middles of the 36 edges and of the 13 quadrangle faces, and the centre of the hexahedron.
  EXPECT_EQ(r.mesh.num_nodes(), 16 + 36 + 13 + 1);
  check_prisms_and_pyramids(r.mesh, fe::refine(r.mesh));
}

TYPED_TEST(MeshRefine, NewNodes) {
  using T = TypeParam;
  // Order 1: a node in the middle of each edge (and of each quadrangle face and hexahedron)
  EXPECT_EQ(fe::refine(fe::test::triangle_grid<T>(2, 2)).mesh.num_nodes(), 9 + 16);
  EXPECT_EQ(fe::refine(fe::test::quad_grid<T>(2, 2)).mesh.num_nodes(), 25);
  EXPECT_EQ(fe::refine(fe::test::hex_grid<T>(2)).mesh.num_nodes(), 125);
  EXPECT_EQ(fe::refine(fe::test::kuhn_cube<T>()).mesh.num_nodes(), 8 + 19);
  // Order 2 on [0, 2]^2: the lattice of step 1/4
  const auto quadratic = fe::refine(fe::test::triangle_grid<T>(2, 2, 2));
  EXPECT_EQ(quadratic.mesh.num_nodes(), 81);
  // Twice
  const auto once = fe::refine(fe::test::hex_grid<T>(1, 2));
  const auto twice = fe::refine(once.mesh);
  EXPECT_EQ(twice.mesh.num_nodes(), 9 * 9 * 9);
  check_refinement(once.mesh, twice);
}

TYPED_TEST(MeshRefine, HierarchyOfTwoLevels) {
  using T = TypeParam;
  auto mesh = fe::test::triangle_grid<T>(1, 1, 2);
  fe::test::bend(mesh);
  const auto first = fe::refine(mesh);
  const auto second = fe::refine(first.mesh);
  const fe::PointMatrix<T, 2> xi = inner_points<T, 2>();
  for (Index g = 0; g < second.mesh.num_cells(); ++g) {
    const Index c = second.parent[static_cast<std::size_t>(g)];
    const Index root = first.parent[static_cast<std::size_t>(c)];
    const auto& a = second.child[static_cast<std::size_t>(g)];
    const auto& b = first.child[static_cast<std::size_t>(c)];
    const fe::PointMatrix<T, 2> in_root = (b.jacobian * ((a.jacobian * xi).colwise() + a.origin)).colwise() + b.origin;
    EXPECT_LE((second.mesh.map(g, xi) - mesh.map(root, in_root)).norm(), fe::test::tolerance<T>(4000));
  }
}

TYPED_TEST(MeshRefine, ShortestDiagonalOfTetrahedra) {
  using T = TypeParam;
  // A flat tetrahedron: the middles of edges (0, 3) and (1, 2) are close, so the inner octahedron is cut there.
  fe::PointMatrix<T, 3> nodes(3, 4);
  nodes << 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, T(0.1);
  fe::Mesh<T, 3> flat(nodes);
  fe::IndexMatrix cell(4, 1);
  cell << 0, 1, 2, 3;
  flat.add_cells(fe::test::lagrange(Shape::tetrahedron, 1), cell);
  const auto r = fe::refine(flat);
  check_refinement(flat, r);
  const Eigen::Matrix<T, 3, 1> m03 = (nodes.col(0) + nodes.col(3)) / T(2), m12 = (nodes.col(1) + nodes.col(2)) / T(2);
  for (Index c = 4; c < 8; ++c) {
    int found = 0;
    for (Index node : r.mesh.cell_nodes(c))
      found += (r.mesh.nodes().col(node) - m03).norm() < T(1e-5) || (r.mesh.nodes().col(node) - m12).norm() < T(1e-5);
    EXPECT_EQ(found, 2) << "cell " << c;
  }
}

TYPED_TEST(MeshRefine, Colours) {
  using T = TypeParam;
  auto mesh = fe::test::hex_grid<T>(2, 2);
  for (Index c = 0; c < mesh.num_cells(); ++c) mesh.colors(3)[c] = static_cast<int>(c + 1);
  mesh.colors(2)[0] = 5;
  mesh.colors(2)[7] = 6;
  mesh.colors(1)[3] = 7;
  mesh.colors(0)[0] = 8;
  mesh.colors(0)[mesh.num_nodes() - 1] = 9;
  mesh.color_names(2)[5] = "face";
  mesh.color_names(1)[7] = "edge";
  const auto r = fe::refine(mesh);
  for (Index c = 0; c < r.mesh.num_cells(); ++c)
    EXPECT_EQ(r.mesh.colors(3)[static_cast<std::size_t>(c)], static_cast<int>(c / 8 + 1));
  EXPECT_EQ(fe::test::count(r.mesh.colors(2), 5), 4);
  EXPECT_EQ(fe::test::count(r.mesh.colors(2), 6), 4);
  EXPECT_EQ(fe::test::count(r.mesh.colors(2), fe::no_color), r.mesh.num_entities(2) - 8);
  EXPECT_EQ(fe::test::count(r.mesh.colors(1), 7), 2);
  EXPECT_EQ(fe::test::count(r.mesh.colors(1), fe::no_color), r.mesh.num_entities(1) - 2);
  // The faces coloured 5 are in the source face 0: their vertices are among its nodes or in it.
  for (Index f = 0; f < r.mesh.num_entities(2); ++f) {
    if (r.mesh.colors(2)[static_cast<std::size_t>(f)] != 5) continue;
    const Index cell = r.parent[static_cast<std::size_t>(r.mesh.entity_cells(2, f)[0].cell)];
    bool in_face = false;
    for (int k = 0; k < 6; ++k) in_face = in_face || mesh.cell_entities(cell, 2)[k] == 0;
    EXPECT_TRUE(in_face);
  }
  EXPECT_EQ(r.mesh.colors(0)[0], 8);
  EXPECT_EQ(r.mesh.colors(0)[static_cast<std::size_t>(mesh.num_nodes() - 1)], 9);
  EXPECT_EQ(fe::test::count(r.mesh.colors(0), fe::no_color), r.mesh.num_nodes() - 2);
  for (int d = 0; d <= 3; ++d) EXPECT_EQ(r.mesh.color_names(d), mesh.color_names(d));
  // In the plane: the two halves of a coloured edge
  auto triangles = fe::test::triangle_grid<T>(2, 1, 3);
  triangles.colors(1)[2] = 4;
  const auto halves = fe::refine(triangles);
  EXPECT_EQ(fe::test::count(halves.mesh.colors(1), 4), 2);
}

TYPED_TEST(MeshRefine, OtherElements) {
  using T = TypeParam;
  // Gauss-Lobatto nodes of order 3: the geometry is kept, the high-order nodes of the source are no longer used.
  const fe::ElementKey gll{fe::Family::Lagrange, Shape::quadrangle, 3, {fe::NodeFamily::gauss_lobatto, {}}};
  const auto lobatto = fe::test::one_cell<T, 2>(gll);
  const auto r = fe::refine(lobatto);
  check_refinement(lobatto, r);
  std::vector<char> used(static_cast<std::size_t>(r.mesh.num_nodes()), 0);
  for (Index c = 0; c < r.mesh.num_cells(); ++c)
    for (Index node : r.mesh.cell_nodes(c)) used[static_cast<std::size_t>(node)] = 1;
  EXPECT_EQ(std::count(used.begin(), used.end(), 0), 12);  // the 16 nodes of the source but its 4 vertices
  // Serendipity quadrangles of order 2 and anisotropic hexahedra
  check_refinement(fe::test::one_cell<T, 2>(fe::test::serendipity(Shape::quadrangle, 2)),
                   fe::refine(fe::test::one_cell<T, 2>(fe::test::serendipity(Shape::quadrangle, 2))));
  const auto anisotropic = fe::test::one_cell<T, 3>(fe::test::lagrange(Shape::hexahedron, fe::Orders{1, 2, 3}));
  check_refinement(anisotropic, fe::refine(anisotropic));
}

TYPED_TEST(MeshRefine, PointsAndEmptyMeshes) {
  using T = TypeParam;
  fe::PointMatrix<T, 2> nodes(2, 2);
  nodes << 0, 1, 0, 1;
  fe::Mesh<T, 0, 2> points(nodes);
  fe::IndexMatrix cells(1, 2);
  cells << 0, 1;
  points.add_cells(fe::test::lagrange(Shape::point, 1), cells, {3, 4});
  const auto r = fe::refine(points);
  EXPECT_EQ(r.mesh.num_cells(), 2);
  EXPECT_EQ(r.parent, (std::vector<Index>{0, 1}));
  EXPECT_EQ(r.mesh.colors(0), (std::vector<int>{3, 4}));
  const auto empty = fe::refine(fe::Mesh<T, 3>());
  EXPECT_EQ(empty.mesh.num_cells(), 0);
  EXPECT_TRUE(empty.parent.empty());
}

}  // namespace
