// Tests of fe::boundary: the facets that belong to one cell, oriented outwards, with the geometry of their cell, the
// link to it and the colours of the entities they are.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "fe/mesh/mesh.hpp"
#include "fe/mesh/operations.hpp"
#include "fe/mesh/refinement.hpp"
#include "fe/reference/quadrature.hpp"
#include "fe/reference/reference_element.hpp"
#include "fe_test_helpers.hpp"
#include "test_files.hpp"
#include "test_hanging.hpp"
#include "test_meshes.hpp"

namespace {

using fe::Index;
using fe::Shape;

template <class T>
class MeshBoundary : public ::testing::Test {};
TYPED_TEST_SUITE(MeshBoundary, fe::test::Scalars);

/// Source nodes of a cell of a derived mesh, sorted.
template <class T, int Dim, int SpaceDim>
std::vector<Index> source_nodes(const fe::DerivedMesh<T, Dim, SpaceDim>& derived, Index cell) {
  std::vector<Index> nodes;
  for (Index node : derived.mesh.cell_nodes(cell)) nodes.push_back(derived.link.node[static_cast<std::size_t>(node)]);
  std::sort(nodes.begin(), nodes.end());
  return nodes;
}

/// Checks the links of a boundary: node i is source node link.node[i]; cell i is a facet of one cell, with the nodes of
/// the trace of that cell on it.
template <class T, int Dim, int SpaceDim>
void check_links(const fe::Mesh<T, Dim, SpaceDim>& mesh, const fe::DerivedMesh<T, Dim - 1, SpaceDim>& b) {
  ASSERT_EQ(b.link.cell.size(), static_cast<std::size_t>(b.mesh.num_cells()));
  ASSERT_EQ(b.link.entity.size(), static_cast<std::size_t>(b.mesh.num_cells()));
  ASSERT_EQ(b.link.node.size(), static_cast<std::size_t>(b.mesh.num_nodes()));
  EXPECT_TRUE(std::is_sorted(b.link.node.begin(), b.link.node.end()));
  for (Index i = 0; i < b.mesh.num_nodes(); ++i)
    EXPECT_TRUE(b.mesh.nodes().col(i) == mesh.nodes().col(b.link.node[static_cast<std::size_t>(i)])) << "node " << i;
  for (Index c = 0; c < b.mesh.num_cells(); ++c) {
    const Index cell = b.link.cell[static_cast<std::size_t>(c)];
    const int facet = b.link.entity[static_cast<std::size_t>(c)];
    EXPECT_EQ(mesh.entity_cells(Dim - 1, mesh.cell_entities(cell, Dim - 1)[facet]).size(), 1) << "cell " << c;
    std::vector<Index> expected;
    if constexpr (Dim == 1) {
      expected.push_back(mesh.cell_nodes(cell)[mesh.cell_element(cell).entity_dofs(0, facet)[0]]);
    } else {
      for (int dof : mesh.cell_element(cell).trace(Dim - 1, facet).dofs) expected.push_back(mesh.cell_nodes(cell)[dof]);
      std::sort(expected.begin(), expected.end());
    }
    EXPECT_EQ(source_nodes(b, c), expected) << "cell " << c;
  }
}

/// Checks that the normals of the boundary of a mesh (Dim = SpaceDim) point away from its cell, at the points of a
/// rule, and returns the measure of the boundary.
template <class T, int Dim>
T check_outwards(const fe::Mesh<T, Dim>& mesh, const fe::DerivedMesh<T, Dim - 1, Dim>& b) {
  T measure = T(0);
  for (Index c = 0; c < b.mesh.num_cells(); ++c) {
    const Index cell = b.link.cell[static_cast<std::size_t>(c)];
    const fe::Matrix<T> inside = mesh.map(cell, fe::reference_element<T, Dim>(mesh.cell_shape(cell)).centroid());
    const auto& rule = fe::quadrature<T, Dim - 1>(b.mesh.cell_shape(c), 4);
    const auto [x, n] = b.mesh.normals(c, rule.points());
    for (int q = 0; q < rule.size(); ++q) EXPECT_GT((x.col(q) - inside.col(0)).dot(n.col(q)), T(0)) << "cell " << c;
    measure += b.mesh.measure(c);
  }
  return measure;
}

TYPED_TEST(MeshBoundary, OutwardFacesOfVolumes) {
  using T = TypeParam;
  const T tol = fe::test::tolerance<T>(1000);
  for (int p = 1; p <= 2; ++p) {
    SCOPED_TRACE("hexahedra of order " + std::to_string(p));
    auto hexahedra = fe::test::hex_grid<T>(2, p);
    hexahedra.reverse_orientation(3);  // a negatively oriented cell: its faces must point outwards too
    const auto b = fe::boundary(hexahedra);
    EXPECT_EQ(b.mesh.num_cells(), 24);
    check_links(hexahedra, b);
    EXPECT_TRUE(fe::test::near(check_outwards(hexahedra, b), T(24), tol));
  }
  auto tetrahedra = fe::test::kuhn_cube<T>();
  tetrahedra.reverse_orientation(2);
  const auto b = fe::boundary(tetrahedra);
  EXPECT_EQ(b.mesh.num_cells(), 12);
  check_links(tetrahedra, b);
  EXPECT_TRUE(fe::test::near(check_outwards(tetrahedra, b), T(6), tol));
  // Curved tetrahedron of order 3
  const auto curved = fe::test::one_cell<T, 3>(fe::test::lagrange(Shape::tetrahedron, 3));
  const auto faces = fe::boundary(curved);
  EXPECT_EQ(faces.mesh.num_cells(), 4);
  EXPECT_EQ(faces.mesh.num_nodes(), 20);  // every node: a tetrahedron of order 3 has no interior node
  check_links(curved, faces);
  check_outwards(curved, faces);
}

TYPED_TEST(MeshBoundary, CurvedLinesOfPlaneMeshes) {
  using T = TypeParam;
  const T tol = fe::test::tolerance<T>(1000);
  for (int p = 1; p <= 3; ++p) {
    SCOPED_TRACE("order " + std::to_string(p));
    auto triangles = fe::test::triangle_grid<T>(2, 2, p);
    fe::test::bend(triangles);
    triangles.reverse_orientation(5);
    auto quadrangles = fe::test::quad_grid<T>(2, 2, p);
    fe::test::bend(quadrangles);
    for (const fe::Mesh<T, 2>* mesh : {&triangles, &quadrangles}) {
      const auto b = fe::boundary(*mesh);
      ASSERT_EQ(b.mesh.num_cells(), 8);
      check_links(*mesh, b);
      check_outwards(*mesh, b);
      // Each line is the facet of its cell, run one way or the other.
      for (Index c = 0; c < b.mesh.num_cells(); ++c) {
        const Index cell = b.link.cell[static_cast<std::size_t>(c)];
        const auto& facet = fe::reference_element<T, 2>(mesh->cell_shape(cell))
                                .template entity_map<1>(b.link.entity[static_cast<std::size_t>(c)]);
        int forward = 0, backward = 0;
        for (const T s : {T(0.1), T(0.4), T(0.8)}) {
          const fe::Matrix<T> x = b.mesh.map(c, fe::Matrix<T>::Constant(1, 1, s));
          const Eigen::Matrix<T, 2, 1> a = facet.origin + facet.jacobian * s, z = facet.origin + facet.jacobian * (T(1) - s);
          forward += (x - mesh->map(cell, a)).norm() <= tol;
          backward += (x - mesh->map(cell, z)).norm() <= tol;
        }
        EXPECT_TRUE(forward == 3 || backward == 3) << "cell " << c;
      }
    }
  }
}

TYPED_TEST(MeshBoundary, SurfacesAndLines) {
  using T = TypeParam;
  // A closed surface has no boundary.
  const auto none = fe::boundary(fe::test::octahedron<T>());
  EXPECT_EQ(none.mesh.num_cells(), 0);
  EXPECT_EQ(none.mesh.num_nodes(), 0);
  // An open surface in space, counterclockwise seen from +z: its boundary turns counterclockwise.
  const auto square = fe::test::lift<3>(fe::test::quad_grid<T>(2, 2, 2));
  const auto b = fe::boundary(square);
  EXPECT_EQ(b.mesh.num_cells(), 8);
  check_links(square, b);
  const Eigen::Matrix<T, 3, 1> center(1, 1, 0), up(0, 0, 1);
  for (Index c = 0; c < b.mesh.num_cells(); ++c) {
    fe::Matrix<T> s(1, 3);
    s << T(0), T(0.5), T(1);
    const fe::Matrix<T> x = b.mesh.map(c, s);
    const Eigen::Matrix<T, 3, 1> tangent = x.col(2) - x.col(0);
    EXPECT_GT(tangent.cross(up).dot(x.col(1) - center), T(0)) << "cell " << c;
  }
  // A line in the plane: its two ends, which keep the colours of their nodes; a closed line has none.
  fe::PointMatrix<T, 2> nodes(2, 4);
  nodes << 0, 1, 2, 3, 0, 0, 1, 1;
  fe::Mesh<T, 1, 2> line(nodes);
  fe::IndexMatrix cells(2, 3);
  cells << 0, 1, 2, 1, 2, 3;
  line.add_cells(fe::test::lagrange(Shape::line, 1), cells);
  line.colors(0) << 5, 6, 7, 8;
  const auto ends = fe::boundary(line);
  check_links(line, ends);
  EXPECT_EQ(ends.link.node, (std::vector<Index>{0, 3}));
  EXPECT_EQ(ends.link.cell, (std::vector<Index>{0, 2}));
  EXPECT_EQ(ends.mesh.colors(0), (std::vector<int>{5, 8}));
  fe::Mesh<T, 1, 2> loop(nodes);
  fe::IndexMatrix closed(2, 4);
  closed << 0, 1, 2, 3, 1, 2, 3, 0;
  loop.add_cells(fe::test::lagrange(Shape::line, 1), closed);
  EXPECT_EQ(fe::boundary(loop).mesh.num_cells(), 0);
  // An empty mesh has an empty boundary.
  const auto empty = fe::boundary(fe::Mesh<T, 3>());
  EXPECT_EQ(empty.mesh.num_cells(), 0);
  EXPECT_TRUE(empty.link.cell.empty());
}

TYPED_TEST(MeshBoundary, ColoursAndNames) {
  using T = TypeParam;
  auto mesh = fe::test::hex_grid<T>(2, 2);
  // Faces: their number on the boundary, 99 inside; the edge from (0, 0, 0) to (1, 0, 0) on the boundary, an edge
  // inside; a corner node and an interior node.
  for (Index f = 0; f < mesh.num_entities(2); ++f)
    mesh.colors(2)[f] = mesh.entity_cells(2, f).size() == 1 ? static_cast<int>(f) : 99;
  using Point = Eigen::Matrix<T, 3, 1>;
  const auto edge_at = [&](const Point& a, const Point& z) {
    for (Index e = 0; e < mesh.num_entities(1); ++e) {
      const fe::Span<Index> v = mesh.entity_vertices(1, e);
      const Point x = mesh.nodes().col(v[0]), y = mesh.nodes().col(v[1]);
      if ((x == a && y == z) || (x == z && y == a)) return e;
    }
    return Index(-1);
  };
  const Index outer = edge_at(Point(0, 0, 0), Point(1, 0, 0)), inner = edge_at(Point(1, 1, 0), Point(1, 1, 1));
  ASSERT_GE(outer, 0);
  ASSERT_GE(inner, 0);
  mesh.colors(1)[outer] = 7;
  mesh.colors(1)[inner] = 8;
  mesh.colors(0)[0] = 3;               // node (0, 0, 0)
  mesh.colors(0)[2 + 5 * (2 + 5 * 2)] = 4;  // node (1, 1, 1), inside
  mesh.color_names(2)[0] = "first face";
  mesh.color_names(1)[7] = "edge";
  mesh.color_names(0)[3] = "corner";
  const auto b = fe::boundary(mesh);
  for (Index c = 0; c < b.mesh.num_cells(); ++c) {
    const Index cell = b.link.cell[static_cast<std::size_t>(c)];
    const Index face = mesh.cell_entities(cell, 2)[b.link.entity[static_cast<std::size_t>(c)]];
    EXPECT_EQ(b.mesh.colors(2)[static_cast<std::size_t>(c)], static_cast<int>(face));
  }
  EXPECT_EQ(fe::test::count(b.mesh.colors(1), 7), 1);
  EXPECT_EQ(fe::test::count(b.mesh.colors(1), 8), 0);
  for (Index i = 0; i < b.mesh.num_nodes(); ++i)
    EXPECT_EQ(b.mesh.colors(0)[static_cast<std::size_t>(i)],
              mesh.colors(0)[static_cast<std::size_t>(b.link.node[static_cast<std::size_t>(i)])]);
  EXPECT_EQ(fe::test::count(b.mesh.colors(0), 3), 1);
  EXPECT_EQ(fe::test::count(b.mesh.colors(0), 4), 0);
  for (int d = 0; d <= 2; ++d) EXPECT_EQ(b.mesh.color_names(d), mesh.color_names(d));
}

TYPED_TEST(MeshBoundary, HangingFacetsAreNotBoundaryFacets) {
  using T = TypeParam;
  // Square 0 of a 2 x 2 grid refined: 10 boundary edges, the 2 coarse edges and the 4 edges on them are inside
  const auto squares = fe::refine(fe::test::quad_grid<T>(2, 2), {0}, fe::Conformity::non_conforming).mesh;
  const auto lines = fe::boundary(squares);
  EXPECT_EQ(lines.mesh.num_cells(), 10);
  for (fe::Index l = 0; l < lines.mesh.num_cells(); ++l)
    EXPECT_EQ(squares.neighbours(lines.link.cell[static_cast<std::size_t>(l)], lines.link.entity[static_cast<std::size_t>(l)]).size(), 0);
  // Cube 0 of a 2 x 2 x 2 grid refined: its 3 boundary faces split into 4
  const auto cubes = fe::refine(fe::test::hex_grid<T>(2), {0}, fe::Conformity::non_conforming).mesh;
  EXPECT_EQ(fe::boundary(cubes).mesh.num_cells(), 24 - 3 + 12);
}

TYPED_TEST(MeshBoundary, HangingEdgesOfVolumes) {
  using T = TypeParam;
  // Cube 0 of a 2 x 2 x 2 grid refined: its 3 inner faces hang, and each meets the boundary along 2 coarse edges,
  // covered by 2 fine edges each. The boundary surface records them, so it stays closed.
  const auto cubes = fe::refine(fe::test::hex_grid<T>(2), {0}, fe::Conformity::non_conforming).mesh;
  const auto skin = fe::boundary(cubes);
  EXPECT_FALSE(skin.mesh.conforming());
  EXPECT_EQ(fe::test::hanging_facets(skin.mesh).size(), 12u);
  EXPECT_EQ(fe::test::max_depth(skin.mesh), 1);
  fe::test::check_hanging_facets(skin.mesh);
  EXPECT_EQ(fe::boundary(skin.mesh).mesh.num_cells(), 0);
  // The surface is a non-conforming surface mesh: the fine side of each hanging edge has a map into the coarse face
  int fine_sides = 0;
  for (fe::Index c = 0; c < skin.mesh.num_cells(); ++c)
    for (int f = 0; f < 4; ++f) {
      const auto across = skin.mesh.neighbours(c, f);
      if (across.size() == 1 && skin.mesh.cell_entities(across[0].cell, 1)[across[0].entity] != skin.mesh.cell_entities(c, 1)[f]) {
        EXPECT_NO_THROW(skin.mesh.hanging_map(c, f));
        ++fine_sides;
      }
    }
  EXPECT_EQ(fine_sides, 12);
  // Tetrahedron 0 of the Kuhn cube refined: its 2 inner faces meet the boundary along 4 coarse edges
  const auto tetrahedra = fe::refine(fe::test::kuhn_cube<T>(), {0}, fe::Conformity::non_conforming).mesh;
  const auto shell = fe::boundary(tetrahedra);
  EXPECT_EQ(fe::test::hanging_facets(shell.mesh).size(), 8u);
  fe::test::check_hanging_facets(shell.mesh);
  EXPECT_EQ(fe::boundary(shell.mesh).mesh.num_cells(), 0);
  // Deeper: the child [0.5, 1] x [0, 0.5] x [0, 0.5] refined again, without limit; still closed
  const auto deep = fe::refine(cubes, {1}, fe::Conformity::non_conforming, -1).mesh;
  const auto deep_skin = fe::boundary(deep);
  fe::test::check_hanging_facets(deep_skin.mesh);
  EXPECT_EQ(fe::test::max_depth(deep_skin.mesh), 2);
  EXPECT_EQ(fe::boundary(deep_skin.mesh).mesh.num_cells(), 0);
  // A conforming volume gives a conforming boundary
  EXPECT_TRUE(fe::boundary(fe::test::hex_grid<T>(2)).mesh.conforming());
}

}  // namespace
