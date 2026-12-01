// Tests of fe::entities: the faces, edges, vertices or nodes of a mesh as a mesh, in the reference orientation of the
// topology, with the geometry of their cell, the link to it and the colours of the entities they are.

#include <gtest/gtest.h>

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

#include "fe/mesh/mesh.hpp"
#include "fe/mesh/operations.hpp"
#include "fe/reference/orientation.hpp"
#include "fe/reference/quadrature.hpp"
#include "fe/reference/reference_element.hpp"
#include "fe_test_helpers.hpp"
#include "test_files.hpp"
#include "test_meshes.hpp"

namespace {

using fe::Index;
using fe::Shape;

template <class T>
class MeshEntities : public ::testing::Test {};
TYPED_TEST_SUITE(MeshEntities, fe::test::Scalars);

/// Source nodes of the vertices of a cell of a derived mesh, in its order.
template <class T, int Dim, int SpaceDim>
std::vector<Index> source_vertices(const fe::DerivedMesh<T, Dim, SpaceDim>& derived, Index cell) {
  std::vector<Index> vertices;
  const auto& element = derived.mesh.cell_element(cell);
  for (int v = 0; v < fe::num_vertices(element.shape()); ++v)
    vertices.push_back(
        derived.link.node[static_cast<std::size_t>(derived.mesh.cell_nodes(cell)[element.entity_dofs(0, v)[0]])]);
  return vertices;
}

/// Checks entities<EDim>: cell e is entity e, linked to a cell that contains it, and its map at the points of a rule is
/// the map of that cell on the entity, in the reference orientation of the entity.
template <int EDim, class T, int Dim, int SpaceDim>
void check_entities(const fe::Mesh<T, Dim, SpaceDim>& mesh) {
  SCOPED_TRACE("entities of dimension " + std::to_string(EDim));
  const T tol = fe::test::tolerance<T>(2000);
  const auto entities = fe::entities<EDim>(mesh);
  ASSERT_EQ(entities.mesh.num_cells(), mesh.num_entities(EDim));
  for (Index e = 0; e < entities.mesh.num_cells(); ++e) {
    const Index cell = entities.link.cell[static_cast<std::size_t>(e)];
    const int local = entities.link.entity[static_cast<std::size_t>(e)];
    ASSERT_EQ(mesh.cell_entities(cell, EDim)[local], e);
    // The vertices of the entity, in their reference order
    const Shape shape = entities.mesh.cell_shape(e);
    std::vector<Index> sorted = source_vertices(entities, e);
    std::sort(sorted.begin(), sorted.end());
    const fe::Span<Index> expected = mesh.entity_vertices(EDim, e);
    EXPECT_EQ(sorted, std::vector<Index>(expected.begin(), expected.end())) << "entity " << e;
    // The geometry: point eta of the entity is point xi = (orientation map)^-1 (eta) of its local reference element
    const int orientation = mesh.cell_entity_orientations(cell, EDim)[local];
    const auto& to_reference = fe::orientation_map<T, EDim>(shape, orientation);
    const auto& on_cell = fe::reference_element<T, Dim>(mesh.cell_shape(cell)).template entity_map<EDim>(local);
    const auto& rule = fe::quadrature<T, EDim>(shape, 4);
    for (int q = 0; q < rule.size(); ++q) {
      const Eigen::Matrix<T, EDim, 1> eta = rule.points().col(q);
      const Eigen::Matrix<T, EDim, 1> xi = to_reference.jacobian.inverse() * (eta - to_reference.origin);
      const Eigen::Matrix<T, Dim, 1> in_cell = on_cell.origin + on_cell.jacobian * xi;
      EXPECT_LE((entities.mesh.map(e, eta) - mesh.map(cell, in_cell)).norm(), tol) << "entity " << e << ", point " << q;
    }
  }
}

TYPED_TEST(MeshEntities, ReferenceOrientation) {
  using T = TypeParam;
  // Edges and triangles: increasing node numbers.
  const auto tetrahedra = fe::test::kuhn_cube<T>();
  const auto faces = fe::entities<2>(tetrahedra);
  ASSERT_EQ(faces.mesh.num_cells(), tetrahedra.num_entities(2));
  for (Index e = 0; e < faces.mesh.num_cells(); ++e) {
    const std::vector<Index> vertices = source_vertices(faces, e);
    EXPECT_TRUE(std::is_sorted(vertices.begin(), vertices.end())) << "face " << e;
  }
  const auto edges = fe::entities<1>(tetrahedra);
  ASSERT_EQ(edges.mesh.num_cells(), tetrahedra.num_entities(1));
  for (Index e = 0; e < edges.mesh.num_cells(); ++e) {
    const std::vector<Index> vertices = source_vertices(edges, e);
    EXPECT_LT(vertices[0], vertices[1]) << "edge " << e;
  }
  // Quadrangles: orientation 0, from the smallest vertex towards the smaller of its neighbours.
  const auto quadrangles = fe::entities<2>(fe::test::hex_grid<T>(2, 1));
  for (Index e = 0; e < quadrangles.mesh.num_cells(); ++e) {
    const std::vector<Index> v = source_vertices(quadrangles, e);
    EXPECT_EQ(*std::min_element(v.begin(), v.end()), v[0]) << "face " << e;
    EXPECT_LT(v[1], v[3]) << "face " << e;
  }
}

TYPED_TEST(MeshEntities, CurvedEntitiesOfHighOrder) {
  using T = TypeParam;
  for (int p = 1; p <= 3; ++p) {
    SCOPED_TRACE("order " + std::to_string(p));
    auto hexahedra = fe::test::hex_grid<T>(2, p);
    fe::test::bend(hexahedra);
    hexahedra.reverse_orientation(1);
    check_entities<2>(hexahedra);
    check_entities<1>(hexahedra);
    const auto tetrahedron = fe::test::one_cell<T, 3>(fe::test::lagrange(Shape::tetrahedron, p + 1));
    check_entities<2>(tetrahedron);
    check_entities<1>(tetrahedron);
    auto triangles = fe::test::triangle_grid<T>(2, 2, p);
    fe::test::bend(triangles);
    triangles.reverse_orientation(2);
    check_entities<1>(triangles);
    auto quadrangles = fe::test::quad_grid<T>(2, 1, p);
    fe::test::bend(quadrangles);
    check_entities<1>(quadrangles);
  }
}

TYPED_TEST(MeshEntities, VerticesAndNodes) {
  using T = TypeParam;
  auto mesh = fe::test::quad_grid<T>(2, 1, 2);  // 15 nodes, 6 vertices
  mesh.colors(0)[0] = 3;                        // a vertex
  mesh.colors(0)[1] = 4;                        // a high-order node
  mesh.color_names(0)[3] = "corner";
  const auto vertices = fe::entities<0>(mesh);
  ASSERT_EQ(vertices.mesh.num_cells(), mesh.num_vertices());
  for (Index v = 0; v < vertices.mesh.num_cells(); ++v) {
    const Index node = vertices.link.node[static_cast<std::size_t>(vertices.mesh.cell_nodes(v)[0])];
    EXPECT_EQ(node, mesh.vertex_node(v));
    const Index cell = vertices.link.cell[static_cast<std::size_t>(v)];
    const int local = vertices.link.entity[static_cast<std::size_t>(v)];
    EXPECT_EQ(mesh.cell_nodes(cell)[mesh.cell_element(cell).entity_dofs(0, local)[0]], node);
    EXPECT_EQ(vertices.mesh.colors(0)[static_cast<std::size_t>(v)], mesh.colors(0)[static_cast<std::size_t>(node)]);
  }
  EXPECT_EQ(fe::test::count(vertices.mesh.colors(0), 3), 1);
  EXPECT_EQ(fe::test::count(vertices.mesh.colors(0), 4), 0);
  EXPECT_EQ(vertices.mesh.color_names(0), mesh.color_names(0));
  const auto nodes = fe::entities<0>(mesh, true);
  ASSERT_EQ(nodes.mesh.num_cells(), mesh.num_nodes());
  for (Index i = 0; i < nodes.mesh.num_cells(); ++i) {
    EXPECT_EQ(nodes.link.node[static_cast<std::size_t>(i)], i);
    EXPECT_EQ(nodes.mesh.cell_nodes(i)[0], i);
    const Index cell = nodes.link.cell[static_cast<std::size_t>(i)];
    EXPECT_EQ(mesh.cell_nodes(cell)[nodes.link.entity[static_cast<std::size_t>(i)]], i);
  }
  EXPECT_EQ(nodes.mesh.colors(0), std::as_const(mesh).colors(0));
  // A node that no cell uses
  fe::PointMatrix<T, 2> points(2, 3);
  points << 0, 1, 5, 0, 0, 5;
  fe::Mesh<T, 1, 2> line(points);
  fe::IndexMatrix cells(2, 1);
  cells << 0, 1;
  line.add_cells(fe::test::lagrange(Shape::line, 1), cells);
  const auto all = fe::entities<0>(line, true);
  EXPECT_EQ(all.link.cell, (std::vector<Index>{0, 0, -1}));
  EXPECT_EQ(all.link.entity, (std::vector<int>{0, 1, -1}));
}

TYPED_TEST(MeshEntities, Colours) {
  using T = TypeParam;
  auto mesh = fe::test::hex_grid<T>(2, 1);
  for (Index f = 0; f < mesh.num_entities(2); f += 2) mesh.colors(2)[f] = static_cast<int>(10 + f);
  for (Index e = 0; e < mesh.num_entities(1); e += 3) mesh.colors(1)[e] = static_cast<int>(100 + e);
  for (Index i = 0; i < mesh.num_nodes(); i += 4) mesh.colors(0)[i] = static_cast<int>(1000 + i);
  mesh.color_names(2)[10] = "face";
  const auto faces = fe::entities<2>(mesh);
  EXPECT_EQ(faces.mesh.colors(2), std::as_const(mesh).colors(2));
  // The edges of the faces are edges of the mesh, with their colours.
  for (Index e = 0; e < faces.mesh.num_entities(1); ++e) {
    const fe::Span<Index> v = faces.mesh.entity_vertices(1, e);
    const Index a = faces.link.node[static_cast<std::size_t>(v[0])], b = faces.link.node[static_cast<std::size_t>(v[1])];
    int color = fe::no_color;
    for (Index s = 0; s < mesh.num_entities(1); ++s) {
      const fe::Span<Index> w = mesh.entity_vertices(1, s);
      if ((w[0] == a && w[1] == b) || (w[0] == b && w[1] == a)) color = mesh.colors(1)[static_cast<std::size_t>(s)];
    }
    EXPECT_EQ(faces.mesh.colors(1)[static_cast<std::size_t>(e)], color) << "edge " << e;
  }
  for (Index i = 0; i < faces.mesh.num_nodes(); ++i)
    EXPECT_EQ(faces.mesh.colors(0)[static_cast<std::size_t>(i)],
              mesh.colors(0)[static_cast<std::size_t>(faces.link.node[static_cast<std::size_t>(i)])]);
  EXPECT_EQ(faces.mesh.color_names(2), mesh.color_names(2));
  const auto edges = fe::entities<1>(mesh);
  EXPECT_EQ(edges.mesh.colors(1), std::as_const(mesh).colors(1));
}

}  // namespace
