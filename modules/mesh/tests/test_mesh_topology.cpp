// Tests of the topology of fe::Mesh: numbering of the vertices, edges and faces, orientations, cells of each entity
// and neighbours.

#include <gtest/gtest.h>

#include <algorithm>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "fe/mesh/mesh.hpp"
#include "fe/reference/orientation.hpp"
#include "fe_test_helpers.hpp"
#include "test_meshes.hpp"

namespace {

using fe::CellEntity;
using fe::Family;
using fe::Index;
using fe::IndexMatrix;
using fe::Shape;
using fe::test::to_vector;

template <class T>
class MeshTopology : public ::testing::Test {};
TYPED_TEST_SUITE(MeshTopology, fe::test::Scalars);

bool same(const CellEntity& a, const CellEntity& b) { return a.cell == b.cell && a.entity == b.entity; }

bool contains(fe::Span<CellEntity> list, const CellEntity& x) {
  return std::any_of(list.begin(), list.end(), [&](const CellEntity& y) { return same(x, y); });
}

/// Checks every relation of the topology against the cells and module 0:
/// - each local sub-entity has the sorted vertices of its global entity and the orientation given by fe::orientation;
/// - the cells of each entity are exactly the cells where it appears;
/// - the neighbours across a facet are the other cells of that facet, and the relation is symmetric;
/// - the entities of the first cell are numbered first, in local order.
template <class T, int Dim, int SpaceDim>
void check_topology(const fe::Mesh<T, Dim, SpaceDim>& mesh) {
  for (int d = 0; d <= Dim; ++d) {
    SCOPED_TRACE("dimension " + std::to_string(d));
    Index slots = 0;
    for (Index c = 0; c < mesh.num_cells(); ++c) {
      const fe::ReferenceElement<T, Dim>& ref = fe::reference_element<T, Dim>(mesh.cell_shape(c));
      const fe::ScalarElement<T, Dim>& element = mesh.cell_element(c);
      const fe::Span<Index> nodes = mesh.cell_nodes(c);
      const std::vector<Index> entities = to_vector(mesh.cell_entities(c, d));
      const auto orientations = to_vector(mesh.cell_entity_orientations(c, d));
      ASSERT_EQ(static_cast<int>(entities.size()), ref.num_entities(d));
      ASSERT_EQ(orientations.size(), entities.size());
      for (int i = 0; i < ref.num_entities(d); ++i) {
        const Index e = entities[static_cast<std::size_t>(i)];
        ++slots;
        EXPECT_TRUE(contains(mesh.entity_cells(d, e), CellEntity{c, i}));
        if (d == Dim) {
          EXPECT_EQ(e, c);
          continue;
        }
        std::vector<Index> global;
        for (int v : ref.entity_vertices(d, i)) global.push_back(nodes[element.entity_dofs(0, v)[0]]);
        EXPECT_EQ(int(orientations[static_cast<std::size_t>(i)]), fe::orientation(ref.entity_shape(d, i), global.data()));
        std::sort(global.begin(), global.end());
        EXPECT_EQ(to_vector(mesh.entity_vertices(d, e)), global);
        if (d == 0) EXPECT_EQ(mesh.vertex_node(e), global[0]);
        if (c == 0) EXPECT_EQ(e, i);  // first appearance
      }
    }
    Index listed = 0;
    for (Index e = 0; e < mesh.num_entities(d); ++e) listed += mesh.entity_cells(d, e).size();
    EXPECT_EQ(listed, slots);
  }
  if constexpr (Dim >= 1) {
    for (Index c = 0; c < mesh.num_cells(); ++c) {
      const std::vector<Index> facets = to_vector(mesh.cell_entities(c, Dim - 1));
      for (int f = 0; f < static_cast<int>(facets.size()); ++f) {
        const fe::Span<CellEntity> neighbours = mesh.neighbours(c, f);
        const fe::Span<CellEntity> cells = mesh.entity_cells(Dim - 1, facets[static_cast<std::size_t>(f)]);
        EXPECT_EQ(neighbours.size(), cells.size() - 1);
        for (const CellEntity& n : neighbours) {
          EXPECT_FALSE(same(n, CellEntity{c, f}));
          EXPECT_TRUE(contains(cells, n));
          EXPECT_TRUE(contains(mesh.neighbours(n.cell, n.entity), CellEntity{c, f}));
        }
      }
    }
  }
}

/// Number of facets with no cell on the other side.
template <class T, int Dim, int SpaceDim>
Index boundary_facets(const fe::Mesh<T, Dim, SpaceDim>& mesh) {
  Index count = 0;
  for (Index c = 0; c < mesh.num_cells(); ++c)
    for (int f = 0; f < static_cast<int>(mesh.cell_entities(c, Dim - 1).size()); ++f)
      if (mesh.neighbours(c, f).size() == 0) ++count;
  return count;
}

}  // namespace

TYPED_TEST(MeshTopology, PrismsAndPyramids) {
  using T = TypeParam;
  const auto mesh = fe::test::mixed_3d<T>();
  ASSERT_EQ(mesh.num_cells(), 9);
  EXPECT_EQ(mesh.num_vertices(), 16);
  EXPECT_EQ(mesh.num_entities(1), 36);
  EXPECT_EQ(mesh.num_entities(2), 30);
  Index boundary = 0, triangles = 0;
  for (Index f = 0; f < mesh.num_entities(2); ++f) {
    boundary += mesh.entity_cells(2, f).size() == 1;
    triangles += mesh.entity_vertices(2, f).size() == 3;
    EXPECT_LE(mesh.entity_cells(2, f).size(), 2);
  }
  EXPECT_EQ(boundary, 15);
  EXPECT_EQ(triangles, 30 - 13);  // quadrangles: the 6 bases, 5 more hexahedron faces and 2 more prism faces
  // The prism shares its face (v0, v1, v4, v3) with the pyramid on y = 1, its top with the tetrahedron.
  const auto shared = [&mesh](Index a, Index b) {
    int count = 0;
    for (Index f : mesh.cell_entities(a, 2))
      for (Index g : mesh.cell_entities(b, 2)) count += f == g;
    return count;
  };
  EXPECT_EQ(shared(7, 3), 1);
  EXPECT_EQ(shared(7, 8), 1);
  EXPECT_EQ(shared(6, 1), 1);
  EXPECT_EQ(shared(0, 2), 1);
  EXPECT_EQ(shared(0, 1), 0);
  EXPECT_EQ(mesh.cell_entities(7, 2).size(), 5);
  EXPECT_EQ(mesh.cell_entities(0, 1).size(), 8);
}

TYPED_TEST(MeshTopology, GridOfQuadrangles) {
  using T = TypeParam;
  const fe::Mesh<T, 2> mesh = fe::test::quad_grid<T>(2, 2);
  EXPECT_EQ(mesh.num_entities(0), 9);
  EXPECT_EQ(mesh.num_entities(1), 12);
  EXPECT_EQ(mesh.num_entities(2), 4);
  EXPECT_EQ(boundary_facets(mesh), 8);
  check_topology(mesh);
  // Edge 3 (x = 1) of cell 0 is edge 2 (x = 0) of cell 1.
  ASSERT_EQ(mesh.neighbours(0, 3).size(), 1);
  EXPECT_EQ(mesh.neighbours(0, 3)[0].cell, 1);
  EXPECT_EQ(mesh.neighbours(0, 3)[0].entity, 2);
}

TYPED_TEST(MeshTopology, GridOfTriangles) {
  using T = TypeParam;
  const fe::Mesh<T, 2> mesh = fe::test::triangle_grid<T>(2, 2);
  EXPECT_EQ(mesh.num_entities(0), 9);
  EXPECT_EQ(mesh.num_entities(1), 16);
  EXPECT_EQ(mesh.num_entities(2), 8);
  EXPECT_EQ(boundary_facets(mesh), 8);
  check_topology(mesh);
}

TYPED_TEST(MeshTopology, TriangleAndQuadrangle) {
  using T = TypeParam;
  fe::Mesh<T, 2> mesh(fe::PointMatrix<T, 2>::Zero(2, 5));
  IndexMatrix tri(3, 1), quad(4, 1);
  tri << 1, 4, 2;
  quad << 0, 1, 2, 3;
  mesh.add_cells({Family::Lagrange, Shape::triangle, 1, {}}, tri);
  mesh.add_cells({Family::Lagrange, Shape::quadrangle, 1, {}}, quad);
  check_topology(mesh);
  // The shared edge joins nodes 1 and 2: local edge 1 = (0, 2) of the triangle, local edge 3 = (1, 2) of the quadrangle.
  ASSERT_EQ(mesh.neighbours(0, 1).size(), 1);
  EXPECT_TRUE(same(mesh.neighbours(0, 1)[0], CellEntity{1, 3}));
  EXPECT_TRUE(same(mesh.neighbours(1, 3)[0], CellEntity{0, 1}));
  EXPECT_EQ(mesh.cell_entities(0, 1)[1], mesh.cell_entities(1, 1)[3]);
  // Edge 0 = (1, 2) of the triangle runs from node 4 to node 2: against the increasing order.
  EXPECT_EQ(int(mesh.cell_entity_orientations(0, 1)[0]), 1);
  EXPECT_EQ(int(mesh.cell_entity_orientations(0, 1)[1]), 0);
}

TYPED_TEST(MeshTopology, CubeOfTetrahedra) {
  using T = TypeParam;
  const fe::Mesh<T, 3> mesh = fe::test::kuhn_cube<T>();
  EXPECT_EQ(mesh.num_entities(0), 8);
  EXPECT_EQ(mesh.num_entities(1), 19);
  EXPECT_EQ(mesh.num_entities(2), 18);
  EXPECT_EQ(mesh.num_entities(3), 6);
  EXPECT_EQ(boundary_facets(mesh), 12);
  check_topology(mesh);
}

TYPED_TEST(MeshTopology, GridOfHexahedra) {
  using T = TypeParam;
  const fe::Mesh<T, 3> mesh = fe::test::hex_grid<T>(2);
  EXPECT_EQ(mesh.num_entities(0), 27);
  EXPECT_EQ(mesh.num_entities(1), 54);
  EXPECT_EQ(mesh.num_entities(2), 36);
  EXPECT_EQ(mesh.num_entities(3), 8);
  EXPECT_EQ(boundary_facets(mesh), 24);
  check_topology(mesh);
}

TYPED_TEST(MeshTopology, HighOrderCellsUseTheirVertices) {
  using T = TypeParam;
  const fe::Mesh<T, 2> quads = fe::test::quad_grid<T>(2, 2, 3);
  EXPECT_EQ(quads.num_nodes(), 49);
  EXPECT_EQ(quads.num_entities(0), 9);
  EXPECT_EQ(quads.num_entities(1), 12);
  check_topology(quads);
  const fe::Mesh<T, 2> triangles = fe::test::triangle_grid<T>(2, 1, 2);
  EXPECT_EQ(triangles.num_entities(1), 9);  // 4 horizontal, 3 vertical, 2 diagonals
  check_topology(triangles);
  const fe::Mesh<T, 3> hexahedra = fe::test::hex_grid<T>(1, 2);
  EXPECT_EQ(hexahedra.num_nodes(), 27);
  EXPECT_EQ(hexahedra.num_entities(0), 8);
  EXPECT_EQ(hexahedra.num_entities(2), 6);
  check_topology(hexahedra);
}

TYPED_TEST(MeshTopology, ClosedSurface) {
  using T = TypeParam;
  const fe::Mesh<T, 2, 3> mesh = fe::test::octahedron<T>();
  EXPECT_EQ(mesh.num_entities(0) - mesh.num_entities(1) + mesh.num_entities(2), 2);  // Euler characteristic
  EXPECT_EQ(boundary_facets(mesh), 0);
  check_topology(mesh);
}

TYPED_TEST(MeshTopology, JunctionOfThreePanels) {
  using T = TypeParam;
  // Three triangles share the edge from node 0 to node 1, as at a junction of BEM panels.
  fe::Mesh<T, 2, 3> mesh(fe::PointMatrix<T, 3>::Zero(3, 5));
  IndexMatrix panels(3, 3);
  panels << 0, 0, 0,
            1, 1, 1,
            2, 3, 4;
  mesh.add_cells({Family::Lagrange, Shape::triangle, 1, {}}, panels);
  EXPECT_EQ(mesh.num_entities(1), 7);
  check_topology(mesh);
  // Edge (0, 1) is local edge 2 of each triangle: two cells on its other side.
  for (Index c = 0; c < 3; ++c) EXPECT_EQ(mesh.neighbours(c, 2).size(), 2);
  EXPECT_EQ(boundary_facets(mesh), 6);
}

TYPED_TEST(MeshTopology, Wire) {
  using T = TypeParam;
  fe::Mesh<T, 1, 3> mesh(fe::PointMatrix<T, 3>::Zero(3, 4));
  IndexMatrix segments(2, 3);
  segments << 0, 2, 1,
              1, 1, 3;
  mesh.add_cells({Family::Lagrange, Shape::line, 1, {}}, segments);
  check_topology(mesh);
  // Vertex 1 = node 1 joins the three segments; the other vertices end the wire.
  EXPECT_EQ(mesh.entity_cells(0, 1).size(), 3);
  EXPECT_EQ(boundary_facets(mesh), 3);
  EXPECT_EQ(mesh.neighbours(0, 1).size(), 2);
}

TYPED_TEST(MeshTopology, NumberingIsReproducibleAndKeptWhenCellsAreAdded) {
  using T = TypeParam;
  const fe::Mesh<T, 3> a = fe::test::hex_grid<T>(2);
  const fe::Mesh<T, 3> b = fe::test::hex_grid<T>(2);
  for (Index c = 0; c < a.num_cells(); ++c)
    for (int d = 0; d < 3; ++d) EXPECT_EQ(to_vector(a.cell_entities(c, d)), to_vector(b.cell_entities(c, d)));

  // Adding cells only appends new entities: the quadrangle keeps its edges 0 to 3, the triangle shares edge 3.
  fe::Mesh<T, 2> mesh(fe::PointMatrix<T, 2>::Zero(2, 5));
  IndexMatrix quad(4, 1), tri(3, 1);
  quad << 0, 1, 2, 3;
  tri << 1, 4, 2;
  mesh.add_cells({Family::Lagrange, Shape::quadrangle, 1, {}}, quad);
  EXPECT_EQ(to_vector(mesh.cell_entities(0, 1)), (std::vector<Index>{0, 1, 2, 3}));
  mesh.add_cells({Family::Lagrange, Shape::triangle, 1, {}}, tri);
  EXPECT_EQ(to_vector(mesh.cell_entities(0, 1)), (std::vector<Index>{0, 1, 2, 3}));
  EXPECT_EQ(to_vector(mesh.cell_entities(1, 1)), (std::vector<Index>{4, 3, 5}));
  check_topology(mesh);
}

TYPED_TEST(MeshTopology, ConcurrentFirstUse) {
  using T = TypeParam;
  const fe::Mesh<T, 3> mesh = fe::test::hex_grid<T>(3);
  std::vector<Index> edges(8, -1);
  std::vector<std::thread> threads;
  for (std::size_t k = 0; k < edges.size(); ++k) threads.emplace_back([&, k] { edges[k] = mesh.num_entities(1); });
  for (std::thread& thread : threads) thread.join();
  for (Index count : edges) EXPECT_EQ(count, 144);  // 3 * 3 * 4 * 4 edges
}
