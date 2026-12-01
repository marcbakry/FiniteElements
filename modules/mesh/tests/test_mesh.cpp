// Tests of fe::Mesh: construction, cells, sizes, nodes, copies and errors.

#include <gtest/gtest.h>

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

template <class T>
class MeshTest : public ::testing::Test {};
TYPED_TEST_SUITE(MeshTest, fe::test::Scalars);

/// The mixed mesh of the API sample: triangle (1, 4, 2) of colour 1 and quadrangle (0, 1, 2, 3) of colour 2.
template <class T>
fe::Mesh<T, 2> mixed_mesh() {
  fe::PointMatrix<T, 2> nodes(2, 5);
  nodes << 0, 1, 1, 0, 2,
           0, 0, 1, 1, 0;
  fe::Mesh<T, 2> mesh(std::move(nodes));
  IndexMatrix tri(3, 1), quad(4, 1);
  tri << 1, 4, 2;
  quad << 0, 1, 2, 3;
  mesh.add_cells({Family::Lagrange, Shape::triangle, 1, {}}, tri, {1});
  mesh.add_cells({Family::Lagrange, Shape::quadrangle, 1, {}}, quad, {2});
  return mesh;
}

/// One cell whose nodes are the points of its own element: the reference element itself.
template <class T, int Dim>
fe::Mesh<T, Dim> reference_cell(const fe::ElementKey& key) {
  const fe::ScalarElement<T, Dim> element(key);
  fe::Mesh<T, Dim> mesh(element.dof_points());
  IndexMatrix cell(element.size(), 1);
  for (int k = 0; k < element.size(); ++k) cell(k, 0) = k;
  mesh.add_cells(key, cell);
  return mesh;
}

}  // namespace

TYPED_TEST(MeshTest, EmptyMesh) {
  using T = TypeParam;
  const fe::Mesh<T, 2> mesh;
  EXPECT_TRUE(mesh.empty());
  EXPECT_EQ(mesh.num_cells(), 0);
  EXPECT_EQ(mesh.num_nodes(), 0);
  EXPECT_EQ(mesh.num_vertices(), 0);
  EXPECT_EQ(mesh.num_entities(0), 0);
  EXPECT_EQ(mesh.num_entities(1), 0);
  EXPECT_EQ(mesh.num_entities(2), 0);
  EXPECT_TRUE(mesh.bounding_box().isEmpty());
  EXPECT_TRUE(mesh.conforming());
  EXPECT_TRUE(mesh.colors().empty());
  EXPECT_TRUE(mesh.colors(1).empty());
}

TYPED_TEST(MeshTest, NodesWithoutCells) {
  using T = TypeParam;
  fe::PointMatrix<T, 3> nodes(3, 2);
  nodes << 0, 1,
           2, -1,
           3, 5;
  const fe::Mesh<T, 3> mesh(std::move(nodes));
  EXPECT_TRUE(mesh.empty());
  EXPECT_EQ(mesh.num_nodes(), 2);
  EXPECT_EQ(mesh.num_vertices(), 0);
  EXPECT_EQ(mesh.colors(0), std::vector<int>(2, fe::no_color));
  const Eigen::AlignedBox<T, 3> box = mesh.bounding_box();
  EXPECT_EQ(box.min(), (Eigen::Matrix<T, 3, 1>(0, -1, 3)));
  EXPECT_EQ(box.max(), (Eigen::Matrix<T, 3, 1>(1, 2, 5)));
}

TYPED_TEST(MeshTest, MixedTriangleAndQuadrangle) {
  using T = TypeParam;
  const fe::Mesh<T, 2> mesh = mixed_mesh<T>();
  EXPECT_FALSE(mesh.empty());
  EXPECT_EQ(mesh.num_cells(), 2);
  EXPECT_EQ(mesh.num_nodes(), 5);
  EXPECT_EQ(mesh.num_vertices(), 5);
  EXPECT_EQ(mesh.num_entities(0), 5);
  EXPECT_EQ(mesh.num_entities(1), 6);  // 3 + 4 edges, one of them shared
  EXPECT_EQ(mesh.num_entities(2), 2);
  EXPECT_EQ(mesh.cell_shape(0), Shape::triangle);
  EXPECT_EQ(mesh.cell_shape(1), Shape::quadrangle);
  EXPECT_EQ(mesh.cell_orders(1)[0], 1);
  EXPECT_EQ(mesh.cell_key(0).family, Family::Lagrange);
  EXPECT_EQ(mesh.cell_key(0).options.nodes, fe::NodeFamily::equispaced);  // normalised
  EXPECT_EQ(to_vector(mesh.cell_nodes(0)), (std::vector<Index>{1, 4, 2}));
  EXPECT_EQ(to_vector(mesh.cell_nodes(1)), (std::vector<Index>{0, 1, 2, 3}));
  EXPECT_EQ(mesh.cell_element(0).size(), 3);
  EXPECT_EQ(mesh.cell_element(1).size(), 4);
  EXPECT_EQ(mesh.cell_element(1).shape(), Shape::quadrangle);
  EXPECT_EQ(mesh.colors(), (std::vector<int>{1, 2}));
  const Eigen::AlignedBox<T, 2> box = mesh.bounding_box();
  EXPECT_EQ(box.min(), (Eigen::Matrix<T, 2, 1>(0, 0)));
  EXPECT_EQ(box.max(), (Eigen::Matrix<T, 2, 1>(2, 1)));
}

TYPED_TEST(MeshTest, CellsOfHigherOrder) {
  using T = TypeParam;
  const fe::Mesh<T, 2> quads = fe::test::quad_grid<T>(2, 1, 2);
  EXPECT_EQ(quads.num_nodes(), 15);
  EXPECT_EQ(quads.num_vertices(), 6);  // the nodes of the order-1 mesh
  EXPECT_EQ(quads.num_entities(1), 7);
  EXPECT_EQ(quads.cell_element(0).size(), 9);
  EXPECT_EQ(quads.cell_orders(0)[0], 2);

  const fe::Mesh<T, 2> triangles = fe::test::triangle_grid<T>(1, 1, 3);
  EXPECT_EQ(triangles.num_nodes(), 16);
  EXPECT_EQ(triangles.num_vertices(), 4);
  EXPECT_EQ(triangles.num_entities(1), 5);
  EXPECT_EQ(triangles.cell_element(1).size(), 10);
  for (Index v = 0; v < triangles.num_vertices(); ++v) {
    // The vertices are the corners of the unit square.
    const auto x = triangles.nodes().col(triangles.vertex_node(v));
    EXPECT_TRUE((x(0) == T(0) || x(0) == T(1)) && (x(1) == T(0) || x(1) == T(1)));
  }
}

TYPED_TEST(MeshTest, KindsOfCells) {
  using T = TypeParam;
  // Different orders per direction.
  const fe::ElementKey anisotropic{Family::Lagrange, Shape::quadrangle, {1, 2}, {}};
  const fe::Mesh<T, 2> a = reference_cell<T, 2>(anisotropic);
  EXPECT_EQ(a.num_nodes(), 6);
  EXPECT_EQ(a.cell_orders(0)[0], 1);
  EXPECT_EQ(a.cell_orders(0)[1], 2);
  EXPECT_EQ(a.num_vertices(), 4);
  // Serendipity: the 8-node quadrangle of the file formats.
  const fe::Mesh<T, 2> s = reference_cell<T, 2>({Family::Serendipity, Shape::quadrangle, 2, {}});
  EXPECT_EQ(s.num_nodes(), 8);
  EXPECT_EQ(s.cell_key(0).family, Family::Serendipity);
  // Gauss-Lobatto nodes, for very high orders.
  const fe::ElementKey lobatto{Family::Lagrange, Shape::hexahedron, 3, {fe::NodeFamily::gauss_lobatto}};
  const fe::Mesh<T, 3> g = reference_cell<T, 3>(lobatto);
  EXPECT_EQ(g.num_nodes(), 64);
  EXPECT_EQ(g.cell_key(0).options.nodes, fe::NodeFamily::gauss_lobatto);
  EXPECT_EQ(g.num_entities(2), 6);
  EXPECT_EQ(g.num_entities(1), 12);
}

TYPED_TEST(MeshTest, MixedOrdersShareTheirKinds) {
  using T = TypeParam;
  fe::Mesh<T, 2> mesh = fe::test::quad_grid<T>(2, 1);
  IndexMatrix more(4, 1);
  more << 0, 1, 4, 3;
  mesh.add_cells({Family::Lagrange, Shape::quadrangle, 1, {}}, more);  // same kind as the grid
  EXPECT_EQ(mesh.num_cells(), 3);
  EXPECT_EQ(&mesh.cell_element(0), &mesh.cell_element(2));
  EXPECT_EQ(mesh.cell_key(2), mesh.cell_key(0));
}

TYPED_TEST(MeshTest, InvalidCellsThrowAndLeaveTheMeshUnchanged) {
  using T = TypeParam;
  fe::Mesh<T, 2> mesh = mixed_mesh<T>();
  IndexMatrix quad(4, 1);
  quad << 0, 1, 2, 3;
  IndexMatrix tri(3, 1);
  tri << 0, 1, 3;
  // Not a geometric family, or not a 2D shape.
  EXPECT_THROW(mesh.add_cells({Family::DG, Shape::quadrangle, 1, {}}, quad), std::invalid_argument);
  EXPECT_THROW(mesh.add_cells({Family::Lagrange, Shape::tetrahedron, 1, {}}, quad), std::invalid_argument);
  EXPECT_THROW(mesh.add_cells({Family::Lagrange, Shape::triangle, 0, {}}, tri), std::invalid_argument);
  // Wrong number of nodes per cell.
  EXPECT_THROW(mesh.add_cells({Family::Lagrange, Shape::triangle, 1, {}}, quad), std::invalid_argument);
  EXPECT_THROW(mesh.add_cells({Family::Lagrange, Shape::quadrangle, 2, {}}, quad), std::invalid_argument);
  // Node numbers out of range.
  IndexMatrix outside(3, 1);
  outside << 0, 1, 5;
  EXPECT_THROW(mesh.add_cells({Family::Lagrange, Shape::triangle, 1, {}}, outside), std::invalid_argument);
  outside << -1, 1, 2;
  EXPECT_THROW(mesh.add_cells({Family::Lagrange, Shape::triangle, 1, {}}, outside), std::invalid_argument);
  // Two vertices on the same node.
  IndexMatrix flat(3, 1);
  flat << 0, 1, 0;
  EXPECT_THROW(mesh.add_cells({Family::Lagrange, Shape::triangle, 1, {}}, flat), std::invalid_argument);
  // Wrong number of colours.
  EXPECT_THROW(mesh.add_cells({Family::Lagrange, Shape::triangle, 1, {}}, tri, {1, 2}), std::invalid_argument);

  EXPECT_EQ(mesh.num_cells(), 2);
  EXPECT_EQ(mesh.num_entities(1), 6);
  // Valid cells are still accepted; no cell at all changes nothing.
  mesh.add_cells({Family::Lagrange, Shape::quadrangle, 3, {}}, IndexMatrix(16, 0));
  EXPECT_EQ(mesh.num_cells(), 2);
  mesh.add_cells({Family::Lagrange, Shape::triangle, 1, {}}, tri, {5});
  EXPECT_EQ(mesh.num_cells(), 3);
}

TYPED_TEST(MeshTest, InvalidAccessThrows) {
  using T = TypeParam;
  const fe::Mesh<T, 2> mesh = mixed_mesh<T>();
  EXPECT_THROW(mesh.cell_nodes(-1), std::invalid_argument);
  EXPECT_THROW(mesh.cell_nodes(2), std::invalid_argument);
  EXPECT_THROW(mesh.cell_key(2), std::invalid_argument);
  EXPECT_THROW(mesh.cell_element(7), std::invalid_argument);
  EXPECT_THROW(mesh.num_entities(3), std::invalid_argument);
  EXPECT_THROW(mesh.num_entities(-1), std::invalid_argument);
  EXPECT_THROW(mesh.cell_entities(0, 3), std::invalid_argument);
  EXPECT_THROW(mesh.cell_entities(2, 1), std::invalid_argument);
  EXPECT_THROW(mesh.cell_entity_orientations(0, -1), std::invalid_argument);
  EXPECT_THROW(mesh.entity_vertices(1, 6), std::invalid_argument);
  EXPECT_THROW(mesh.entity_cells(0, 5), std::invalid_argument);
  EXPECT_THROW(mesh.vertex_node(5), std::invalid_argument);
  EXPECT_THROW(mesh.neighbours(0, 3), std::invalid_argument);  // a triangle has 3 facets
  EXPECT_NO_THROW(mesh.neighbours(1, 3));                     // a quadrangle has 4
  EXPECT_THROW(mesh.colors(3), std::invalid_argument);
  EXPECT_THROW(mesh.color_names(-1), std::invalid_argument);
}

TYPED_TEST(MeshTest, CloneIsDeepAndMoveKeepsEverything) {
  using T = TypeParam;
  fe::Mesh<T, 2> mesh = mixed_mesh<T>();
  EXPECT_EQ(mesh.num_entities(1), 6);  // builds the topology, which the clone copies
  fe::Mesh<T, 2> copy = mesh.clone();
  copy.nodes()(0, 4) = T(7);
  copy.colors()[0] = 9;
  EXPECT_EQ(mesh.nodes()(0, 4), T(2));
  EXPECT_EQ(mesh.colors()[0], 1);
  EXPECT_EQ(copy.num_entities(1), 6);
  EXPECT_EQ(to_vector(copy.cell_nodes(0)), to_vector(mesh.cell_nodes(0)));
  EXPECT_EQ(&copy.cell_element(1), &mesh.cell_element(1));  // elements are shared handles

  const fe::Mesh<T, 2> moved(std::move(copy));
  EXPECT_EQ(moved.num_cells(), 2);
  EXPECT_EQ(moved.num_entities(1), 6);
  EXPECT_EQ(moved.colors()[0], 9);
  fe::Mesh<T, 2> assigned;
  assigned = mesh.clone();
  EXPECT_EQ(assigned.num_vertices(), 5);
  EXPECT_EQ(to_vector(assigned.cell_entities(1, 1)), to_vector(mesh.cell_entities(1, 1)));
}

TYPED_TEST(MeshTest, NodesAreAWritableViewOfFixedSize) {
  using T = TypeParam;
  fe::Mesh<T, 2> mesh = mixed_mesh<T>();
  static_assert(std::is_same_v<decltype(mesh.nodes()), Eigen::Ref<fe::PointMatrix<T, 2>>>);
  static_assert(std::is_same_v<decltype(std::as_const(mesh).nodes()), const fe::PointMatrix<T, 2>&>);
  mesh.nodes() *= T(2);
  mesh.nodes().col(4) = Eigen::Matrix<T, 2, 1>(5, 6);
  EXPECT_EQ(mesh.num_nodes(), 5);
  EXPECT_EQ(std::as_const(mesh).nodes()(0, 2), T(2));
  EXPECT_EQ(mesh.bounding_box().max(), (Eigen::Matrix<T, 2, 1>(5, 6)));
}

TYPED_TEST(MeshTest, RemoveUnusedNodes) {
  using T = TypeParam;
  fe::PointMatrix<T, 2> nodes(2, 6);
  nodes << 0, 9, 1, 1, 9, 0,
           0, 9, 0, 1, 9, 1;
  fe::Mesh<T, 2> mesh(std::move(nodes));
  IndexMatrix quad(4, 1);
  quad << 0, 2, 3, 5;
  mesh.add_cells({Family::Lagrange, Shape::quadrangle, 1, {}}, quad, {4});
  mesh.colors(0)[3] = 8;
  const std::vector<Index> old = mesh.remove_unused_nodes();
  EXPECT_EQ(old, (std::vector<Index>{0, 2, 3, 5}));
  EXPECT_EQ(mesh.num_nodes(), 4);
  EXPECT_EQ(to_vector(mesh.cell_nodes(0)), (std::vector<Index>{0, 1, 2, 3}));
  EXPECT_EQ(mesh.nodes().col(2), (Eigen::Matrix<T, 2, 1>(1, 1)));
  EXPECT_EQ(std::as_const(mesh).colors(0), (std::vector<int>{fe::no_color, fe::no_color, 8, fe::no_color}));
  EXPECT_EQ(std::as_const(mesh).colors(), (std::vector<int>{4}));
  EXPECT_EQ(mesh.remove_unused_nodes(), (std::vector<Index>{0, 1, 2, 3}));  // nothing more to remove
}

TYPED_TEST(MeshTest, MeshOfPoints) {
  using T = TypeParam;
  fe::PointMatrix<T, 3> nodes = fe::PointMatrix<T, 3>::Random(3, 4);
  fe::Mesh<T, 0, 3> mesh(std::move(nodes));
  IndexMatrix points(1, 3);
  points << 3, 0, 2;
  mesh.add_cells({Family::Lagrange, Shape::point, 1, {}}, points, {5, 6, 7});
  EXPECT_EQ(mesh.num_cells(), 3);
  EXPECT_EQ(mesh.num_vertices(), 3);
  EXPECT_EQ(mesh.num_entities(0), 3);  // dimension 0 is the cells themselves
  EXPECT_EQ(std::as_const(mesh).colors(0), (std::vector<int>{5, 6, 7}));
  EXPECT_EQ(to_vector(mesh.cell_entities(1, 0)), (std::vector<Index>{1}));
  EXPECT_EQ(mesh.vertex_node(1), 0);
  EXPECT_THROW(mesh.neighbours(0, 0), std::invalid_argument);
}

TYPED_TEST(MeshTest, WireAndSurfaceInSpace) {
  using T = TypeParam;
  // A wire of three segments in the plane.
  fe::PointMatrix<T, 2> points(2, 4);
  points << 0, 1, 2, 3,
            0, 1, 0, 1;
  fe::Mesh<T, 1, 2> wire(std::move(points));
  IndexMatrix segments(2, 3);
  segments << 0, 1, 2,
              1, 2, 3;
  wire.add_cells({Family::Lagrange, Shape::line, 1, {}}, segments);
  EXPECT_EQ(wire.num_cells(), 3);
  EXPECT_EQ(wire.num_vertices(), 4);
  EXPECT_EQ(wire.num_entities(0), 4);

  // The surface of the octahedron: V - E + F = 2.
  const fe::Mesh<T, 2, 3> surface = fe::test::octahedron<T>();
  EXPECT_EQ(surface.num_entities(0), 6);
  EXPECT_EQ(surface.num_entities(1), 12);
  EXPECT_EQ(surface.num_entities(2), 8);
}
