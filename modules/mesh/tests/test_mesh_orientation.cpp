// Tests of the orientation of the cells of fe::Mesh: reverse_orientation and orient.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "fe/mesh/mesh.hpp"
#include "fe/mesh/refinement.hpp"
#include "fe/reference/reference_element.hpp"
#include "fe/reference/warning.hpp"
#include "fe_test_helpers.hpp"
#include "test_meshes.hpp"

namespace {

using fe::Family;
using fe::Index;
using fe::IndexMatrix;
using fe::Shape;
using fe::test::to_vector;

template <class T>
class MeshOrientation : public ::testing::Test {};
TYPED_TEST_SUITE(MeshOrientation, fe::test::Scalars);

/// Collects the warnings while it lives.
class Warnings {
 public:
  Warnings() {
    fe::set_warning_handler([this](std::string_view message) { messages.emplace_back(message); });
  }
  ~Warnings() {
    fe::set_warning_handler([](std::string_view message) { std::cerr << "fe warning: " << message << '\n'; });
  }
  Warnings(const Warnings&) = delete;
  Warnings& operator=(const Warnings&) = delete;
  bool contains(const std::string& text) const {
    return std::any_of(messages.begin(), messages.end(),
                       [&](const std::string& m) { return m.find(text) != std::string::npos; });
  }
  std::vector<std::string> messages;
};

/// Determinant of the Jacobian at the reference centroid of a cell (Dim = SpaceDim).
template <class T, int Dim>
T centroid_determinant(const fe::Mesh<T, Dim>& mesh, Index cell) {
  const auto J = mesh.jacobians(cell, fe::reference_element<T, Dim>(mesh.cell_shape(cell)).centroid());
  return J[0].determinant();
}

/// Sorted coordinates of the nodes of a cell, to compare geometries whatever the order of the nodes.
template <class T, int Dim, int SpaceDim>
std::vector<std::vector<T>> node_set(const fe::Mesh<T, Dim, SpaceDim>& mesh, Index cell) {
  std::vector<std::vector<T>> set;
  for (Index node : mesh.cell_nodes(cell)) {
    const auto x = mesh.nodes().col(node);
    set.emplace_back(x.data(), x.data() + SpaceDim);
  }
  std::sort(set.begin(), set.end());
  return set;
}

/// Reverses every cell: the geometry stays (same nodes, same measure), the sign of det J changes, and reversing again
/// restores the cells.
template <class T, int Dim>
void check_reversal(fe::Mesh<T, Dim> mesh) {
  const T tol = fe::test::tolerance<T>(1000);
  std::vector<std::vector<Index>> before;
  std::vector<T> det, measure;
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    before.push_back(to_vector(mesh.cell_nodes(c)));
    det.push_back(centroid_determinant(mesh, c));
    measure.push_back(mesh.measure(c));
  }
  const auto sets = [&] {
    std::vector<std::vector<std::vector<T>>> all;
    for (Index c = 0; c < mesh.num_cells(); ++c) all.push_back(node_set(mesh, c));
    return all;
  };
  const auto original = sets();
  mesh.reverse_orientation();
  EXPECT_EQ(sets(), original);
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    EXPECT_NE(to_vector(mesh.cell_nodes(c)), before[static_cast<std::size_t>(c)]);
    const T reversed = centroid_determinant(mesh, c);
    EXPECT_LT(reversed * det[static_cast<std::size_t>(c)], T(0)) << "cell " << c;
    EXPECT_TRUE(fe::test::near(mesh.measure(c), measure[static_cast<std::size_t>(c)], tol));
  }
  mesh.reverse_orientation();
  for (Index c = 0; c < mesh.num_cells(); ++c) EXPECT_EQ(to_vector(mesh.cell_nodes(c)), before[static_cast<std::size_t>(c)]);
}

/// True if the normal at the centroid of each cell points away from the origin.
template <class T>
bool outwards(const fe::Mesh<T, 2, 3>& mesh) {
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    const auto [x, n] = mesh.normals(c, fe::reference_element<T, 2>(mesh.cell_shape(c)).centroid());
    if (!(x.col(0).dot(n.col(0)) > T(0))) return false;
  }
  return true;
}

}  // namespace

TYPED_TEST(MeshOrientation, ReversalKeepsTheGeometry) {
  using T = TypeParam;
  check_reversal(fe::test::triangle_grid<T>(2, 1, 3));
  check_reversal(fe::test::quad_grid<T>(2, 1, 2));
  check_reversal(fe::test::kuhn_cube<T>());
  check_reversal(fe::test::hex_grid<T>(1, 2));
  // Different orders per direction, and a line.
  fe::PointMatrix<T, 2> nodes(2, 6);
  nodes << 0, 1, 1, 0, 0, 1,
           0, 0, 2, 2, 1, 1;
  fe::Mesh<T, 2> anisotropic(nodes);
  IndexMatrix cell(6, 1);
  const fe::ScalarElement<T, 2> element(Family::Lagrange, Shape::quadrangle, {1, 2});
  // Nodes: the vertices, then the middle of the edges along y.
  for (int k = 0; k < 6; ++k) {
    const auto p = element.dof_points().col(k);
    const Eigen::Matrix<T, 2, 1> target(p(0), T(2) * p(1));
    Eigen::Index nearest = 0;
    (nodes.colwise() - target).colwise().squaredNorm().minCoeff(&nearest);
    cell(k, 0) = nearest;
  }
  anisotropic.add_cells({Family::Lagrange, Shape::quadrangle, {1, 2}, {}}, cell);
  check_reversal(std::move(anisotropic));
  fe::Mesh<T, 1> line(fe::PointMatrix<T, 1>::LinSpaced(3, 0, 2));
  IndexMatrix p2(3, 1);
  p2 << 0, 2, 1;
  line.add_cells({Family::Lagrange, Shape::line, 2, {}}, p2);
  check_reversal(std::move(line));
}

TYPED_TEST(MeshOrientation, PrismsAndPyramids) {
  using T = TypeParam;
  // mixed_3d lists its cells with both orientations and orients them: every determinant is then positive.
  auto mesh = fe::test::mixed_3d<T>();
  for (Index c = 0; c < mesh.num_cells(); ++c) EXPECT_GT(centroid_determinant(mesh, c), T(0)) << "cell " << c;
  EXPECT_EQ(mesh.orient(), 0);
  check_reversal(std::move(mesh));
  for (int p = 1; p <= 3; ++p) {
    SCOPED_TRACE("order " + std::to_string(p));
    check_reversal(fe::test::one_cell<T, 3>({Family::Lagrange, Shape::prism, p, {}}));
    check_reversal(fe::test::one_cell<T, 3>({Family::Lagrange, Shape::pyramid, p, {}}));
  }
}

TYPED_TEST(MeshOrientation, ReversalKeepsTheColours) {
  using T = TypeParam;
  fe::Mesh<T, 2> mesh = fe::test::triangle_grid<T>(1, 1, 2);
  for (Index e = 0; e < mesh.num_entities(1); ++e) mesh.colors(1)[e] = 10 + static_cast<int>(e);
  std::vector<std::pair<std::vector<Index>, int>> coloured;
  for (Index e = 0; e < mesh.num_entities(1); ++e)
    coloured.emplace_back(to_vector(mesh.entity_vertices(1, e)), 10 + static_cast<int>(e));
  mesh.reverse_orientation(1);
  for (const auto& [vertices, color] : coloured) {
    Index found = -1;
    for (Index e = 0; e < mesh.num_entities(1); ++e)
      if (to_vector(mesh.entity_vertices(1, e)) == vertices) found = e;
    ASSERT_GE(found, 0);
    EXPECT_EQ(mesh.colors(1)[found], color);
  }
}

TYPED_TEST(MeshOrientation, OrientVolumeCells) {
  using T = TypeParam;
  // Three of the six tetrahedra of the Kuhn cube are negatively oriented.
  fe::Mesh<T, 3> cube = fe::test::kuhn_cube<T>();
  EXPECT_EQ(cube.orient(), 3);
  for (Index c = 0; c < cube.num_cells(); ++c) EXPECT_GT(centroid_determinant(cube, c), T(0));
  EXPECT_EQ(cube.orient(), 0);
  // A grid of hexahedra with two reversed cells.
  fe::Mesh<T, 3> hexahedra = fe::test::hex_grid<T>(2, 2);
  hexahedra.reverse_orientation(2);
  hexahedra.reverse_orientation(5);
  EXPECT_EQ(hexahedra.orient(), 2);
  for (Index c = 0; c < hexahedra.num_cells(); ++c) EXPECT_GT(centroid_determinant(hexahedra, c), T(0));
}

TYPED_TEST(MeshOrientation, OrientClosedSurface) {
  using T = TypeParam;
  fe::Mesh<T, 2, 3> mesh = fe::test::octahedron<T>();
  ASSERT_TRUE(outwards(mesh));
  EXPECT_EQ(mesh.orient(), 0);
  mesh.reverse_orientation(1);
  mesh.reverse_orientation(6);
  EXPECT_EQ(mesh.orient(), 2);
  EXPECT_TRUE(outwards(mesh));
  // All inwards: every cell is turned, although the first one decides the propagation.
  mesh.reverse_orientation();
  EXPECT_EQ(mesh.orient(), 8);
  EXPECT_TRUE(outwards(mesh));
  // The same away from the origin: the enclosed volume does not depend on it.
  mesh.translate(Eigen::Matrix<T, 3, 1>(5, -3, 2));
  mesh.reverse_orientation(0);
  EXPECT_EQ(mesh.orient(), 1);
  mesh.translate(Eigen::Matrix<T, 3, 1>(-5, 3, -2));
  EXPECT_TRUE(outwards(mesh));
}

TYPED_TEST(MeshOrientation, OrientNonConformingSurface) {
  using T = TypeParam;
  // The octahedron with triangle 0 refined: the orientation crosses the hanging edges, and the surface stays closed
  auto mesh = fe::refine(fe::test::octahedron<T>(), {0}, fe::Conformity::non_conforming).mesh;
  ASSERT_FALSE(mesh.conforming());
  ASSERT_TRUE(outwards(mesh));
  Warnings warnings;
  EXPECT_EQ(mesh.orient(), 0);
  mesh.reverse_orientation(1);
  mesh.reverse_orientation(6);
  EXPECT_EQ(mesh.orient(), 2);
  EXPECT_TRUE(outwards(mesh));
  mesh.reverse_orientation();
  EXPECT_EQ(mesh.orient(), 11);
  EXPECT_TRUE(outwards(mesh));
  // The children only, which meet the other triangles at hanging edges only
  for (fe::Index c = 0; c < 4; ++c) mesh.reverse_orientation(c);
  EXPECT_EQ(mesh.orient(), 4);
  EXPECT_TRUE(outwards(mesh));
  EXPECT_TRUE(warnings.messages.empty());
}

TYPED_TEST(MeshOrientation, OrientClosedLineInThePlane) {
  using T = TypeParam;
  // Boundary of the unit square with segments in both directions.
  fe::PointMatrix<T, 2> corners(2, 4);
  corners << 0, 1, 1, 0,
             0, 0, 1, 1;
  fe::Mesh<T, 1, 2> mesh(std::move(corners));
  IndexMatrix segments(2, 4);
  segments << 1, 1, 3, 0,
              0, 2, 2, 3;  // (1, 0), (1, 2), (3, 2), (0, 3)
  mesh.add_cells({Family::Lagrange, Shape::line, 1, {}}, segments);
  EXPECT_EQ(mesh.orient(), 3);  // only (1, 2) already runs counterclockwise
  fe::PointMatrix<T, 1> middle(1, 1);
  middle << T(0.5);
  for (Index c = 0; c < 4; ++c) {
    const auto [x, n] = mesh.normals(c, middle);
    EXPECT_GT((x.col(0) - Eigen::Matrix<T, 2, 1>(T(0.5), T(0.5))).dot(n.col(0)), T(0)) << "cell " << c;
  }
}

TYPED_TEST(MeshOrientation, OpenSurfaceWarns) {
  using T = TypeParam;
  // The upper half of the octahedron, with one triangle turned over.
  const fe::Mesh<T, 2, 3> whole = fe::test::octahedron<T>();
  fe::Mesh<T, 2, 3> half(whole.nodes());
  IndexMatrix cells(3, 4);
  int k = 0;
  for (Index c = 0; c < whole.num_cells(); ++c) {
    const auto nodes = whole.cell_nodes(c);
    if (std::find(nodes.begin(), nodes.end(), Index(4)) == nodes.end()) continue;  // keep z >= 0
    for (int i = 0; i < 3; ++i) cells(i, k) = nodes[i];
    ++k;
  }
  half.add_cells({Family::Lagrange, Shape::triangle, 1, {}}, cells);
  ASSERT_TRUE(outwards(half));
  half.reverse_orientation(2);
  Warnings warnings;
  EXPECT_EQ(half.orient(), 1);
  EXPECT_TRUE(outwards(half));  // consistent with its first cell
  EXPECT_TRUE(warnings.contains("open parts"));
}

TYPED_TEST(MeshOrientation, NonOrientableAndNonManifoldWarn) {
  using T = TypeParam;
  // A Moebius band of three quadrangles: node x + 3 y of the strip [0, 3] x [0, 1], whose ends are glued with a
  // half turn; only the topology matters here.
  fe::Mesh<T, 2, 3> band(fe::PointMatrix<T, 3>::Random(3, 6));
  IndexMatrix quads(4, 3);
  quads << 0, 1, 2,
           1, 2, 3,
           4, 5, 0,
           3, 4, 5;
  band.add_cells({Family::Lagrange, Shape::quadrangle, 1, {}}, quads);
  {
    Warnings warnings;
    band.orient();
    EXPECT_TRUE(warnings.contains("not orientable"));
  }
  // Three panels around one edge.
  fe::Mesh<T, 2, 3> junction(fe::PointMatrix<T, 3>::Random(3, 5));
  IndexMatrix panels(3, 3);
  panels << 0, 0, 0,
            1, 1, 1,
            2, 3, 4;
  junction.add_cells({Family::Lagrange, Shape::triangle, 1, {}}, panels);
  Warnings warnings;
  junction.orient();
  EXPECT_TRUE(warnings.contains("more than two cells"));
}

TYPED_TEST(MeshOrientation, OrientLinesInSpace) {
  using T = TypeParam;
  // A wire in space with segments in both directions: no inside, so no warning.
  fe::Mesh<T, 1, 3> wire(fe::PointMatrix<T, 3>::Random(3, 4));
  IndexMatrix segments(2, 3);
  segments << 0, 2, 2,
              1, 1, 3;  // 0 -> 1, 2 -> 1, 2 -> 3
  wire.add_cells({Family::Lagrange, Shape::line, 1, {}}, segments);
  Warnings warnings;
  EXPECT_EQ(wire.orient(), 1);  // 2 -> 1 turns to 1 -> 2
  EXPECT_TRUE(warnings.messages.empty());
  // Every segment now starts where the previous one ends.
  EXPECT_EQ(to_vector(wire.cell_nodes(0)), (std::vector<Index>{0, 1}));
  EXPECT_EQ(to_vector(wire.cell_nodes(1)), (std::vector<Index>{1, 2}));
  EXPECT_EQ(to_vector(wire.cell_nodes(2)), (std::vector<Index>{2, 3}));
}
