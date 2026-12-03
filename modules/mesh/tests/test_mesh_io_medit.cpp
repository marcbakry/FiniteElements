// Tests of the Medit files (.mesh): elements of orders 1 to 4 and the ordering keywords of libMeshb, ViZiR 4's default
// order, files written by meshio 5.3 and gmsh 4.12, writing.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <sstream>
#include <string>
#include <vector>

#include "fe/mesh/io.hpp"
#include "fe/mesh/mesh.hpp"
#include "fe_test_helpers.hpp"
#include "test_files.hpp"
#include "test_meshes.hpp"

namespace {

using fe::Index;
using fe::MeshFormat;
using fe::Shape;
using fe::test::count;
using fe::test::data_file;
using fe::test::error_of;
using fe::test::lagrange;
using fe::test::output_file;
using fe::test::Warnings;

template <class T>
class MeshMedit : public ::testing::Test {};
TYPED_TEST_SUITE(MeshMedit, fe::test::Scalars);

using Lattice = std::vector<std::array<int, 3>>;

/// An ordering of ViZiR 4: for each node of the file order, its Bezier indices (barycentric coordinates times the order
/// for triangles and tetrahedra, barycentric coordinates in the bottom triangle then the level for prisms, coordinates
/// along the axes times the order for the other shapes).
struct ViZiROrdering {
  Shape shape;
  int order;
  const char* indices;
};

/// From the user guide of ViZiR 4 (March 2023, section 5.6): edges, triangles and quadrangles of orders 1 to 4,
/// tetrahedra, hexahedra, prisms and pyramids of orders 1 and 2. From its sample files (TetraP3.mesh, TetraP4.mesh,
/// HexQ3.mesh, HexQ4.mesh, PrismP3.mesh, PrismP4.mesh, PyramidP3.mesh, PyramidP4.mesh): tetrahedra, hexahedra, prisms
/// and pyramids of orders 3 and 4.
const ViZiROrdering vizir_orderings[] = {
    {Shape::line, 1, "0  1"},
    {Shape::line, 2, "0  2  1"},
    {Shape::line, 3, "0  3  1  2"},
    {Shape::line, 4, "0  4  1  2  3"},
    {Shape::triangle, 1, "1 0 0  0 1 0  0 0 1"},
    {Shape::triangle, 2, "2 0 0  0 2 0  0 0 2  1 1 0  0 1 1  1 0 1"},
    {Shape::triangle, 3, "3 0 0  0 3 0  0 0 3  2 1 0  1 2 0  0 2 1  0 1 2  1 0 2  2 0 1  1 1 1"},
    {Shape::triangle, 4,
     "4 0 0  0 4 0  0 0 4  3 1 0  2 2 0  1 3 0  0 3 1  0 2 2  0 1 3  1 0 3  2 0 2  3 0 1  2 1 1  "
     "1 2 1  1 1 2"},
    {Shape::quadrangle, 1, "0 0  1 0  1 1  0 1"},
    {Shape::quadrangle, 2, "0 0  2 0  2 2  0 2  1 0  2 1  1 2  0 1  1 1"},
    {Shape::quadrangle, 3, "0 0  3 0  3 3  0 3  1 0  2 0  3 1  3 2  2 3  1 3  0 2  0 1  1 1  2 1  2 2  1 2"},
    {Shape::quadrangle, 4,
     "0 0  4 0  4 4  0 4  1 0  2 0  3 0  4 1  4 2  4 3  3 4  2 4  1 4  0 3  0 2  0 1  1 1  3 1  "
     "3 3  1 3  2 1  3 2  2 3  1 2  2 2"},
    {Shape::tetrahedron, 1, "1 0 0 0  0 1 0 0  0 0 1 0  0 0 0 1"},
    {Shape::tetrahedron, 2, "2 0 0 0  0 2 0 0  0 0 2 0  0 0 0 2  1 1 0 0  0 1 1 0  1 0 1 0  1 0 0 1  0 1 0 1  0 0 1 1"},
    {Shape::tetrahedron, 3,
     "3 0 0 0  0 3 0 0  0 0 3 0  0 0 0 3  2 1 0 0  1 2 0 0  0 2 1 0  0 1 2 0  1 0 2 0  2 0 1 0  "
     "2 0 0 1  1 0 0 2  0 2 0 1  0 1 0 2  0 0 2 1  0 0 1 2  1 1 1 0  1 1 0 1  0 1 1 1  1 0 1 1"},
    {Shape::tetrahedron, 4,
     "4 0 0 0  0 4 0 0  0 0 4 0  0 0 0 4  3 1 0 0  2 2 0 0  1 3 0 0  0 3 1 0  0 2 2 0  0 1 3 0  "
     "1 0 3 0  2 0 2 0  3 0 1 0  3 0 0 1  2 0 0 2  1 0 0 3  0 3 0 1  0 2 0 2  0 1 0 3  0 0 3 1  "
     "0 0 2 2  0 0 1 3  2 1 1 0  1 2 1 0  1 1 2 0  2 1 0 1  1 2 0 1  1 1 0 2  0 2 1 1  0 1 2 1  "
     "0 1 1 2  1 0 2 1  2 0 1 1  1 0 1 2  1 1 1 1"},
    {Shape::hexahedron, 1, "0 0 0  1 0 0  1 1 0  0 1 0  0 0 1  1 0 1  1 1 1  0 1 1"},
    {Shape::hexahedron, 2,
     "0 0 0  2 0 0  2 2 0  0 2 0  0 0 2  2 0 2  2 2 2  0 2 2  1 0 0  2 1 0  1 2 0  0 1 0  1 0 2  "
     "2 1 2  1 2 2  0 1 2  0 0 1  2 0 1  2 2 1  0 2 1  1 1 0  1 1 2  1 0 1  2 1 1  1 2 1  0 1 1  "
     "1 1 1"},
    {Shape::hexahedron, 3,
     "0 0 0  3 0 0  3 3 0  0 3 0  0 0 3  3 0 3  3 3 3  0 3 3  1 0 0  2 0 0  3 1 0  3 2 0  2 3 0  "
     "1 3 0  0 2 0  0 1 0  1 0 3  2 0 3  3 1 3  3 2 3  2 3 3  1 3 3  0 2 3  0 1 3  0 0 1  0 0 2  "
     "3 0 1  3 0 2  3 3 1  3 3 2  0 3 1  0 3 2  1 1 0  2 1 0  2 2 0  1 2 0  1 1 3  2 1 3  2 2 3  "
     "1 2 3  1 0 1  2 0 1  2 0 2  1 0 2  3 1 1  3 2 1  3 2 2  3 1 2  2 3 1  1 3 1  1 3 2  2 3 2  "
     "0 2 1  0 1 1  0 1 2  0 2 2  1 1 1  2 1 1  2 2 1  1 2 1  1 1 2  2 1 2  2 2 2  1 2 2"},
    {Shape::hexahedron, 4,
     "0 0 0  4 0 0  4 4 0  0 4 0  0 0 4  4 0 4  4 4 4  0 4 4  1 0 0  2 0 0  3 0 0  4 1 0  4 2 0  "
     "4 3 0  3 4 0  2 4 0  1 4 0  0 3 0  0 2 0  0 1 0  1 0 4  2 0 4  3 0 4  4 1 4  4 2 4  4 3 4  "
     "3 4 4  2 4 4  1 4 4  0 3 4  0 2 4  0 1 4  0 0 1  0 0 2  0 0 3  4 0 1  4 0 2  4 0 3  4 4 1  "
     "4 4 2  4 4 3  0 4 1  0 4 2  0 4 3  1 1 0  3 1 0  3 3 0  1 3 0  2 1 0  3 2 0  2 3 0  1 2 0  "
     "2 2 0  1 1 4  3 1 4  3 3 4  1 3 4  2 1 4  3 2 4  2 3 4  1 2 4  2 2 4  1 0 1  3 0 1  3 0 3  "
     "1 0 3  2 0 1  3 0 2  2 0 3  1 0 2  2 0 2  4 1 1  4 3 1  4 3 3  4 1 3  4 2 1  4 3 2  4 2 3  "
     "4 1 2  4 2 2  3 4 1  1 4 1  1 4 3  3 4 3  2 4 1  1 4 2  2 4 3  3 4 2  2 4 2  0 3 1  0 1 1  "
     "0 1 3  0 3 3  0 2 1  0 1 2  0 2 3  0 3 2  0 2 2  1 1 1  3 1 1  3 3 1  1 3 1  1 1 3  3 1 3  "
     "3 3 3  1 3 3  2 1 1  3 2 1  2 3 1  1 2 1  2 1 3  3 2 3  2 3 3  1 2 3  1 1 2  3 1 2  3 3 2  "
     "1 3 2  2 2 1  2 2 3  2 1 2  3 2 2  2 3 2  1 2 2  2 2 2"},
    {Shape::prism, 1, "1 0 0 0  0 1 0 0  0 0 1 0  1 0 0 1  0 1 0 1  0 0 1 1"},
    {Shape::prism, 2,
     "2 0 0 0  0 2 0 0  0 0 2 0  2 0 0 2  0 2 0 2  0 0 2 2  1 1 0 0  0 1 1 0  1 0 1 0  1 1 0 2  0 1 1 2  "
     "1 0 1 2  2 0 0 1  0 2 0 1  0 0 2 1  1 1 0 1  0 1 1 1  1 0 1 1"},
    {Shape::prism, 3,
     "3 0 0 0  0 3 0 0  0 0 3 0  3 0 0 3  0 3 0 3  0 0 3 3  2 1 0 0  1 2 0 0  0 2 1 0  0 1 2 0  1 0 2 0  "
     "2 0 1 0  2 1 0 3  1 2 0 3  0 2 1 3  0 1 2 3  1 0 2 3  2 0 1 3  3 0 0 1  3 0 0 2  0 3 0 1  0 3 0 2  "
     "0 0 3 1  0 0 3 2  1 1 1 0  1 1 1 3  2 1 0 1  1 2 0 1  1 2 0 2  2 1 0 2  0 2 1 1  0 1 2 1  0 1 2 2  "
     "0 2 1 2  1 0 2 1  2 0 1 1  2 0 1 2  1 0 2 2  1 1 1 1  1 1 1 2"},
    {Shape::prism, 4,
     "4 0 0 0  0 4 0 0  0 0 4 0  4 0 0 4  0 4 0 4  0 0 4 4  3 1 0 0  2 2 0 0  1 3 0 0  0 3 1 0  0 2 2 0  "
     "0 1 3 0  1 0 3 0  2 0 2 0  3 0 1 0  3 1 0 4  2 2 0 4  1 3 0 4  0 3 1 4  0 2 2 4  0 1 3 4  1 0 3 4  "
     "2 0 2 4  3 0 1 4  4 0 0 1  4 0 0 2  4 0 0 3  0 4 0 1  0 4 0 2  0 4 0 3  0 0 4 1  0 0 4 2  0 0 4 3  "
     "2 1 1 0  1 2 1 0  1 1 2 0  2 1 1 4  1 2 1 4  1 1 2 4  3 1 0 1  1 3 0 1  1 3 0 3  3 1 0 3  2 2 0 1  "
     "1 3 0 2  2 2 0 3  3 1 0 2  2 2 0 2  0 3 1 1  0 1 3 1  0 1 3 3  0 3 1 3  0 2 2 1  0 1 3 2  0 2 2 3  "
     "0 3 1 2  0 2 2 2  1 0 3 1  3 0 1 1  3 0 1 3  1 0 3 3  2 0 2 1  3 0 1 2  2 0 2 3  1 0 3 2  2 0 2 2  "
     "2 1 1 1  1 2 1 1  1 1 2 1  2 1 1 3  1 2 1 3  1 1 2 3  2 1 1 2  1 2 1 2  1 1 2 2"},
    {Shape::pyramid, 1, "0 0 0  1 0 0  1 1 0  0 1 0  0 0 1"},
    {Shape::pyramid, 2, "0 0 0  2 0 0  2 2 0  0 2 0  0 0 2  1 0 0  2 1 0  1 2 0  0 1 0  0 0 1  1 0 1  1 1 1  0 1 1  1 1 0"},
    {Shape::pyramid, 3,
     "0 0 0  3 0 0  3 3 0  0 3 0  0 0 3  1 0 0  2 0 0  3 1 0  3 2 0  2 3 0  1 3 0  0 2 0  0 1 0  0 0 1  "
     "0 0 2  2 0 1  1 0 2  2 2 1  1 1 2  0 2 1  0 1 2  1 1 0  2 1 0  2 2 0  1 2 0  1 0 1  2 1 1  1 2 1  "
     "0 1 1  1 1 1"},
    {Shape::pyramid, 4,
     "0 0 0  4 0 0  4 4 0  0 4 0  0 0 4  1 0 0  2 0 0  3 0 0  4 1 0  4 2 0  4 3 0  3 4 0  2 4 0  1 4 0  "
     "0 3 0  0 2 0  0 1 0  0 0 1  0 0 2  0 0 3  3 0 1  2 0 2  1 0 3  3 3 1  2 2 2  1 1 3  0 3 1  0 2 2  "
     "0 1 3  1 1 0  3 1 0  3 3 0  1 3 0  2 1 0  3 2 0  2 3 0  1 2 0  2 2 0  1 0 1  2 0 1  1 0 2  3 1 1  "
     "3 2 1  2 1 2  2 3 1  1 3 1  1 2 2  0 2 1  0 1 1  0 1 2  1 1 1  2 1 1  2 2 1  1 2 1  1 1 2"},
};

/// True if the indices of a node start with barycentric coordinates (the first one going with vertex 0).
bool barycentric(Shape shape) { return shape == Shape::triangle || shape == Shape::tetrahedron || shape == Shape::prism; }

/// Lattice points (coordinates times the order) of the nodes listed by Bezier indices.
Lattice lattice_of_indices(Shape shape, const std::string& indices) {
  const int dim = fe::dimension(shape);
  const int per_node = barycentric(shape) ? dim + 1 : dim;
  std::istringstream in(indices);
  Lattice points;
  for (;;) {
    std::array<int, 4> b{0, 0, 0, 0};
    for (int j = 0; j < per_node; ++j) in >> b[static_cast<std::size_t>(j)];
    if (!in) break;
    std::array<int, 3> point{0, 0, 0};
    for (int a = 0; a < dim; ++a)
      point[static_cast<std::size_t>(a)] = b[static_cast<std::size_t>(a + (barycentric(shape) ? 1 : 0))];
    points.push_back(point);
  }
  return points;
}

/// Lattice points of the DOF points of an element, in our order.
template <int Dim>
Lattice dof_lattice(const fe::ElementKey& key) {
  const fe::ScalarElement<double, Dim> element(key);
  Lattice points;
  for (Index i = 0; i < element.dof_points().cols(); ++i) {
    std::array<int, 3> point{0, 0, 0};
    for (int a = 0; a < Dim; ++a)
      point[static_cast<std::size_t>(a)] = static_cast<int>(std::lround(element.dof_points()(a, i) * key.orders[a]));
    points.push_back(point);
  }
  return points;
}

Lattice dof_lattice(const fe::ElementKey& key) {
  switch (fe::dimension(key.shape)) {
    case 1:
      return dof_lattice<1>(key);
    case 2:
      return dof_lattice<2>(key);
    default:
      return dof_lattice<3>(key);
  }
}

TEST(MeshMedit, DefaultOrderIsTheOneOfViZiR) {
  for (const ViZiROrdering& ordering : vizir_orderings) {
    SCOPED_TRACE(std::string(fe::detail::name(ordering.shape)) + " of order " + std::to_string(ordering.order));
    const fe::ElementKey key = lagrange(ordering.shape, ordering.order);
    const Lattice theirs = lattice_of_indices(ordering.shape, ordering.indices);
    const Lattice ours = dof_lattice(key);
    const fe::Indices permutation = fe::node_permutation(key, MeshFormat::medit);
    ASSERT_EQ(theirs.size(), ours.size());
    ASSERT_EQ(static_cast<std::size_t>(permutation.size()), ours.size());
    for (std::size_t i = 0; i < ours.size(); ++i)
      EXPECT_EQ(theirs[static_cast<std::size_t>(permutation[static_cast<int>(i)])], ours[i]) << "node " << i;
  }
}

TYPED_TEST(MeshMedit, SameCubeAsGmsh) {
  using T = TypeParam;
  // The tetrahedra of cube_tet_binary.msh written by meshio, with the physical tags as references, and the reference
  // i % 7 on node i.
  const auto medit = fe::read_mesh<T, 3>(data_file("cube_tet.mesh"));
  const auto gmsh = fe::read_mesh<T, 3>(data_file("cube_tet_binary.msh"));
  ASSERT_EQ(medit.num_nodes(), gmsh.num_nodes());
  ASSERT_EQ(medit.num_cells(), gmsh.num_cells());
  for (Index i = 0; i < medit.num_nodes(); ++i) {
    EXPECT_TRUE(medit.nodes().col(i).isApprox(gmsh.nodes().col(i))) << "node " << i;
    EXPECT_EQ(medit.colors(0)[static_cast<std::size_t>(i)], static_cast<int>(i % 7));
  }
  for (Index c = 0; c < medit.num_cells(); ++c)
    EXPECT_EQ(fe::test::to_vector(medit.cell_nodes(c)), fe::test::to_vector(gmsh.cell_nodes(c)));
  EXPECT_EQ(medit.colors(3), gmsh.colors(3));
  EXPECT_EQ(medit.colors(2), gmsh.colors(2));
  EXPECT_EQ(medit.colors(1), gmsh.colors(1));
  for (int face = 1; face <= 6; ++face) EXPECT_EQ(count(medit.colors(2), face), 90);
}

TYPED_TEST(MeshMedit, SameCubeOfOrderTwoAsGmsh) {
  using T = TypeParam;
  // A cube of tetrahedra of order 2 written by gmsh 4.12 in both formats, with the physical tags as Medit references:
  // its Medit tetrahedra are not in the order of its .msh files (nodes 9 and 10 swapped).
  const auto medit = fe::read_mesh<T, 3>(data_file("cube_p2.mesh"));
  const auto gmsh = fe::read_mesh<T, 3>(data_file("cube_p2.msh"));
  ASSERT_EQ(medit.num_cells(), 100);
  ASSERT_EQ(gmsh.num_cells(), 100);
  for (Index c = 0; c < medit.num_cells(); ++c) {
    ASSERT_TRUE(medit.cell_key(c) == gmsh.cell_key(c)) << "cell " << c;
    const fe::Span<Index> a = medit.cell_nodes(c), b = gmsh.cell_nodes(c);
    for (Index k = 0; k < a.size(); ++k)
      EXPECT_LE((medit.nodes().col(a[k]) - gmsh.nodes().col(b[k])).norm(), fe::test::tolerance<T>(10))
          << "cell " << c << ", node " << k;
  }
  EXPECT_EQ(count(medit.colors(3), 1), 100);
  EXPECT_EQ(count(medit.colors(2), 2), 14);
  EXPECT_EQ(count(gmsh.colors(2), 2), 14);
  EXPECT_EQ(count(medit.colors(1), 3), 2);
  EXPECT_EQ(count(gmsh.colors(1), 3), 2);
}

/// Writes a mesh as a Medit file and reads it back; the file has ordering keywords if the order is 2 or more.
template <class T, int Dim>
void expect_round_trip(const fe::Mesh<T, Dim>& mesh, const std::string& name, int order) {
  SCOPED_TRACE(name);
  const std::string path = output_file(name);
  fe::write_mesh(mesh, path);
  EXPECT_EQ(fe::test::file_text(path).find("Ordering") != std::string::npos, order > 1);
  fe::test::expect_same_mesh(mesh, fe::read_mesh<T, Dim>(path), false);
}

TYPED_TEST(MeshMedit, OrdersOneToFour) {
  using T = TypeParam;
  for (int p = 1; p <= 4; ++p) {
    const std::string order = std::to_string(p);
    auto triangles = fe::test::triangle_grid<T>(2, 1, p);
    triangles.colors(2) << 1, 2, 3, 4;
    triangles.colors(1)[0] = 5;
    triangles.colors(1)[3] = 6;
    triangles.colors(0)[1] = 7;
    expect_round_trip(triangles, "triangles_" + order + ".mesh", p);
    auto quadrangles = fe::test::quad_grid<T>(2, 1, p);
    quadrangles.colors(2) << 1, 2;
    quadrangles.colors(1)[2] = 3;
    expect_round_trip(quadrangles, "quadrangles_" + order + ".mesh", p);
    auto hexahedra = fe::test::hex_grid<T>(2, p);
    for (Index c = 0; c < hexahedra.num_cells(); ++c) hexahedra.colors(3)[c] = static_cast<int>(c);
    hexahedra.colors(2)[1] = 4;
    hexahedra.colors(1)[5] = 2;
    expect_round_trip(hexahedra, "hexahedra_" + order + ".mesh", p);
    auto prism = fe::test::one_cell<T, 3>(lagrange(Shape::prism, p));
    prism.colors(3)[0] = 3;
    prism.colors(2)[0] = 4;
    prism.colors(2)[3] = 5;
    expect_round_trip(prism, "prism_" + order + ".mesh", p);
    auto pyramid = fe::test::one_cell<T, 3>(lagrange(Shape::pyramid, p));
    pyramid.colors(2)[0] = 2;
    pyramid.colors(2)[4] = 6;
    pyramid.colors(1)[7] = 1;
    expect_round_trip(pyramid, "pyramid_" + order + ".mesh", p);
    auto tetrahedron = fe::test::one_cell<T, 3>(lagrange(Shape::tetrahedron, p));
    tetrahedron.colors(3)[0] = 9;
    tetrahedron.colors(2)[2] = 8;
    tetrahedron.colors(1)[4] = 7;
    tetrahedron.colors(0)[3] = 6;
    expect_round_trip(tetrahedron, "tetrahedron_" + order + ".mesh", p);
  }
  // The ordering keyword comes before its elements.
  const std::string path = output_file("triangles_2.mesh");
  const std::string text = fe::test::file_text(path);
  EXPECT_NE(text.find("TrianglesP2Ordering\n6\n2 0 0\n0 2 0\n0 0 2\n1 1 0\n0 1 1\n1 0 1\n\nTrianglesP2\n4\n"),
            std::string::npos);
  EXPECT_NE(text.find("EdgesP2Ordering\n3\n0\n2\n1\n\nEdgesP2\n"), std::string::npos);
}

TYPED_TEST(MeshMedit, OrderingKeywords) {
  using T = TypeParam;
  const auto read = [](const std::string& name, const std::string& text) {
    const std::string path = output_file(name);
    fe::test::write_text(path, text);
    return fe::read_mesh<T, 2>(path);
  };
  // The two files of the user guide of ViZiR 4 (listings 1 and 2): the same triangle of order 2, its nodes numbered
  // in two ways.
  const std::string head = "MeshVersionFormatted 3\nDimension 2\n";
  const std::string vertices_1 = "Vertices\n6\n0.0 0.0 1\n1.0 0.15 2\n0.0 1.0 3\n0.5 0.2 4\n0.55 0.65 5\n-0.1 0.5 6\n";
  const std::string vertices_2 = "Vertices\n6\n0.0 0.0 1\n0.5 0.2 4\n1.0 0.15 2\n0.55 0.65 5\n0.0 1.0 3\n-0.1 0.5 6\n";
  const std::string ordering_1 = "TrianglesP2Ordering\n6\n2 0 0\n0 2 0\n0 0 2\n1 1 0\n0 1 1\n1 0 1\n";
  const std::string ordering_2 = "TrianglesP2Ordering\n6\n2 0 0\n1 1 0\n0 2 0\n0 1 1\n0 0 2\n1 0 1\n";
  const std::string triangle = "TrianglesP2\n1\n1 2 3 4 5 6 1\n";
  const std::vector<std::string> files{
      head + vertices_1 + ordering_1 + triangle + "End\n",  // listing 1
      head + vertices_1 + triangle + "End\n",               // the default order, without ordering keyword
      head + vertices_2 + ordering_2 + triangle + "End\n",  // listing 2
      head + vertices_2 + triangle + ordering_2 + "End\n",  // the ordering after the elements
  };
  // Our node k is the node of listing 1 at the lattice point of our DOF point k.
  const T x[6] = {T(0), T(1), T(0), T(0.5), T(0.55), T(-0.1)}, y[6] = {T(0), T(0.15), T(1), T(0.2), T(0.65), T(0.5)};
  const Lattice listing = lattice_of_indices(Shape::triangle, "2 0 0  0 2 0  0 0 2  1 1 0  0 1 1  1 0 1");
  const Lattice ours = dof_lattice(lagrange(Shape::triangle, 2));
  for (std::size_t f = 0; f < files.size(); ++f) {
    SCOPED_TRACE("file " + std::to_string(f));
    const auto mesh = read("listing_" + std::to_string(f) + ".mesh", files[f]);
    ASSERT_EQ(mesh.num_cells(), 1);
    for (std::size_t k = 0; k < 6; ++k) {
      const auto node = static_cast<std::size_t>(std::find(listing.begin(), listing.end(), ours[k]) - listing.begin());
      ASSERT_LT(node, std::size_t(6));
      const Index i = mesh.cell_nodes(0)[static_cast<Index>(k)];
      EXPECT_EQ(mesh.nodes()(0, i), x[node]) << "node " << k;
      EXPECT_EQ(mesh.nodes()(1, i), y[node]) << "node " << k;
    }
  }
  // An ordering of order 1 can turn the vertices.
  const auto turned = read("turned.mesh",
                           "MeshVersionFormatted 2\nDimension 2\nVertices\n3\n0 0 0\n1 0 0\n0 1 0\n"
                           "TrianglesP1Ordering\n3\n0 1 0\n0 0 1\n1 0 0\nTriangles\n1\n1 2 3 7\nEnd\n");
  EXPECT_EQ(fe::test::to_vector(turned.cell_nodes(0)), (std::vector<Index>{2, 0, 1}));
  // Tetrahedra of order 2 in the order of the .msh files of Gmsh (nodes 9 and 10 swapped), declared by their ordering.
  const std::string vertices = "0 0 0 0\n1 0 0 0\n0 1 0 0\n0 0 1 0\n0.5 0 0 0\n0.5 0.5 0 0\n0 0.5 0 0\n0 0 0.5 0\n";
  const std::string tetrahedron = "TetrahedraP2\n1\n1 2 3 4 5 6 7 8 9 10 1\nEnd\n";
  const std::string as_gmsh = "MeshVersionFormatted 2\nDimension 3\nVertices\n10\n" + vertices +
                              "0 0.5 0.5 0\n0.5 0 0.5 0\nTetrahedraP2Ordering\n10\n2 0 0 0\n0 2 0 0\n0 0 2 0\n"
                              "0 0 0 2\n1 1 0 0\n0 1 1 0\n1 0 1 0\n1 0 0 1\n0 0 1 1\n0 1 0 1\n" + tetrahedron;
  const std::string as_default = "MeshVersionFormatted 2\nDimension 3\nVertices\n10\n" + vertices +
                                 "0.5 0 0.5 0\n0 0.5 0.5 0\n" + tetrahedron;
  const std::string gmsh_path = output_file("tetrahedron_gmsh.mesh"), default_path = output_file("tetrahedron.mesh");
  fe::test::write_text(gmsh_path, as_gmsh);
  fe::test::write_text(default_path, as_default);
  const auto a = fe::read_mesh<T, 3>(gmsh_path), b = fe::read_mesh<T, 3>(default_path);
  ASSERT_EQ(a.num_cells(), 1);
  ASSERT_EQ(b.num_cells(), 1);
  for (Index k = 0; k < 10; ++k)
    EXPECT_TRUE(a.nodes().col(a.cell_nodes(0)[k]) == b.nodes().col(b.cell_nodes(0)[k])) << "node " << k;
}

TYPED_TEST(MeshMedit, Errors) {
  using T = TypeParam;
  const auto message = [](const std::string& text) {
    const std::string path = output_file("error.mesh");
    fe::test::write_text(path, text);
    return error_of([&] { fe::read_mesh<T, 2>(path); });
  };
  const std::string start = "MeshVersionFormatted 2\nDimension 2\n";
  const std::string vertices = "Vertices\n6\n0 0 1\n1 0 1\n0 1 1\n0.5 0 1\n0.5 0.5 1\n0 0.5 1\n";
  const std::string triangle = "TrianglesP2\n1\n1 2 3 4 5 6 3\nEnd\n";
  const std::string ordering = "TrianglesP2Ordering\n6\n";
  EXPECT_EQ(message(start + "# a comment\n" + vertices + triangle), "");
  EXPECT_EQ(message(start + "BezierBasis\n0\n" + vertices + triangle), "");
  const auto expect_error = [&](const std::string& text, const std::string& expected) {
    const std::string error = message(text);
    EXPECT_NE(error.find(expected), std::string::npos) << error;
  };
  expect_error(start + "BezierBasis\n1\n" + vertices + triangle, "Bezier control points (BezierBasis 1)");
  expect_error(start + vertices + "TrianglesP2Ordering\n5\n2 0 0\n0 2 0\n0 0 2\n1 1 0\n0 1 1\n" + triangle,
               "TrianglesP2Ordering: 5 nodes instead of 6");
  expect_error(start + vertices + ordering + "3 0 0\n0 2 0\n0 0 2\n1 1 0\n0 1 1\n1 0 1\n" + triangle,
               "Bezier index 3 outside 0 to 2");
  expect_error(start + vertices + ordering + "1 0 0\n0 2 0\n0 0 2\n1 1 0\n0 1 1\n1 0 1\n" + triangle,
               "Bezier indices adding up to 1 instead of 2");
  expect_error(start + vertices + ordering + "2 0 0\n2 0 0\n0 0 2\n1 1 0\n0 1 1\n1 0 1\n" + triangle,
               "two nodes with the same Bezier indices");
  // Quadrangles of order 2 under the keyword of order 1, as gmsh 4.12 writes them.
  expect_error(start + "Vertices\n9\n0 0 1\n1 0 1\n1 1 1\n0 1 1\n0.5 0 1\n1 0.5 1\n0.5 1 1\n0 0.5 1\n0.5 0.5 1\n"
                       "Quadrilaterals\n1\n1 2 3 4 5 6 7 8 9 1\nEnd\n",
               "number 6 where a keyword is expected");
  // The barycentric indices of a prism (the first three) add up to the order; its level is apart.
  const std::string prisms = output_file("prisms.mesh");
  fe::test::write_text(prisms, "MeshVersionFormatted 2\nDimension 3\nVertices\n1\n0 0 0 0\nPrismsP1Ordering\n6\n"
                               "1 0 0 0\n0 1 0 0\n0 0 1 0\n1 0 0 1\n0 1 0 1\n1 0 1 1\nEnd\n");
  const std::string sum = error_of([&] { fe::read_mesh<T, 3>(prisms); });
  EXPECT_NE(sum.find("PrismsP1Ordering: Bezier indices adding up to 2 instead of 1"), std::string::npos) << sum;
  // No Medit keyword beyond order 4.
  const std::string written = error_of([] { fe::write_mesh(fe::test::triangle_grid<T>(1, 1, 5), output_file("p5.mesh")); });
  EXPECT_NE(written.find("the Medit format cannot store Lagrange triangle of order 5 cells"), std::string::npos) << written;
}

TYPED_TEST(MeshMedit, ReferencesAreKeptAsTheyAre) {
  using T = TypeParam;
  auto mesh = fe::test::kuhn_cube<T>();
  mesh.colors(3) << 0, 1, 2, -1, -3, 5;
  mesh.colors(2)[0] = 0;
  mesh.colors(2)[3] = 4;
  mesh.colors(1)[2] = -2;
  mesh.colors(0) << 0, 1, 2, 3, 4, 5, 6, -1;
  fe::Vector<T> values = mesh.nodes().row(0).transpose();
  Warnings warnings;
  const std::string path = output_file("references.mesh");
  fe::write_mesh(mesh, path, {{"values", values}});
  EXPECT_TRUE(warnings.contains("Medit files have no data arrays"));
  fe::test::expect_same_mesh(mesh, fe::read_mesh<T, 3>(path), false);
}

TYPED_TEST(MeshMedit, PlaneMeshes) {
  using T = TypeParam;
  auto mesh = fe::test::quad_grid<T>(3, 2);
  mesh.colors(2) << 1, 2, 3, 4, 5, 6;
  const std::string path = output_file("plane.mesh");
  fe::write_mesh(mesh, path);
  EXPECT_NE(fe::test::file_text(path).find("Dimension 2\n"), std::string::npos);
  fe::test::expect_same_mesh(mesh, fe::read_mesh<T, 2>(path), false);
}

}  // namespace
