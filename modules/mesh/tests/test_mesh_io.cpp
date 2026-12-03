// Tests of read_mesh, write_mesh and node_permutation whatever the format: choice of the format, round trips of the
// colours, data arrays, cells written as other elements, errors.

#include <gtest/gtest.h>

#include <algorithm>
#include <numeric>
#include <string>
#include <vector>

#include "fe/mesh/io.hpp"
#include "fe/mesh/mesh.hpp"
#include "fe_test_helpers.hpp"
#include "test_files.hpp"
#include "test_meshes.hpp"

namespace {

using fe::Family;
using fe::Index;
using fe::MeshFormat;
using fe::Shape;
using fe::test::data_file;
using fe::test::error_of;
using fe::test::lagrange;
using fe::test::output_file;
using fe::test::Warnings;

template <class T>
class MeshFiles : public ::testing::Test {};
TYPED_TEST_SUITE(MeshFiles, fe::test::Scalars);

TEST(MeshFiles, NodePermutations) {
  for (const MeshFormat format : {MeshFormat::gmsh, MeshFormat::medit, MeshFormat::vtk, MeshFormat::vtu})
    for (const Shape shape : {Shape::line, Shape::triangle, Shape::quadrangle, Shape::tetrahedron, Shape::hexahedron})
      for (int p = 1; p <= 4; ++p) {
        const fe::Indices permutation = fe::node_permutation(lagrange(shape, p), format);
        std::vector<int> sorted(permutation.begin(), permutation.end());
        std::sort(sorted.begin(), sorted.end());
        std::vector<int> identity(sorted.size());
        std::iota(identity.begin(), identity.end(), 0);
        EXPECT_EQ(sorted, identity);
      }
  // Order 1: the vertices are in the order of module 0.
  const fe::Indices tetrahedron = fe::node_permutation(lagrange(Shape::tetrahedron, 1), MeshFormat::gmsh);
  EXPECT_EQ(std::vector<int>(tetrahedron.begin(), tetrahedron.end()), (std::vector<int>{0, 1, 2, 3}));
  // Elements that a format does not have.
  EXPECT_NE(error_of([] { fe::node_permutation(lagrange(Shape::triangle, 5), MeshFormat::medit); }), "");
  EXPECT_NE(error_of([] { fe::node_permutation(lagrange(Shape::quadrangle, fe::Orders{1, 2}), MeshFormat::gmsh); }), "");
  EXPECT_NE(error_of([] { fe::node_permutation(lagrange(Shape::quadrangle, fe::Orders{1, 2}), MeshFormat::vtk); }), "");
  EXPECT_EQ(fe::node_permutation(lagrange(Shape::quadrangle, fe::Orders{1, 2}), MeshFormat::vtu).size(), 6);
}

TEST(MeshFiles, NodePermutationsOfPrismsAndPyramids) {
  for (const MeshFormat format : {MeshFormat::gmsh, MeshFormat::medit, MeshFormat::vtk, MeshFormat::vtu})
    for (const Shape shape : {Shape::prism, Shape::pyramid})
      for (int p = 1; p <= 4; ++p) {
        // VTK 9.3 has no Lagrange pyramid.
        if (shape == Shape::pyramid && p > 1 && (format == MeshFormat::vtk || format == MeshFormat::vtu)) {
          EXPECT_NE(error_of([&] { fe::node_permutation(lagrange(shape, p), format); }), "");
          continue;
        }
        const fe::Indices permutation = fe::node_permutation(lagrange(shape, p), format);
        std::vector<int> sorted(permutation.begin(), permutation.end());
        std::sort(sorted.begin(), sorted.end());
        std::vector<int> identity(sorted.size());
        std::iota(identity.begin(), identity.end(), 0);
        EXPECT_EQ(sorted, identity);
        // The vertices come first, in the order of module 0.
        for (int v = 0; v < fe::num_vertices(shape); ++v) EXPECT_EQ(permutation[v], v);
      }
}

TYPED_TEST(MeshFiles, PrismsAndPyramidsInEveryFormat) {
  using T = TypeParam;
  auto mixed = fe::test::mixed_3d<T>();
  for (Index c = 0; c < mixed.num_cells(); ++c) mixed.colors(3)[c] = static_cast<int>(c + 1);
  for (const char* name : {"mixed.msh", "mixed.vtk", "mixed.vtu"}) {
    SCOPED_TRACE(name);
    fe::write_mesh(mixed, output_file(name));
    fe::test::expect_same_mesh(mixed, fe::read_mesh<T, 3>(output_file(name)), false);
  }
  // Medit gathers the cells by kind (tetrahedra, hexahedra, prisms, pyramids): the same cells in another order.
  fe::write_mesh(mixed, output_file("mixed.mesh"));
  const auto medit = fe::read_mesh<T, 3>(output_file("mixed.mesh"));
  ASSERT_EQ(medit.num_cells(), mixed.num_cells());
  const std::vector<Shape> shapes{Shape::tetrahedron, Shape::hexahedron, Shape::prism, Shape::pyramid,
                                  Shape::pyramid,     Shape::pyramid,    Shape::pyramid, Shape::pyramid, Shape::pyramid};
  const std::vector<int> colors{9, 7, 8, 1, 2, 3, 4, 5, 6};
  for (Index c = 0; c < medit.num_cells(); ++c) {
    EXPECT_EQ(medit.cell_shape(c), shapes[static_cast<std::size_t>(c)]) << "cell " << c;
    const Index source = colors[static_cast<std::size_t>(c)] - 1;
    EXPECT_EQ(medit.colors(3)[static_cast<std::size_t>(c)], colors[static_cast<std::size_t>(c)]);
    EXPECT_NEAR(medit.measure(c), mixed.measure(source), fe::test::tolerance<T>(100)) << "cell " << c;
    const fe::Matrix<T> x = medit.map(c, fe::reference_element<T, 3>(medit.cell_shape(c)).centroid());
    const fe::Matrix<T> y = mixed.map(source, fe::reference_element<T, 3>(medit.cell_shape(c)).centroid());
    EXPECT_LE((x - y).norm(), fe::test::tolerance<T>(100)) << "cell " << c;
  }
  for (int p = 2; p <= 4; ++p) {
    const std::string order = std::to_string(p);
    const auto prism = fe::test::one_cell<T, 3>(lagrange(Shape::prism, p));
    const auto pyramid = fe::test::one_cell<T, 3>(lagrange(Shape::pyramid, p));
    for (const char* extension : {".msh", ".mesh", ".vtk", ".vtu"}) {
      SCOPED_TRACE(order + extension);
      const std::string path = output_file("prism_" + order + extension);
      fe::write_mesh(prism, path);
      fe::test::expect_same_mesh(prism, fe::read_mesh<T, 3>(path), false);
      const std::string other = output_file("pyramid_" + order + extension);
      if (std::string(extension) == ".vtk" || std::string(extension) == ".vtu") {
        // VTK 9.3 has no Lagrange pyramid, and no pyramid of lower order reproduces this one.
        const std::string message = error_of([&] { fe::write_mesh(pyramid, other); });
        EXPECT_NE(message.find("cannot store Lagrange pyramid of order " + order), std::string::npos) << message;
        continue;
      }
      fe::write_mesh(pyramid, other);
      fe::test::expect_same_mesh(pyramid, fe::read_mesh<T, 3>(other), false);
    }
  }
}

TYPED_TEST(MeshFiles, FormatFromTheExtension) {
  using T = TypeParam;
  const auto mesh = fe::test::quad_grid<T>(1, 1);
  const std::string message = error_of([&] { fe::write_mesh(mesh, output_file("mesh.stl")); });
  EXPECT_NE(message.find("unknown extension"), std::string::npos) << message;
  EXPECT_NE(error_of([] { fe::read_mesh<T, 2>(data_file("generate.py")); }), "");
  EXPECT_NE(error_of([] { fe::read_mesh<T, 2>(data_file("missing.msh")); }).find("cannot open"), std::string::npos);
  const std::string upper = output_file("MESH.MSH");
  fe::write_mesh(mesh, upper);
  fe::test::expect_same_mesh(mesh, fe::read_mesh<T, 2>(upper));
}

TYPED_TEST(MeshFiles, ColoursOfEveryDimensionInEveryFormat) {
  using T = TypeParam;
  auto mesh = fe::test::hex_grid<T>(2, 1);
  for (Index c = 0; c < mesh.num_cells(); ++c) mesh.colors(3)[c] = static_cast<int>(1 + c);
  for (Index f = 0; f < mesh.num_entities(2); f += 3) mesh.colors(2)[f] = static_cast<int>(20 + f % 4);
  for (Index e = 0; e < mesh.num_entities(1); e += 5) mesh.colors(1)[e] = 30;
  for (Index i = 0; i < mesh.num_nodes(); i += 4) mesh.colors(0)[i] = 40;
  for (const char* name : {"colours.msh", "colours.vtk", "colours.vtu", "colours.mesh"}) {
    SCOPED_TRACE(name);
    const std::string path = output_file(name);
    fe::write_mesh(mesh, path);
    fe::test::expect_same_mesh(mesh, fe::read_mesh<T, 3>(path), false);
  }
}

TYPED_TEST(MeshFiles, MeshesOfPointsAndEmptyMeshes) {
  using T = TypeParam;
  fe::PointMatrix<T, 2> nodes(2, 3);
  nodes << 0, 1, 2, 0, 0, 1;
  fe::Mesh<T, 0, 2> points(nodes);
  fe::IndexMatrix cells(1, 3);
  cells << 0, 1, 2;
  points.add_cells(lagrange(Shape::point, 1), cells, {7, 8, 9});
  const fe::Mesh<T, 2> empty;
  for (const char* name : {"mesh.msh", "mesh.vtk", "mesh.vtu"}) {
    SCOPED_TRACE(name);
    const std::string path = output_file(std::string("points_") + name);
    fe::write_mesh(points, path);
    fe::test::expect_same_mesh(points, fe::read_mesh<T, 0, 2>(path), false);
    const std::string empty_path = output_file(std::string("empty_") + name);
    fe::write_mesh(empty, empty_path);
    const auto read = fe::read_mesh<T, 2>(empty_path);
    EXPECT_EQ(read.num_cells(), 0);
    EXPECT_EQ(read.num_nodes(), 0);
  }
  EXPECT_NE(error_of([&] { fe::write_mesh(points, output_file("points.mesh")); }).find("cannot store"), std::string::npos);
}

TYPED_TEST(MeshFiles, CellsWrittenAsOtherElements) {
  using T = TypeParam;
  // Two quadrangles of order 3 with Gauss-Lobatto nodes, bent: VTK files have equispaced nodes.
  const auto grid = fe::test::quad_grid<T>(2, 1, 3);
  const fe::ElementKey gll{Family::Lagrange, Shape::quadrangle, 3, {fe::NodeFamily::gauss_lobatto, {}}};
  const fe::ScalarElement<T, 2> lobatto(gll);
  fe::PointMatrix<T, 2> x(2, 2 * lobatto.size());
  fe::IndexMatrix cells(lobatto.size(), 2);
  for (Index c = 0; c < 2; ++c) {
    const fe::Matrix<T> points = grid.map(c, lobatto.dof_points());
    for (int k = 0; k < lobatto.size(); ++k) {
      x.col(c * lobatto.size() + k) << points(0, k), points(1, k) + T(0.1) * points(0, k) * points(0, k);
      cells(k, c) = c * lobatto.size() + k;
    }
  }
  fe::Mesh<T, 2> curved(std::move(x));
  curved.add_cells(gll, cells, {3, 4});
  const fe::Vector<T> u = curved.nodes().row(1).transpose();
  for (const char* name : {"curved.vtk", "curved.vtu", "curved.msh", "curved.mesh"}) {
    SCOPED_TRACE(name);
    Warnings warnings;
    const std::string path = output_file(name);
    fe::write_mesh(curved, path, {{"u", u}});
    EXPECT_TRUE(warnings.contains("2 cells are written as equispaced Lagrange cells"));
    const auto read = fe::read_mesh<T, 2>(path);
    ASSERT_EQ(read.num_cells(), 2);
    EXPECT_EQ(read.colors(2), (std::vector<int>{3, 4}));
    // Same geometry: the maps agree at any point.
    fe::PointMatrix<T, 2> xi(2, 3);
    xi << T(0.1), T(0.5), T(0.9), T(0.3), T(0.7), T(0.2);
    for (Index c = 0; c < 2; ++c) {
      EXPECT_TRUE(read.cell_key(c) == fe::normalize(lagrange(Shape::quadrangle, 3)));
      EXPECT_TRUE(read.map(c, xi).isApprox(curved.map(c, xi), fe::test::tolerance<T>(1000)));
    }
  }
  // Different orders per direction in Gmsh: the largest order in every direction.
  const fe::ElementKey anisotropic = lagrange(Shape::quadrangle, fe::Orders{1, 2});
  const fe::ScalarElement<T, 2> element(anisotropic);
  fe::Mesh<T, 2> strip(element.dof_points());
  fe::IndexMatrix cell(element.size(), 1);
  for (int k = 0; k < element.size(); ++k) cell(k, 0) = k;
  strip.add_cells(anisotropic, cell);
  Warnings warnings;
  const std::string path = output_file("anisotropic.msh");
  fe::write_mesh(strip, path);
  EXPECT_TRUE(warnings.contains("1 cells are written as equispaced Lagrange cells"));
  const auto read = fe::read_mesh<T, 2>(path);
  EXPECT_TRUE(read.cell_key(0) == fe::normalize(lagrange(Shape::quadrangle, 2)));
  EXPECT_NEAR(read.measure(0), strip.measure(0), fe::test::tolerance<T>(100));
}

TYPED_TEST(MeshFiles, InvalidDataArrays) {
  using T = TypeParam;
  const auto mesh = fe::test::quad_grid<T>(2, 1);  // 6 nodes, 2 cells
  const fe::Vector<T> wrong(5);
  const fe::Matrix<T> per_node = fe::Matrix<T>::Zero(4, 6);
  const fe::Vector<T> per_cell = fe::Vector<T>::Zero(2);
  const std::string path = output_file("data.vtu");
  EXPECT_NE(error_of([&] { fe::write_mesh(mesh, path, {{"wrong", wrong}}); }).find("expected one column (or one value) per node (6)"),
            std::string::npos);
  EXPECT_NE(error_of([&] { fe::write_mesh(mesh, path, {{"color", per_cell, true}}); }).find("name of the colour arrays"),
            std::string::npos);
  EXPECT_NE(error_of([&] { fe::write_mesh(mesh, path, {{"", per_cell, true}}); }).find("no name"), std::string::npos);
  EXPECT_EQ(error_of([&] { fe::write_mesh(mesh, path, {{"tensor", per_node}, {"cells", per_cell, true}}); }), "");
  // A row-major matrix: one column per node too.
  const Eigen::Matrix<T, 2, Eigen::Dynamic, Eigen::RowMajor> rows = mesh.nodes();
  EXPECT_EQ(error_of([&] { fe::write_mesh(mesh, path, {{"rows", rows}}); }), "");
}

TYPED_TEST(MeshFiles, ReadingErrors) {
  using T = TypeParam;
  // A surface file read as a volume mesh.
  const std::string dimension = error_of([] { fe::read_mesh<T, 3>(data_file("disk_p2.msh")); });
  EXPECT_NE(dimension.find("no element of dimension 3 (the file has elements of dimension 0, 1, 2)"), std::string::npos)
      << dimension;
  // A surface in space read in the plane.
  const auto octahedron = fe::test::octahedron<T>();
  const std::string path = output_file("octahedron.msh");
  fe::write_mesh(octahedron, path);
  const std::string plane = error_of([&] { fe::read_mesh<T, 2>(path); });
  EXPECT_NE(plane.find("nonzero coordinate 2"), std::string::npos) << plane;
  fe::test::expect_same_mesh(octahedron, fe::read_mesh<T, 2, 3>(path));
  // A file that is not what its extension says.
  const std::string text = output_file("text.vtu");
  fe::test::write_text(text, "not a mesh");
  EXPECT_NE(error_of([&] { fe::read_mesh<T, 2>(text); }), "");
  fe::test::write_text(output_file("text.msh"), "$MeshFormat\n3.0 0 8\n$EndMeshFormat\n");
  EXPECT_NE(error_of([&] { fe::read_mesh<T, 2>(output_file("text.msh")); }).find("unsupported MSH version"), std::string::npos);
}

}  // namespace
