// Tests of the Gmsh files (.msh): reading versions 2.2, 4.1 and 4.2, text and binary, files written by gmsh 4.12 and
// gmsh 5; writing version 4.1.

#include <gtest/gtest.h>

#include <cmath>
#include <map>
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
using fe::Shape;
using fe::test::count;
using fe::test::data_file;
using fe::test::error_of;
using fe::test::lagrange;
using fe::test::output_file;
using fe::test::ReferenceCell;
using fe::test::Warnings;

template <class T>
class MeshGmsh : public ::testing::Test {};
TYPED_TEST_SUITE(MeshGmsh, fe::test::Scalars);

/// The elements of the reference files, in the order of data/generate.py; colour = Gmsh type.
std::vector<ReferenceCell> gmsh_reference() {
  std::vector<ReferenceCell> table{{15, lagrange(Shape::point, 1)}};
  const int lines[] = {1, 8, 26, 27, 28, 62, 63, 64, 65, 66};
  const int triangles[] = {2, 9, 21, 23, 25, 42, 43, 44, 45, 46};
  const int quadrangles[] = {3, 10, 36, 37, 38, 47, 48, 49, 50, 51};
  for (int p = 1; p <= 10; ++p) table.push_back({lines[p - 1], lagrange(Shape::line, p)});
  for (int p = 1; p <= 10; ++p) table.push_back({triangles[p - 1], lagrange(Shape::triangle, p)});
  for (int p = 1; p <= 10; ++p) table.push_back({quadrangles[p - 1], lagrange(Shape::quadrangle, p)});
  table.push_back({16, fe::test::serendipity(Shape::quadrangle, 2)});
  table.push_back({39, fe::test::serendipity(Shape::quadrangle, 3)});
  const int tetrahedra[] = {4, 11, 29, 30, 31, 71};
  const int hexahedra[] = {5, 12, 92, 93};
  for (int p = 1; p <= 6; ++p) table.push_back({tetrahedra[p - 1], lagrange(Shape::tetrahedron, p)});
  for (int p = 1; p <= 4; ++p) table.push_back({hexahedra[p - 1], lagrange(Shape::hexahedron, p)});
  table.push_back({17, fe::test::serendipity(Shape::hexahedron, 2)});
  return table;
}

TYPED_TEST(MeshGmsh, ReferenceElementsOfEveryVersion) {
  using T = TypeParam;
  const std::vector<ReferenceCell> table = gmsh_reference();
  for (const char* name : {"reference_41.msh", "reference_41_binary.msh", "reference_22.msh", "reference_22_binary.msh"}) {
    SCOPED_TRACE(name);
    Warnings warnings;  // elements of lower dimension that are not entities of the cells
    const auto points = fe::read_mesh<T, 0, 1>(data_file(name));
    fe::test::check_reference_cells(points, table);
    const auto lines = fe::read_mesh<T, 1>(data_file(name));
    fe::test::check_reference_cells(lines, table);
    const auto surfaces = fe::read_mesh<T, 2>(data_file(name));
    fe::test::check_reference_cells(surfaces, table);
    const auto volumes = fe::read_mesh<T, 3>(data_file(name));
    fe::test::check_reference_cells(volumes, table);
    EXPECT_TRUE(warnings.contains("are not edges of the cells"));
    // Physical names: "type <colour>" in the dimension of the element
    EXPECT_EQ(surfaces.color_names(2).at(9), "type 9");
    EXPECT_EQ(volumes.color_names(3).at(93), "type 93");
    EXPECT_EQ(lines.color_names(0).at(15), "type 15");
  }
}

TYPED_TEST(MeshGmsh, CurvedDiskOfOrderTwo) {
  using T = TypeParam;
  const auto mesh = fe::read_mesh<T, 2>(data_file("disk_p2.msh"));
  EXPECT_EQ(mesh.num_cells(), 105);
  EXPECT_EQ(mesh.num_nodes(), 234);
  EXPECT_EQ(count(mesh.colors(2), 1), 105);
  EXPECT_EQ(count(mesh.colors(1), 2), 23);
  EXPECT_EQ(count(mesh.colors(0), 3), 1);
  EXPECT_EQ(mesh.color_names(2), (std::map<int, std::string>{{1, "disk"}}));
  EXPECT_EQ(mesh.color_names(1), (std::map<int, std::string>{{2, "circle"}}));
  EXPECT_EQ(mesh.color_names(0), (std::map<int, std::string>{{3, "center"}}));
  // The edges of the circle are on the boundary, the coloured node at the center.
  for (Index e = 0; e < mesh.num_entities(1); ++e)
    if (mesh.colors(1)[static_cast<std::size_t>(e)] == 2) EXPECT_EQ(mesh.entity_cells(1, e).size(), 1);
  for (Index i = 0; i < mesh.num_nodes(); ++i)
    if (mesh.colors(0)[static_cast<std::size_t>(i)] == 3) EXPECT_LT(mesh.nodes().col(i).norm(), T(1e-6));
  // Curved cells of order 2: the area is pi up to the error of the quadratic boundary, far below that of the polygon.
  T area = 0;
  for (Index c = 0; c < mesh.num_cells(); ++c) area += mesh.measure(c);
  EXPECT_NEAR(area, T(3.14159265358979323846), T(2e-4));
  EXPECT_GT(mesh.quality(fe::Quality::scaled_jacobian).minCoeff(), T(0.5));
}

TYPED_TEST(MeshGmsh, MixedSquareOfVersion22) {
  using T = TypeParam;
  for (const char* name : {"square_22.msh", "square_22_binary.msh"}) {
    SCOPED_TRACE(name);
    Warnings warnings;
    const auto mesh = fe::read_mesh<T, 2>(data_file(name));
    // Triangles of order 2 on the left half, 8-node quadrangles on the right half.
    EXPECT_EQ(mesh.num_cells(), 86 + 43);
    EXPECT_EQ(count(mesh.colors(2), 1), 86);
    EXPECT_EQ(count(mesh.colors(2), 2), 43);
    for (Index c = 0; c < mesh.num_cells(); ++c) {
      const bool left = mesh.colors(2)[static_cast<std::size_t>(c)] == 1;
      EXPECT_TRUE(mesh.cell_key(c) == fe::normalize(left ? lagrange(Shape::triangle, 2)
                                                           : fe::test::serendipity(Shape::quadrangle, 2)));
    }
    T area = 0;
    for (Index c = 0; c < mesh.num_cells(); ++c) area += mesh.measure(c);
    EXPECT_NEAR(area, T(1), fe::test::tolerance<T>(1000));
    // The side is in groups 4 and 5: Gmsh writes its elements twice, read once with the first group.
    EXPECT_EQ(count(mesh.colors(1), 3), 8);
    EXPECT_EQ(count(mesh.colors(1), 4), 8);
    EXPECT_EQ(count(mesh.colors(1), 5), 0);
    EXPECT_TRUE(warnings.contains("8 Gmsh elements belong to several physical groups"));
    EXPECT_EQ(count(mesh.colors(0), 6), 1);
    EXPECT_EQ(mesh.color_names(1), (std::map<int, std::string>{{3, "bottom"}, {4, "side"}, {5, "side again"}}));
    EXPECT_EQ(mesh.color_names(2), (std::map<int, std::string>{{1, "left"}, {2, "right"}}));
  }
}

TYPED_TEST(MeshGmsh, TetrahedraOfABinaryFile) {
  using T = TypeParam;
  const auto mesh = fe::read_mesh<T, 3>(data_file("cube_tet_binary.msh"));
  EXPECT_EQ(mesh.num_cells(), 1125);
  EXPECT_EQ(mesh.num_nodes(), 339);
  EXPECT_EQ(count(mesh.colors(3), 10), 1125);
  for (int face = 1; face <= 6; ++face) EXPECT_EQ(count(mesh.colors(2), face), 90);
  EXPECT_EQ(count(mesh.colors(1), 7), 6);
  EXPECT_EQ(count(mesh.colors(0), 8), 1);
  EXPECT_EQ(mesh.color_names(2).at(4), "face 4");
  T volume = 0;
  for (Index c = 0; c < mesh.num_cells(); ++c) volume += mesh.measure(c);
  EXPECT_NEAR(volume, T(1), fe::test::tolerance<T>(1000));
  // Faces of colour 1 lie on x = 0.
  for (Index f = 0; f < mesh.num_entities(2); ++f)
    if (mesh.colors(2)[static_cast<std::size_t>(f)] == 1)
      for (Index node : mesh.entity_vertices(2, f)) EXPECT_NEAR(mesh.nodes()(0, node), T(0), T(1e-6));

  // Elementary tags instead of physical tags: the volume is entity 1.
  fe::ReadOptions options;
  options.elementary_tags = true;
  const auto entities = fe::read_mesh<T, 3>(data_file("cube_tet_binary.msh"), options);
  EXPECT_EQ(count(entities.colors(3), 1), 1125);
}

TYPED_TEST(MeshGmsh, HexahedraOfOrderTwo) {
  using T = TypeParam;
  const auto mesh = fe::read_mesh<T, 3>(data_file("cube_hex27.msh"));
  EXPECT_EQ(mesh.num_cells(), 27);
  EXPECT_EQ(mesh.num_nodes(), 343);
  for (Index c = 0; c < mesh.num_cells(); ++c) EXPECT_TRUE(mesh.cell_key(c) == fe::normalize(lagrange(Shape::hexahedron, 2)));
  EXPECT_EQ(count(mesh.colors(2), 2), 9);
  T volume = 0;
  for (Index c = 0; c < mesh.num_cells(); ++c) volume += mesh.measure(c);
  EXPECT_NEAR(volume, T(1), fe::test::tolerance<T>(1000));
  EXPECT_GT(mesh.quality(fe::Quality::scaled_jacobian).minCoeff(), T(0.99));
}

TYPED_TEST(MeshGmsh, PrismsAndPyramidsOfOrdersOneToFive) {
  using T = TypeParam;
  // One element of each kind, colour = Gmsh type, in the order of data/generate.py: prisms of orders 1 to 5 (gmsh
  // writes the orders 3 to 9 that its getElementProperties does not describe), then pyramids of orders 1 to 5.
  std::vector<ReferenceCell> table;
  const int prisms[] = {6, 13, 90, 91, 106};
  const int pyramids[] = {7, 14, 118, 119, 120};
  for (int p = 1; p <= 5; ++p) table.push_back({prisms[p - 1], lagrange(Shape::prism, p)});
  for (int p = 1; p <= 5; ++p) table.push_back({pyramids[p - 1], lagrange(Shape::pyramid, p)});
  for (const char* name : {"prisms_pyramids_41.msh", "prisms_pyramids_22_binary.msh"}) {
    SCOPED_TRACE(name);
    fe::test::check_reference_cells(fe::read_mesh<T, 3>(data_file(name)), table);
  }
  // The incomplete prism of 15 nodes and pyramid of 13 nodes: the first kind the reader meets is reported.
  const std::string message = error_of([] { fe::read_mesh<T, 3>(data_file("incomplete_prism_pyramid.msh")); });
  EXPECT_NE(message.find("1 elements Prism 15 (Gmsh type 18): the framework does not support"), std::string::npos)
      << message;
}

TYPED_TEST(MeshGmsh, PrismsOfAnExtrudedSquare) {
  using T = TypeParam;
  // The unit square of 90 triangles extruded in one layer, the bottom triangles in group 2, the sides in group 3.
  const auto volumes = fe::read_mesh<T, 3>(data_file("prisms.msh"));
  ASSERT_EQ(volumes.num_cells(), 90);
  T volume = 0;
  for (Index c = 0; c < volumes.num_cells(); ++c) {
    EXPECT_EQ(volumes.cell_shape(c), Shape::prism);
    volume += volumes.measure(c);
  }
  EXPECT_NEAR(volume, T(1), fe::test::tolerance<T>(1000));
  EXPECT_EQ(count(volumes.colors(3), 1), 90);
  EXPECT_EQ(count(volumes.colors(2), 2), 90);
  EXPECT_EQ(count(volumes.colors(2), 3), 24);
  EXPECT_GT(volumes.quality(fe::Quality::scaled_jacobian).minCoeff(), T(0.99));
  // The surfaces of the same file: triangles and quadrangles.
  const auto surfaces = fe::read_mesh<T, 2, 3>(data_file("prisms.msh"));
  EXPECT_EQ(surfaces.num_cells(), 90 + 24);
  EXPECT_EQ(count(surfaces.colors(2), 2), 90);
  EXPECT_EQ(count(surfaces.colors(2), 3), 24);
}

TYPED_TEST(MeshGmsh, EmbeddedEntitiesOfVersion42) {
  using T = TypeParam;
  // The cube of data/embedded.geo, with points, curves and a surface embedded in its bottom face and in its volume.
  // The version 4.2 lists them after the bounding entities; the nodes and the elements are those of the version 4.1.
  const auto volumes = fe::read_mesh<T, 3>(data_file("embedded_41.msh"));
  for (const char* name : {"embedded_42.msh", "embedded_42_binary.msh"}) {
    SCOPED_TRACE(name);
    Warnings warnings;
    const auto read = fe::read_mesh<T, 3>(data_file(name));
    EXPECT_TRUE(warnings.messages.empty());
    fe::test::expect_same_mesh(volumes, read);
    // The surfaces of the file: the point and the curve embedded in the volume are not on them, in both versions.
    const auto surfaces = fe::read_mesh<T, 2, 3>(data_file(name));
    EXPECT_TRUE(warnings.contains("1 elements of dimension 0 are not nodes of the cells"));
    EXPECT_TRUE(warnings.contains("1 elements of dimension 1 are not edges of the cells"));
    fe::test::expect_same_mesh(fe::read_mesh<T, 2, 3>(data_file("embedded_41.msh")), surfaces);
    // The groups of the embedded entities colour the faces, the edges and the nodes of the tetrahedra.
    T volume = 0;
    for (Index c = 0; c < read.num_cells(); ++c) volume += read.measure(c);
    EXPECT_NEAR(volume, T(1), fe::test::tolerance<T>(1000));
    EXPECT_EQ(count(read.colors(3), 10), 157);
    EXPECT_EQ(count(read.colors(2), 1), 22);
    EXPECT_EQ(count(read.colors(2), 2), 2);
    EXPECT_EQ(count(read.colors(1), 3), 3);
    EXPECT_EQ(count(read.colors(0), 4), 2);
    EXPECT_EQ(read.color_names(2), (std::map<int, std::string>{{1, "bottom"}, {2, "inner face"}}));
  }
}

TYPED_TEST(MeshGmsh, PolytopesOfVersion42) {
  using T = TypeParam;
  // A triangle and a tetrahedron in $Elements, with two polygons or a polyhedron in $Polytopes. The framework refuses
  // them, as the other unsupported elements: skipping the section would leave cells out without a word.
  for (const std::string suffix : {"_42.msh", "_42_binary.msh"}) {
    SCOPED_TRACE(suffix);
    const std::string polygons = data_file("polygons" + suffix), polyhedron = data_file("polyhedron" + suffix);
    std::string message = error_of([&] { fe::read_mesh<T, 2, 3>(polygons); });
    EXPECT_NE(message.find("2 elements Polygon (Gmsh type 34): the framework does not support"), std::string::npos)
        << message;
    message = error_of([&] { fe::read_mesh<T, 3>(polyhedron); });
    EXPECT_NE(message.find("1 elements Polyhedron (Gmsh type 35): the framework does not support"), std::string::npos)
        << message;
    // Elements of a higher dimension than the cells are ignored, whatever their kind.
    const auto surface = fe::read_mesh<T, 2, 3>(polyhedron);
    EXPECT_EQ(surface.num_cells(), 1);
    EXPECT_EQ(surface.cell_shape(0), Shape::triangle);
  }
}

TYPED_TEST(MeshGmsh, VersionsThatAreNotSupported) {
  using T = TypeParam;
  const std::string path = output_file("version.msh");
  for (const char* version : {"1", "3", "4.3", "5"}) {
    SCOPED_TRACE(version);
    fe::test::write_text(path, "$MeshFormat\n" + std::string(version) + " 0 8\n$EndMeshFormat\n");
    const std::string message = error_of([&path] { fe::read_mesh<T, 2>(path); });
    EXPECT_NE(message.find("(supported: 2.2, 4.1 and 4.2)"), std::string::npos) << message;
  }
}

TYPED_TEST(MeshGmsh, WrittenFilesReadBack) {
  using T = TypeParam;
  auto mesh = fe::test::hex_grid<T>(2, 2);
  for (Index c = 0; c < mesh.num_cells(); ++c) mesh.colors(3)[c] = 1 + static_cast<int>(c % 2);
  mesh.colors(2)[0] = 5;
  mesh.colors(2)[7] = 6;
  mesh.colors(1)[3] = 7;
  mesh.colors(0)[0] = 8;
  mesh.colors(0)[10] = 8;
  mesh.color_names(3)[1] = "odd";
  mesh.color_names(2)[5] = "face with spaces";
  for (const bool binary : {false, true}) {
    SCOPED_TRACE(binary ? "binary" : "text");
    fe::WriteOptions options;
    options.binary = binary;
    const std::string path = output_file(binary ? "binary.msh" : "text.msh");
    fe::write_mesh(mesh, path, {}, options);
    const auto read = fe::read_mesh<T, 3>(path);
    fe::test::expect_same_mesh(mesh, read);
  }
}

TYPED_TEST(MeshGmsh, ColoursThatAreNotPhysicalTags) {
  using T = TypeParam;
  auto mesh = fe::test::quad_grid<T>(2, 1);
  mesh.colors(2) << 0, -5;
  mesh.colors(1)[0] = 3;
  Warnings warnings;
  const std::string path = output_file("colours.msh");
  fe::write_mesh(mesh, path);
  EXPECT_TRUE(warnings.contains("entities of colour -5, 0 are written outside every physical group"));
  const auto read = fe::read_mesh<T, 2>(path);
  EXPECT_EQ(read.colors(2), (std::vector<int>{fe::no_color, fe::no_color}));
  EXPECT_EQ(read.colors(1)[0], 3);
}

TYPED_TEST(MeshGmsh, DataArrays) {
  using T = TypeParam;
  const auto mesh = fe::test::quad_grid<T>(2, 2, 2);
  fe::Vector<T> pressure = mesh.nodes().row(0).transpose();
  fe::Matrix<T> velocity = mesh.nodes();
  fe::Vector<T> cells(mesh.num_cells());
  cells << 1, 2, 3, 4;
  const std::string path = output_file("data.msh");
  fe::write_mesh(mesh, path, {{"pressure", pressure}, {"velocity", velocity}, {"index", cells, true}});
  const std::string text = fe::test::file_text(path);
  EXPECT_NE(text.find("$NodeData\n1\n\"pressure\""), std::string::npos);
  EXPECT_NE(text.find("$NodeData\n1\n\"velocity\"\n1\n0\n3\n0\n3\n25\n"), std::string::npos);  // padded to 3
  EXPECT_NE(text.find("$ElementData\n1\n\"index\""), std::string::npos);
  fe::test::expect_same_mesh(mesh, fe::read_mesh<T, 2>(path));
}

}  // namespace
