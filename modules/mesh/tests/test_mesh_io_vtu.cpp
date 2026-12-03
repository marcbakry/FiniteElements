// Tests of the VTK XML files (.vtu): reading files written by VTK 9.3 (text, base64, appended raw and base64 data,
// version 1.0), writing version 2.2.

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "fe/mesh/io.hpp"
#include "fe/mesh/mesh.hpp"
#include "fe_test_helpers.hpp"
#include "test_files.hpp"
#include "test_meshes.hpp"

namespace {

using fe::Index;
using fe::Shape;
using fe::test::data_file;
using fe::test::error_of;
using fe::test::output_file;

template <class T>
class MeshVtu : public ::testing::Test {};
TYPED_TEST_SUITE(MeshVtu, fe::test::Scalars);

TYPED_TEST(MeshVtu, ReferenceCellsOfEveryEncoding) {
  for (const char* name : {"reference.vtu", "reference_base64.vtu", "reference_appended.vtu", "reference_appended_base64.vtu"})
    fe::test::check_vtk_reference<TypeParam>(name, true);
  // Version 1.0: Lagrange hexahedra in the order of VTK before 9.1.
  fe::test::check_vtk_reference<TypeParam>("reference_10.vtu", false);
}

TYPED_TEST(MeshVtu, WedgesAndPyramids) {
  const auto mesh = fe::read_mesh<TypeParam, 3>(data_file("prisms_pyramids.vtu"));
  fe::test::check_reference_cells(mesh, fe::test::vtk_prism_pyramid_reference());
}

TYPED_TEST(MeshVtu, CompressedFilesAreRefused) {
  const std::string message = error_of([] { fe::read_mesh<TypeParam, 2>(data_file("reference_compressed.vtu")); });
  EXPECT_NE(message.find("compressed data are not supported"), std::string::npos) << message;
}

TYPED_TEST(MeshVtu, DifferentOrdersPerDirection) {
  using T = TypeParam;
  // One hexahedron of orders (1, 2, 3) on [0, 1]^3, its faces coloured: written as it is, with HigherOrderDegrees.
  const fe::ElementKey key = fe::test::lagrange(Shape::hexahedron, fe::Orders{1, 2, 3});
  const fe::ScalarElement<T, 3> element(key);
  fe::Mesh<T, 3> mesh(element.dof_points());
  fe::IndexMatrix cells(element.size(), 1);
  for (int k = 0; k < element.size(); ++k) cells(k, 0) = k;
  mesh.add_cells(key, cells, {4});
  for (Index f = 0; f < mesh.num_entities(2); ++f) mesh.colors(2)[f] = static_cast<int>(10 + f);
  for (const bool binary : {false, true}) {
    SCOPED_TRACE(binary ? "binary" : "text");
    fe::WriteOptions options;
    options.binary = binary;
    const std::string path = output_file(binary ? "binary.vtu" : "text.vtu");
    fe::test::Warnings warnings;
    fe::write_mesh(mesh, path, {}, options);
    EXPECT_TRUE(warnings.messages.empty());
    EXPECT_NE(fe::test::file_text(path).find("<CellData HigherOrderDegrees=\"HigherOrderDegrees\">"), std::string::npos);
    fe::test::expect_same_mesh(mesh, fe::read_mesh<T, 3>(path), false);
  }
}

TYPED_TEST(MeshVtu, WrittenFilesReadBack) {
  using T = TypeParam;
  auto mesh = fe::test::triangle_grid<T>(3, 2, 4);
  for (Index c = 0; c < mesh.num_cells(); ++c) mesh.colors(2)[c] = static_cast<int>(c % 3) - 1;
  mesh.colors(1)[2] = 5;
  mesh.colors(0)[7] = 0;
  fe::Matrix<T> velocity = mesh.nodes();
  for (const bool binary : {false, true}) {
    SCOPED_TRACE(binary ? "binary" : "text");
    fe::WriteOptions options;
    options.binary = binary;
    const std::string path = output_file(binary ? "binary.vtu" : "text.vtu");
    fe::write_mesh(mesh, path, {{"velocity", velocity}}, options);
    fe::test::expect_same_mesh(mesh, fe::read_mesh<T, 2>(path), false);
  }
}

}  // namespace
