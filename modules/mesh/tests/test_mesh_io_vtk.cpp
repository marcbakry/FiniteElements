// Tests of the legacy VTK files (.vtk): reading files written by VTK 9.3 (versions 4.2 and 5.1, text and binary),
// writing version 4.2.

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
using fe::test::lagrange;
using fe::test::output_file;
using fe::test::ReferenceCell;
using fe::test::Warnings;

template <class T>
class MeshVtk : public ::testing::Test {};
TYPED_TEST_SUITE(MeshVtk, fe::test::Scalars);


TYPED_TEST(MeshVtk, ReferenceCellsOfVersions42And51) {
  for (const char* name : {"reference_51.vtk", "reference_51_binary.vtk", "reference_42.vtk", "reference_42_binary.vtk"})
    fe::test::check_vtk_reference<TypeParam>(name, false);
}

TYPED_TEST(MeshVtk, WedgesAndPyramids) {
  using T = TypeParam;
  for (const char* name : {"prisms_pyramids_42.vtk", "prisms_pyramids_51_binary.vtk"}) {
    SCOPED_TRACE(name);
    fe::test::check_reference_cells(fe::read_mesh<T, 3>(data_file(name)), fe::test::vtk_prism_pyramid_reference());
  }
  // The incomplete quadratic wedge (15 points) and pyramid (13 points): the first kind the reader meets is reported.
  const std::string message = fe::test::error_of([] { fe::read_mesh<T, 3>(data_file("incomplete_wedge_pyramid.vtk")); });
  EXPECT_NE(message.find("1 elements VTK cell type 26: the framework does not support"), std::string::npos) << message;
}

TYPED_TEST(MeshVtk, WrittenFilesReadBack) {
  using T = TypeParam;
  // Lagrange hexahedra of order 3: VTK 4.2 files have the order of VTK before 9.1.
  auto mesh = fe::test::hex_grid<T>(2, 3);
  for (Index c = 0; c < mesh.num_cells(); ++c) mesh.colors(3)[c] = static_cast<int>(c);
  mesh.colors(2)[1] = 0;
  mesh.colors(2)[5] = -7;
  mesh.colors(1)[4] = 12;
  mesh.colors(0)[3] = 2;
  for (const bool binary : {false, true}) {
    SCOPED_TRACE(binary ? "binary" : "text");
    fe::WriteOptions options;
    options.binary = binary;
    const std::string path = output_file(binary ? "binary.vtk" : "text.vtk");
    fe::write_mesh(mesh, path, {}, options);
    EXPECT_EQ(fe::test::file_text(path).rfind("# vtk DataFile Version 4.2\n", 0), 0u);
    fe::test::expect_same_mesh(mesh, fe::read_mesh<T, 3>(path), false);
  }
}

TYPED_TEST(MeshVtk, NameOfTheColourArrays) {
  using T = TypeParam;
  auto mesh = fe::test::triangle_grid<T>(2, 1, 2);
  mesh.colors(2) << 1, 2, 3, 4;
  fe::WriteOptions write;
  write.color_array = "region";
  const std::string path = output_file("region.vtk");
  fe::write_mesh(mesh, path, {}, write);
  const auto plain = fe::read_mesh<T, 2>(path);
  EXPECT_EQ(plain.colors(2), std::vector<int>(4, fe::no_color));
  fe::ReadOptions read;
  read.color_array = "region";
  const auto region = fe::read_mesh<T, 2>(path, read);
  EXPECT_EQ(region.colors(2), (std::vector<int>{1, 2, 3, 4}));
}

TYPED_TEST(MeshVtk, DataArraysAndColouredFaces) {
  using T = TypeParam;
  auto mesh = fe::test::quad_grid<T>(2, 1);
  mesh.colors(1)[0] = 9;  // one more cell in the file: 0 in the cell data of a text file, NaN in a binary file
  fe::Vector<T> pressure = mesh.nodes().row(1).transpose();
  fe::Vector<T> cells(2);
  cells << T(0.5), T(1.5);
  const std::string path = output_file("data.vtk");
  Warnings warnings;
  fe::write_mesh(mesh, path, {{"pressure", pressure}, {"cell values", cells, true}});
  EXPECT_TRUE(warnings.contains("VTK cannot read NaN in legacy text files"));
  const std::string text = fe::test::file_text(path);
  EXPECT_NE(text.find("CELL_DATA 3\nFIELD FieldData 2\ncolor 1 3 int\n"), std::string::npos);
  EXPECT_NE(text.find("cell%20values 1 3 double\n0.5\n1.5\n0\n"), std::string::npos);
  EXPECT_NE(text.find("POINT_DATA 6\nFIELD FieldData 1\npressure 1 6 double\n"), std::string::npos);
  fe::test::expect_same_mesh(mesh, fe::read_mesh<T, 2>(path), false);
  fe::WriteOptions binary;
  binary.binary = true;
  const std::string binary_path = output_file("data_binary.vtk");
  fe::write_mesh(mesh, binary_path, {{"cell values", cells, true}}, binary);
  EXPECT_EQ(warnings.messages.size(), 1u);
  fe::test::expect_same_mesh(mesh, fe::read_mesh<T, 2>(binary_path), false);
}

}  // namespace
