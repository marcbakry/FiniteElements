#pragma once
/// \file
/// Helpers shared by the tests of the mesh files: paths, warnings, comparisons and the reference files.

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "fe/mesh/io.hpp"
#include "fe/mesh/mesh.hpp"
#include "fe/reference/warning.hpp"
#include "fe_test_helpers.hpp"

namespace fe::test {

/// File of modules/mesh/tests/data (written by data/generate.py with gmsh, VTK and meshio).
inline std::string data_file(const std::string& name) { return std::string(FE_MESH_TEST_DATA) + "/" + name; }

/// File written by the current test: a name of its own in the temporary directory.
inline std::string output_file(const std::string& name) {
  const ::testing::TestInfo* info = ::testing::UnitTest::GetInstance()->current_test_info();
  std::string prefix = std::string(info->test_suite_name()) + "_" + info->name();
  std::replace(prefix.begin(), prefix.end(), '/', '_');
  const std::filesystem::path directory = std::filesystem::temp_directory_path() / "fe_mesh_tests";
  std::filesystem::create_directories(directory);
  return (directory / (prefix + "_" + name)).string();
}

/// Contents of a file.
inline std::string file_text(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
}

/// Writes a text file.
inline void write_text(const std::string& path, const std::string& text) {
  std::ofstream file(path, std::ios::binary);
  file << text;
}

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

/// Message of the std::invalid_argument thrown by f, or "" if it does not throw.
template <class F>
std::string error_of(F&& f) {
  try {
    f();
  } catch (const std::invalid_argument& e) {
    return e.what();
  }
  return {};
}

/// Number of entries of a colour.
inline Index count(const std::vector<int>& colors, int color) {
  return static_cast<Index>(std::count(colors.begin(), colors.end(), color));
}

/// Same nodes, cells (kinds and nodes) and colours of every dimension; same names if `names`.
template <class T, int Dim, int SpaceDim>
void expect_same_mesh(const Mesh<T, Dim, SpaceDim>& a, const Mesh<T, Dim, SpaceDim>& b, bool names = true) {
  ASSERT_EQ(a.num_nodes(), b.num_nodes());
  ASSERT_EQ(a.num_cells(), b.num_cells());
  const T tol = tolerance<T>();
  for (Index i = 0; i < a.num_nodes(); ++i)
    for (int c = 0; c < SpaceDim; ++c) ASSERT_TRUE(near(a.nodes()(c, i), b.nodes()(c, i), tol)) << "node " << i;
  for (Index c = 0; c < a.num_cells(); ++c) {
    ASSERT_TRUE(a.cell_key(c) == b.cell_key(c)) << "cell " << c;
    const Span<Index> na = a.cell_nodes(c), nb = b.cell_nodes(c);
    ASSERT_TRUE(std::equal(na.begin(), na.end(), nb.begin(), nb.end())) << "cell " << c;
  }
  for (int d = 0; d <= Dim; ++d) {
    EXPECT_EQ(a.colors(d), b.colors(d)) << "colours of dimension " << d;
    if (names) EXPECT_EQ(a.color_names(d), b.color_names(d)) << "names of dimension " << d;
  }
}

/// A reference file holds one element of each kind of a list, element i with its nodes at the DOF points of our
/// element shifted by 3 i along x. Checks the cells of dimension Dim: each one is the element of its colour, at its
/// place.
struct ReferenceCell {
  int color;     ///< colour of the element in the file
  ElementKey key;
};

template <class T, int Dim, int SpaceDim>
void check_reference_cells(const Mesh<T, Dim, SpaceDim>& mesh, const std::vector<ReferenceCell>& table) {
  Index expected_cells = 0;
  for (const ReferenceCell& r : table)
    if (dimension(r.key.shape) == Dim) ++expected_cells;
  ASSERT_EQ(mesh.num_cells(), expected_cells);
  // VTK writes text coordinates with 11 digits; a wrong order would move a node by 1 / order at least.
  const T tol = std::max(tolerance<T>(1000), T(1e-9));
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    const int color = mesh.colors(Dim)[static_cast<std::size_t>(c)];
    const auto found =
        std::find_if(table.begin(), table.end(), [color](const ReferenceCell& r) { return r.color == color; });
    ASSERT_NE(found, table.end()) << "cell " << c << " has the colour " << color;
    const auto i = static_cast<int>(found - table.begin());
    ASSERT_TRUE(mesh.cell_key(c) == normalize(found->key)) << "element " << i;
    const PointMatrix<T, Dim>& xi = mesh.cell_element(c).dof_points();
    const Span<Index> nodes = mesh.cell_nodes(c);
    ASSERT_EQ(nodes.size(), xi.cols());
    for (Index k = 0; k < nodes.size(); ++k)
      for (int a = 0; a < SpaceDim; ++a) {
        const T expected = (a < Dim ? xi(std::min(a, Dim - 1), k) : T(0)) + (a == 0 ? T(3 * i) : T(0));
        ASSERT_TRUE(near(mesh.nodes()(a, nodes[k]), expected, tol)) << "element " << i << ", node " << k;
      }
  }
}

/// The equispaced Lagrange element of a shape and orders.
inline ElementKey lagrange(Shape shape, Orders orders) {
  return ElementKey{Family::Lagrange, shape, orders, ElementOptions{NodeFamily::equispaced, PolynomialSpace::tensor}};
}
inline ElementKey serendipity(Shape shape, int order) {
  return ElementKey{Family::Serendipity, shape, order, ElementOptions{NodeFamily::equispaced, PolynomialSpace::tensor}};
}

/// The cells of the VTK reference files, in the order of data/generate.py; colour = 100 + position.
inline std::vector<ReferenceCell> vtk_reference(bool vtu) {
  const std::vector<ElementKey> keys{
      lagrange(Shape::point, 1),
      lagrange(Shape::line, 1), lagrange(Shape::line, 2), lagrange(Shape::line, 3), lagrange(Shape::line, 4),
      lagrange(Shape::line, 6),
      lagrange(Shape::triangle, 1), lagrange(Shape::triangle, 2), lagrange(Shape::triangle, 3),
      lagrange(Shape::triangle, 4), lagrange(Shape::triangle, 5),
      lagrange(Shape::quadrangle, 1), lagrange(Shape::quadrangle, 2), serendipity(Shape::quadrangle, 2),
      lagrange(Shape::quadrangle, 3), lagrange(Shape::quadrangle, 4), lagrange(Shape::quadrangle, 1),  // pixel
      lagrange(Shape::tetrahedron, 1), lagrange(Shape::tetrahedron, 2), lagrange(Shape::tetrahedron, 3),
      lagrange(Shape::tetrahedron, 4),
      lagrange(Shape::hexahedron, 1), lagrange(Shape::hexahedron, 2), serendipity(Shape::hexahedron, 2),
      lagrange(Shape::hexahedron, 3), lagrange(Shape::hexahedron, 4), lagrange(Shape::hexahedron, 1),  // voxel
  };
  std::vector<ReferenceCell> table;
  for (const ElementKey& key : keys) table.push_back({100 + static_cast<int>(table.size()), key});
  if (vtu) {  // different orders per direction
    table.push_back({100 + static_cast<int>(table.size()), lagrange(Shape::quadrangle, Orders{2, 3})});
    table.push_back({100 + static_cast<int>(table.size()), lagrange(Shape::hexahedron, Orders{1, 2, 3})});
    table.push_back({100 + static_cast<int>(table.size()), lagrange(Shape::hexahedron, Orders{3, 1, 2})});
  }
  return table;
}

/// The cells of the VTK files of wedges and pyramids, in the order of data/generate.py; colour = 100 + position: wedges
/// of orders 1 and 2, Lagrange wedges of orders 2, 3, 4, the pyramid.
inline std::vector<ReferenceCell> vtk_prism_pyramid_reference() {
  const std::vector<ElementKey> keys{lagrange(Shape::prism, 1), lagrange(Shape::prism, 2), lagrange(Shape::prism, 2),
                                     lagrange(Shape::prism, 3), lagrange(Shape::prism, 4), lagrange(Shape::pyramid, 1)};
  std::vector<ReferenceCell> table;
  for (const ElementKey& key : keys) table.push_back({100 + static_cast<int>(table.size()), key});
  return table;
}

/// Reads a reference file for every dimension: cells, cell colours, and the colours of the nodes (point i of the
/// file has colour i).
template <class T>
void check_vtk_reference(const std::string& file, bool vtu) {
  SCOPED_TRACE(file);
  const std::vector<ReferenceCell> table = vtk_reference(vtu);
  Warnings warnings;  // cells of lower dimension that are not entities of the cells
  const auto points = read_mesh<T, 0, 1>(data_file(file));
  check_reference_cells(points, table);
  const auto lines = read_mesh<T, 1>(data_file(file));
  check_reference_cells(lines, table);
  const auto surfaces = read_mesh<T, 2>(data_file(file));
  check_reference_cells(surfaces, table);
  const auto volumes = read_mesh<T, 3>(data_file(file));
  check_reference_cells(volumes, table);
  EXPECT_TRUE(warnings.contains("are not edges of the cells"));
  for (Index c = 0; c < volumes.num_cells(); ++c)
    for (Index node : volumes.cell_nodes(c))
      EXPECT_EQ(volumes.colors(0)[static_cast<std::size_t>(node)], volumes.colors(3)[static_cast<std::size_t>(c)] - 100);
}

}  // namespace fe::test
