// Tests of fe::intersect: the cells of two meshes with the same vertices, with the nodes, orientation and colours of the
// first mesh and the links to both.

#include <gtest/gtest.h>

#include <algorithm>
#include <limits>
#include <string>
#include <vector>

#include "fe/mesh/mesh.hpp"
#include "fe/mesh/operations.hpp"
#include "fe/mesh/refinement.hpp"
#include "fe/reference/reference_element.hpp"
#include "fe_test_helpers.hpp"
#include "test_files.hpp"
#include "test_hanging.hpp"
#include "test_meshes.hpp"

namespace {

using fe::Index;
using fe::Shape;

template <class T>
class MeshIntersect : public ::testing::Test {};
TYPED_TEST_SUITE(MeshIntersect, fe::test::Scalars);

TYPED_TEST(MeshIntersect, InterfaceOfTwoSubdomains) {
  using T = TypeParam;
  auto cube = fe::test::hex_grid<T>(2, 2);
  for (Index c = 0; c < cube.num_cells(); ++c) cube.colors(3)[c] = c % 2 == 0 ? 1 : 2;  // x < 1: 1, x > 1: 2
  const auto left = fe::submesh_of_colors(cube, {1});
  const auto right = fe::submesh_of_colors(cube, {2});
  auto a = fe::boundary(left.mesh);
  const auto b = fe::boundary(right.mesh);
  for (Index c = 0; c < a.mesh.num_cells(); ++c) a.mesh.colors(2)[c] = static_cast<int>(c);
  const auto interface = fe::intersect(a.mesh, b.mesh);
  ASSERT_EQ(interface.mesh.num_cells(), 4);
  const T tol = fe::test::tolerance<T>(100);
  for (Index i = 0; i < interface.mesh.num_nodes(); ++i) {
    EXPECT_NEAR(interface.mesh.nodes()(0, i), T(1), tol);
    // Every node, high-order ones included, is a node of both
    const Index na = interface.a.node[static_cast<std::size_t>(i)], nb = interface.b.node[static_cast<std::size_t>(i)];
    ASSERT_GE(nb, 0);
    EXPECT_TRUE(interface.mesh.nodes().col(i) == a.mesh.nodes().col(na));
    EXPECT_TRUE(b.mesh.nodes().col(nb) == a.mesh.nodes().col(na));
  }
  for (Index c = 0; c < interface.mesh.num_cells(); ++c) {
    // Orientation of the first mesh: outwards from the left part, towards +x
    const auto [x, n] = interface.mesh.normals(c, fe::reference_element<T, 2>(Shape::quadrangle).centroid());
    EXPECT_GT(n(0, 0), T(0.99));
    const Index ca = interface.a.cell[static_cast<std::size_t>(c)], cb = interface.b.cell[static_cast<std::size_t>(c)];
    EXPECT_EQ(interface.mesh.colors(2)[static_cast<std::size_t>(c)], static_cast<int>(ca));
    // Same cell in both meshes
    std::vector<std::vector<T>> pa, pb;
    for (Index node : a.mesh.cell_nodes(ca)) pa.emplace_back(a.mesh.nodes().col(node).data(), a.mesh.nodes().col(node).data() + 3);
    for (Index node : b.mesh.cell_nodes(cb)) pb.emplace_back(b.mesh.nodes().col(node).data(), b.mesh.nodes().col(node).data() + 3);
    std::sort(pa.begin(), pa.end());
    std::sort(pb.begin(), pb.end());
    EXPECT_EQ(pa, pb);
  }
}

TYPED_TEST(MeshIntersect, ToleranceAndOrientation) {
  using T = TypeParam;
  const auto a = fe::test::quad_grid<T>(2, 2);
  // The same cells, reversed, with the nodes moved by 16 machine epsilons: all common
  auto b = fe::test::quad_grid<T>(2, 2);
  b.reverse_orientation();
  b.translate(Eigen::Matrix<T, 2, 1>::Constant(T(16) * std::numeric_limits<T>::epsilon()));
  const auto same = fe::intersect(a, b);
  EXPECT_EQ(same.mesh.num_cells(), 4);
  EXPECT_EQ(same.a.cell, (std::vector<Index>{0, 1, 2, 3}));
  EXPECT_EQ(same.b.cell, (std::vector<Index>{0, 1, 2, 3}));
  for (Index c = 0; c < 4; ++c) EXPECT_EQ(fe::test::to_vector(same.mesh.cell_nodes(c)), fe::test::to_vector(a.cell_nodes(c)));
  // Moved by 1e-3: nothing in common, unless the tolerance is larger
  b.translate(Eigen::Matrix<T, 2, 1>(T(1e-3), T(0)));
  EXPECT_EQ(fe::intersect(a, b).mesh.num_cells(), 0);
  EXPECT_EQ(fe::intersect(a, b, T(1e-2)).mesh.num_cells(), 4);
  // Shifted by one cell: two cells in common, in the order of the first mesh
  auto shifted = fe::test::quad_grid<T>(2, 2);
  shifted.translate(Eigen::Matrix<T, 2, 1>(1, 0));
  const auto half = fe::intersect(a, shifted);
  EXPECT_EQ(half.a.cell, (std::vector<Index>{1, 3}));
  EXPECT_EQ(half.b.cell, (std::vector<Index>{0, 2}));
}

TYPED_TEST(MeshIntersect, HighOrderNodesAreNotCompared) {
  using T = TypeParam;
  const auto a = fe::test::quad_grid<T>(1, 1, 2);
  auto b = fe::test::quad_grid<T>(1, 1, 2);
  b.nodes()(1, 4) += T(0.1);  // the node in the middle of the cell
  const auto common = fe::intersect(a, b);
  ASSERT_EQ(common.mesh.num_cells(), 1);
  EXPECT_EQ(common.b.node[4], -1);
  for (std::size_t i = 0; i < 9; ++i)
    if (i != 4) EXPECT_EQ(common.b.node[i], static_cast<Index>(i));
  // Triangles and quadrangles never match, nor do meshes without common vertices
  const auto triangles = fe::test::triangle_grid<T>(1, 1);
  EXPECT_EQ(fe::intersect(fe::test::quad_grid<T>(1, 1), triangles).mesh.num_cells(), 0);
  // Points
  fe::PointMatrix<T, 2> p(2, 3), q(2, 2);
  p << 0, 1, 2, 0, 0, 0;
  q << 2, 0, 0, 0;
  fe::Mesh<T, 0, 2> points(p), others(q);
  fe::IndexMatrix all(1, 3), two(1, 2);
  all << 0, 1, 2;
  two << 0, 1;
  points.add_cells(fe::test::lagrange(Shape::point, 1), all);
  others.add_cells(fe::test::lagrange(Shape::point, 1), two);
  const auto both = fe::intersect(points, others);
  EXPECT_EQ(both.a.cell, (std::vector<Index>{0, 2}));
  EXPECT_EQ(both.b.cell, (std::vector<Index>{1, 0}));
}

TYPED_TEST(MeshIntersect, KeepsTheHangingFacetsOfTheFirstMesh) {
  using T = TypeParam;
  const auto a = fe::refine(fe::test::quad_grid<T>(2, 2), {0}, fe::Conformity::non_conforming).mesh;
  const auto same = fe::intersect(a, a);
  EXPECT_EQ(same.mesh.num_cells(), 7);
  EXPECT_EQ(fe::test::hanging_facets(same.mesh).size(), 4u);
  fe::test::check_hanging_facets(same.mesh);
  // With the uniform refinement of the grid: the 4 children only, without their coarse neighbours
  const auto children = fe::intersect(a, fe::refine(fe::test::quad_grid<T>(2, 2)).mesh);
  EXPECT_EQ(children.mesh.num_cells(), 4);
  EXPECT_TRUE(children.mesh.conforming());
}

}  // namespace
