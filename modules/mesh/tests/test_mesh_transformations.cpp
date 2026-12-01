// Tests of the transformations of fe::Mesh: transform, translate and scale.

#include <gtest/gtest.h>

#include <cmath>
#include <utility>

#include "fe/mesh/mesh.hpp"
#include "fe/reference/reference_element.hpp"
#include "fe_test_helpers.hpp"
#include "test_meshes.hpp"

namespace {

using fe::Index;

template <class T>
class MeshTransformations : public ::testing::Test {};
TYPED_TEST_SUITE(MeshTransformations, fe::test::Scalars);

template <class T, int Dim, int SpaceDim>
T total_measure(const fe::Mesh<T, Dim, SpaceDim>& mesh) {
  T total = T(0);
  for (Index c = 0; c < mesh.num_cells(); ++c) total += mesh.measure(c);
  return total;
}

}  // namespace

TYPED_TEST(MeshTransformations, Translate) {
  using T = TypeParam;
  const T tol = fe::test::tolerance<T>();
  fe::Mesh<T, 3> mesh = fe::test::hex_grid<T>(2);
  const fe::PointMatrix<T, 3> before = mesh.nodes();
  const Eigen::Matrix<T, 3, 1> b(1, -2, T(0.5));
  mesh.translate(b);
  EXPECT_LE((mesh.nodes() - (before.colwise() + b)).norm(), tol * before.norm());
  EXPECT_TRUE(fe::test::near(total_measure(mesh), T(8), tol));
}

TYPED_TEST(MeshTransformations, Scale) {
  using T = TypeParam;
  const T tol = fe::test::tolerance<T>();
  fe::Mesh<T, 2> mesh = fe::test::triangle_grid<T>(2, 2, 2);
  mesh.scale(T(3));  // about the origin: areas times 9
  EXPECT_TRUE(fe::test::near(total_measure(mesh), T(36), tol));
  const Eigen::Matrix<T, 2, 1> center(3, 3);
  mesh.scale(T(0.5), center);  // about a node, which stays in place
  EXPECT_TRUE(fe::test::near(total_measure(mesh), T(9), tol));
  EXPECT_TRUE(mesh.bounding_box().contains(center));
  EXPECT_LE((mesh.bounding_box().min() - Eigen::Matrix<T, 2, 1>(T(1.5), T(1.5))).norm(), tol);
  // Lengths of a wire scale linearly.
  fe::Mesh<T, 1, 3> wire(fe::PointMatrix<T, 3>::Identity(3, 2));
  fe::IndexMatrix segment(2, 1);
  segment << 0, 1;
  wire.add_cells({fe::Family::Lagrange, fe::Shape::line, 1, {}}, segment);
  wire.scale(T(2), Eigen::Matrix<T, 3, 1>(5, 5, 5));
  EXPECT_TRUE(fe::test::near(wire.measure(0), T(2) * std::sqrt(T(2)), tol));
}

TYPED_TEST(MeshTransformations, RotationAndReflection) {
  using T = TypeParam;
  const T tol = fe::test::tolerance<T>();
  fe::Mesh<T, 2, 3> surface = fe::test::octahedron<T>();
  const Eigen::Matrix<T, 3, 3> rotation = Eigen::AngleAxis<T>(T(0.7), Eigen::Matrix<T, 3, 1>(1, 2, 3).normalized()).toRotationMatrix();
  surface.transform(rotation, Eigen::Matrix<T, 3, 1>(0, 0, 1));
  EXPECT_TRUE(fe::test::near(total_measure(surface), T(4) * std::sqrt(T(3)), tol));
  surface.transform(rotation.transpose());  // back, shifted by R^T (0, 0, 1)
  EXPECT_LE((surface.bounding_box().center() - rotation.transpose() * Eigen::Matrix<T, 3, 1>(0, 0, 1)).norm(),
            tol * T(10));

  // A reflection turns the cells over; orient() turns them back.
  fe::Mesh<T, 3> cube = fe::test::hex_grid<T>(1, 2);
  cube.transform(Eigen::Matrix<T, 3, 1>(-1, 1, 1).asDiagonal().toDenseMatrix());
  const auto J = cube.jacobians(0, fe::reference_element<T, 3>(fe::Shape::hexahedron).centroid());
  EXPECT_LT(J[0].determinant(), T(0));
  EXPECT_TRUE(fe::test::near(cube.measure(0), T(1), tol));
  EXPECT_EQ(cube.orient(), 1);
}
