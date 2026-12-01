// Tests of the free functions of fe/mesh/geometry.hpp: determinants and inverse transposes of Jacobian matrices.

#include <gtest/gtest.h>

#include <vector>

#include "fe/mesh/geometry.hpp"
#include "fe_test_helpers.hpp"

namespace {

template <class T>
class GeometryHelpers : public ::testing::Test {};
TYPED_TEST_SUITE(GeometryHelpers, fe::test::Scalars);

}  // namespace

TYPED_TEST(GeometryHelpers, VolumeJacobians) {
  using T = TypeParam;
  const T tol = fe::test::tolerance<T>();
  std::vector<fe::Jacobian<T, 3, 3>> J(2);
  J[0] << 2, 0, 0,
          0, 3, 0,
          0, 0, 4;
  J[1] << 1, 2, 0,
          0, 1, 3,
          1, 0, 1;
  const fe::Vector<T> det = fe::determinants(J);  // everything is deduced from the type of J
  ASSERT_EQ(det.size(), 2);
  EXPECT_TRUE(fe::test::near(det(0), T(24), tol));
  EXPECT_TRUE(fe::test::near(det(1), T(7), tol));
  const std::vector<fe::Jacobian<T, 3, 3>> inverse = fe::inverse_transposes(J);
  ASSERT_EQ(inverse.size(), 2u);
  for (std::size_t q = 0; q < J.size(); ++q) EXPECT_TRUE(fe::test::near_identity(inverse[q].transpose() * J[q], tol));

  // Versions that write into storage kept by the caller, in place included.
  fe::Vector<T> out;
  fe::determinants(J, out);
  EXPECT_EQ(out, det);
  std::vector<fe::Jacobian<T, 3, 3>> same = J;
  fe::inverse_transposes(same, same);
  for (std::size_t q = 0; q < J.size(); ++q) EXPECT_LE((same[q] - inverse[q]).norm(), tol);
}

TYPED_TEST(GeometryHelpers, PlaneJacobians) {
  using T = TypeParam;
  const T tol = fe::test::tolerance<T>();
  std::vector<fe::Jacobian<T, 2, 2>> J(1);
  J[0] << 0, -1,
          2, 0;  // a rotation by 90 degrees and a stretch: det 2
  EXPECT_TRUE(fe::test::near(fe::determinants(J)(0), T(2), tol));
  EXPECT_TRUE(fe::test::near_identity(fe::inverse_transposes(J)[0].transpose() * J[0], tol));
  // An inverted cell has a negative determinant.
  J[0].col(0).swap(J[0].col(1));
  EXPECT_TRUE(fe::test::near(fe::determinants(J)(0), T(-2), tol));
}

TYPED_TEST(GeometryHelpers, SurfaceJacobians) {
  using T = TypeParam;
  const T tol = fe::test::tolerance<T>();
  std::vector<fe::Jacobian<T, 3, 2>> J(1);
  J[0] << 1, 1,
          0, 2,
          0, 0;  // tangents (1, 0, 0) and (1, 2, 0): area element |a x b| = 2
  EXPECT_TRUE(fe::test::near(fe::determinants(J)(0), T(2), tol));
  // J (J^T J)^-1: J^T P = I, and P stays in the tangent plane.
  const fe::Jacobian<T, 3, 2> P = fe::inverse_transposes(J)[0];
  EXPECT_TRUE(fe::test::near_identity(J[0].transpose() * P, tol));
  EXPECT_LE(P.row(2).norm(), tol);
}

TYPED_TEST(GeometryHelpers, LineJacobians) {
  using T = TypeParam;
  const T tol = fe::test::tolerance<T>();
  std::vector<fe::Jacobian<T, 2, 1>> plane(1);
  plane[0] << 3, 4;
  EXPECT_TRUE(fe::test::near(fe::determinants(plane)(0), T(5), tol));
  EXPECT_TRUE(fe::test::near((plane[0].transpose() * fe::inverse_transposes(plane)[0])(0, 0), T(1), tol));
  std::vector<fe::Jacobian<T, 3, 1>> space(1);
  space[0] << 2, 3, 6;
  EXPECT_TRUE(fe::test::near(fe::determinants(space)(0), T(7), tol));
  std::vector<fe::Jacobian<T, 1, 1>> axis(1);
  axis[0] << T(-0.5);
  EXPECT_TRUE(fe::test::near(fe::determinants(axis)(0), T(-0.5), tol));  // Dim = SpaceDim: signed
  EXPECT_TRUE(fe::test::near(fe::inverse_transposes(axis)[0](0, 0), T(-2), tol));
}

TYPED_TEST(GeometryHelpers, PointJacobians) {
  using T = TypeParam;
  const std::vector<fe::Jacobian<T, 2, 0>> J(3);
  EXPECT_EQ(fe::determinants(J), fe::Vector<T>::Ones(3));
  EXPECT_EQ(fe::inverse_transposes(J).size(), 3u);
}
