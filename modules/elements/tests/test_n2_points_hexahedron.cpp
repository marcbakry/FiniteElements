// N2_points on the hexahedron (Arnold-Awanou S_k Lambda^1): tangential components at the closed equally spaced points
// of the edges, the faces of N2_points on the quadrangle, components at the open Leja-layered Padua points of degree
// k - 4 inside.
#include "element_checks.hpp"

namespace {
template <class T>
class N2PointsHexahedron : public ::testing::Test {};
TYPED_TEST_SUITE(N2PointsHexahedron, fe::test::Scalars);
}  // namespace

TYPED_TEST(N2PointsHexahedron, GenericChecks) {
  using T = TypeParam;
  using Point = Eigen::Matrix<T, 3, 1>;
  const auto& reference = fe::reference_element<T, 3>(fe::Shape::hexahedron);
  for (int k = 1; k <= 5; ++k) {
    SCOPED_TRACE("k = " + std::to_string(k));
    const fe::HcurlElement<T, 3> e(fe::Family::N2_points, fe::Shape::hexahedron, k);
    EXPECT_EQ(e.size(), (k + 1) * (k * k + 5 * k + 18) / 2);
    fe::test::check_vector_element<T, 3>(e, fe::test::vector_monomials(3, fe::test::total_degree_monomials(3, k)), k);
    const Point c(T(0.3), T(-0.2), T(0.7));
    fe::test::check_field_reproduction<T, 3>(e, [&](const Point& x) -> Point {
      const Point y = x - c;
      return T(y(2) * std::pow(y(0), T(k - 1))) * Point(T(0), T(0), T(1)).cross(y);
    }, k);
    fe::test::check_field_reproduction<T, 3>(e, [&](const Point& x) -> Point {
      const Point y = x - c;
      const T z = std::pow(y(2), T(k + 1));
      return Point(y(1) * z, y(0) * z, T(k + 1) * y(0) * y(1) * std::pow(y(2), T(k)));
    }, k);
    EXPECT_EQ(e.trace(1, 0).element, (fe::normalize({fe::Family::DG_points, fe::Shape::line, k, {fe::NodeFamily::equispaced}})));
    EXPECT_EQ(e.trace(2, 0).element, (fe::normalize({fe::Family::N2_points, fe::Shape::quadrangle, k, {}})));
    EXPECT_EQ(e.entity_dofs(3, 0).size(), k >= 4 ? (k - 3) * (k - 2) * (k - 1) / 2 : 0);
    for (int i : e.entity_dofs(3, 0)) EXPECT_TRUE(reference.contains(e.dof_points().col(i), T(-1e-3)));
  }
}
