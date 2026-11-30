// N2 on the hexahedron (Arnold-Awanou S_k Lambda^1): integral degrees of freedom.
#include "element_checks.hpp"

namespace {
template <class T>
class N2Hexahedron : public ::testing::Test {};
TYPED_TEST_SUITE(N2Hexahedron, fe::test::Scalars);
}  // namespace

TYPED_TEST(N2Hexahedron, GenericChecks) {
  using T = TypeParam;
  using Point = Eigen::Matrix<T, 3, 1>;
  for (int k = 1; k <= 5; ++k) {
    SCOPED_TRACE("k = " + std::to_string(k));
    const fe::HcurlElement<T, 3> e(fe::Family::N2, fe::Shape::hexahedron, k);
    EXPECT_EQ(e.size(), (k + 1) * (k * k + 5 * k + 18) / 2);
    // 12 edges with P_k, 6 faces with P_{k-2}^2, interior with P_{k-4}^3
    for (int i = 0; i < 12; ++i) EXPECT_EQ(e.entity_dofs(1, i).size(), k + 1);
    for (int f = 0; f < 6; ++f) EXPECT_EQ(e.entity_dofs(2, f).size(), (k - 1) * k);
    EXPECT_EQ(e.entity_dofs(3, 0).size(), k >= 4 ? (k - 3) * (k - 2) * (k - 1) / 2 : 0);
    fe::test::check_vector_element<T, 3>(e, fe::test::vector_monomials(3, fe::test::total_degree_monomials(3, k)), k);
    const Point c(T(0.3), T(-0.2), T(0.7));
    // x_i w (e_i x x) with w of degree k - 1 without x_i
    fe::test::check_field_reproduction<T, 3>(e, [&](const Point& x) -> Point {
      const Point y = x - c;
      return T(y(0) * std::pow(y(1), T(k - 1))) * Point(T(1), T(0), T(0)).cross(y);
    }, k);
    // gradient of y_0 y_1^(k+1) (degree k + 2, an exponent equal to 1)
    fe::test::check_field_reproduction<T, 3>(e, [&](const Point& x) -> Point {
      const Point y = x - c;
      return Point(std::pow(y(1), T(k + 1)), T(k + 1) * y(0) * std::pow(y(1), T(k)), T(0));
    }, k);
    // gradient of y_0 y_1 y_2^(k+1) (degree k + 3)
    fe::test::check_field_reproduction<T, 3>(e, [&](const Point& x) -> Point {
      const Point y = x - c;
      const T z = std::pow(y(2), T(k + 1));
      return Point(y(1) * z, y(0) * z, T(k + 1) * y(0) * y(1) * std::pow(y(2), T(k)));
    }, k);
  }
}

TYPED_TEST(N2Hexahedron, Traces) {
  using T = TypeParam;
  const fe::HcurlElement<T, 3> e(fe::Family::N2, fe::Shape::hexahedron, 3);
  EXPECT_EQ(e.trace(1, 0).element, (fe::normalize({fe::Family::DG, fe::Shape::line, 3, {}})));
  EXPECT_EQ(e.trace(2, 0).element, (fe::normalize({fe::Family::N2, fe::Shape::quadrangle, 3, {}})));
}
