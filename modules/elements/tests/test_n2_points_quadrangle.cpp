// N2_points on the quadrangle: tangential components at the closed equally spaced points of the edges, components at
// the open Padua points of degree k - 2 inside.
#include "element_checks.hpp"

namespace {
template <class T>
class N2PointsQuadrangle : public ::testing::Test {};
TYPED_TEST_SUITE(N2PointsQuadrangle, fe::test::Scalars);
}  // namespace

TYPED_TEST(N2PointsQuadrangle, GenericChecks) {
  using T = TypeParam;
  using Point = Eigen::Matrix<T, 2, 1>;
  const auto& reference = fe::reference_element<T, 2>(fe::Shape::quadrangle);
  for (int k = 1; k <= 5; ++k) {
    SCOPED_TRACE("k = " + std::to_string(k));
    const fe::HcurlElement<T, 2> e(fe::Family::N2_points, fe::Shape::quadrangle, k);
    EXPECT_EQ(e.size(), (k + 1) * (k + 2) + 2);
    fe::test::check_vector_element<T, 2>(e, fe::test::vector_monomials(2, fe::test::total_degree_monomials(2, k)), k);
    // The extra fields: grad((x - a)^(k+1) (y - b)) and grad((x - a) (y - b)^(k+1)).
    const Point c(T(0.3), T(-0.2));
    fe::test::check_field_reproduction<T, 2>(e, [&](const Point& x) -> Point {
      const Point y = x - c;
      return Point(T(k + 1) * std::pow(y(0), T(k)) * y(1), std::pow(y(0), T(k + 1)));
    }, k);
    fe::test::check_field_reproduction<T, 2>(e, [&](const Point& x) -> Point {
      const Point y = x - c;
      return Point(std::pow(y(1), T(k + 1)), T(k + 1) * y(0) * std::pow(y(1), T(k)));
    }, k);
    EXPECT_EQ(e.entity_dofs(2, 0).size(), k * (k - 1));
    for (int i : e.entity_dofs(2, 0)) EXPECT_TRUE(reference.contains(e.dof_points().col(i), T(-1e-3)));
  }
}
