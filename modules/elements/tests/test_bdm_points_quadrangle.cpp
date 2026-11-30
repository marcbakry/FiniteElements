// BDM_points on the quadrangle: normal components at the closed equally spaced points of the edges, components at the
// open Padua points of degree k - 2 inside.
#include "element_checks.hpp"

namespace {
template <class T>
class BDMPointsQuadrangle : public ::testing::Test {};
TYPED_TEST_SUITE(BDMPointsQuadrangle, fe::test::Scalars);
}  // namespace

TYPED_TEST(BDMPointsQuadrangle, GenericChecks) {
  using T = TypeParam;
  using Point = Eigen::Matrix<T, 2, 1>;
  const auto& reference = fe::reference_element<T, 2>(fe::Shape::quadrangle);
  for (int k = 1; k <= 5; ++k) {
    SCOPED_TRACE("k = " + std::to_string(k));
    const fe::HdivElement<T, 2> e(fe::Family::BDM_points, fe::Shape::quadrangle, k);
    EXPECT_EQ(e.size(), (k + 1) * (k + 2) + 2);
    fe::test::check_vector_element<T, 2>(e, fe::test::vector_monomials(2, fe::test::total_degree_monomials(2, k)), k);
    // The extra fields: curl((x - a)^(k+1) (y - b)) and curl((x - a) (y - b)^(k+1)).
    const Point c(T(0.3), T(-0.2));
    fe::test::check_field_reproduction<T, 2>(e, [&](const Point& x) -> Point {
      const Point y = x - c;
      return Point(std::pow(y(0), T(k + 1)), -T(k + 1) * std::pow(y(0), T(k)) * y(1));
    }, k);
    fe::test::check_field_reproduction<T, 2>(e, [&](const Point& x) -> Point {
      const Point y = x - c;
      return Point(T(k + 1) * y(0) * std::pow(y(1), T(k)), -std::pow(y(1), T(k + 1)));
    }, k);
    // Edges: k + 1 normal components at the closed equally spaced points; interior: strictly inside.
    for (int i = 0; i < 4; ++i) {
      const fe::Indices dofs = e.entity_dofs(1, i);
      ASSERT_EQ(dofs.size(), k + 1);
      EXPECT_EQ(e.trace(1, i).element, (fe::normalize({fe::Family::DG_points, fe::Shape::line, k, {fe::NodeFamily::equispaced}})));
    }
    EXPECT_EQ(e.entity_dofs(2, 0).size(), k * (k - 1));
    for (int i : e.entity_dofs(2, 0)) EXPECT_TRUE(reference.contains(e.dof_points().col(i), T(-1e-3)));
  }
}
