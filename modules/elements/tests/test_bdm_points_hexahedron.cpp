// BDM_points on the hexahedron (Arnold-Awanou S_k Lambda^2): normal components at the Padua points of degree k on the
// faces, components at the open Leja-layered Padua points of degree k - 2 inside.
#include "element_checks.hpp"

namespace {
template <class T>
class BDMPointsHexahedron : public ::testing::Test {};
TYPED_TEST_SUITE(BDMPointsHexahedron, fe::test::Scalars);
}  // namespace

TYPED_TEST(BDMPointsHexahedron, GenericChecks) {
  using T = TypeParam;
  using Point = Eigen::Matrix<T, 3, 1>;
  const auto& reference = fe::reference_element<T, 3>(fe::Shape::hexahedron);
  for (int k = 1; k <= 4; ++k) {
    SCOPED_TRACE("k = " + std::to_string(k));
    const fe::HdivElement<T, 3> e(fe::Family::BDM_points, fe::Shape::hexahedron, k);
    EXPECT_EQ(e.size(), (k + 1) * (k * k + 5 * k + 12) / 2);
    fe::test::check_vector_element<T, 3>(e, fe::test::vector_monomials(3, fe::test::total_degree_monomials(3, k)), k);
    for (int i = 0; i < 3; ++i) {
      fe::test::check_field_reproduction<T, 3>(e, [&](const Point& x) -> Point {
        const Point y = x - Point(T(0.3), T(-0.2), T(0.7));
        const T w = std::pow(y((i + 1) % 3), T(k - 1)) * y((i + 2) % 3);
        Point u = -w * y;
        u(i) += T(k + 3) * w * y(i);
        return u;
      }, k);
    }
    for (int f = 0; f < 6; ++f)
      EXPECT_EQ(e.trace(2, f).element, (fe::normalize({fe::Family::DG_points, fe::Shape::quadrangle, k,
                                                         {fe::NodeFamily::padua, fe::PolynomialSpace::total_degree}})));
    EXPECT_EQ(e.entity_dofs(3, 0).size(), (k - 1) * k * (k + 1) / 2);
    for (int i : e.entity_dofs(3, 0)) EXPECT_TRUE(reference.contains(e.dof_points().col(i), T(-1e-3)));
  }
}
