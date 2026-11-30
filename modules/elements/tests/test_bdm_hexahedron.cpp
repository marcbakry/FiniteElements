// BDM on the hexahedron (Arnold-Awanou S_k Lambda^2): integral degrees of freedom.
#include "element_checks.hpp"

namespace {
template <class T>
class BDMHexahedron : public ::testing::Test {};
TYPED_TEST_SUITE(BDMHexahedron, fe::test::Scalars);
}  // namespace

TYPED_TEST(BDMHexahedron, GenericChecks) {
  using T = TypeParam;
  using Point = Eigen::Matrix<T, 3, 1>;
  for (int k = 1; k <= 4; ++k) {
    SCOPED_TRACE("k = " + std::to_string(k));
    const fe::HdivElement<T, 3> e(fe::Family::BDM, fe::Shape::hexahedron, k);
    EXPECT_EQ(e.size(), (k + 1) * (k * k + 5 * k + 12) / 2);
    // 6 faces with P_k, interior with P_{k-2}^3
    for (int f = 0; f < 6; ++f) EXPECT_EQ(e.entity_dofs(2, f).size(), (k + 1) * (k + 2) / 2);
    EXPECT_EQ(e.entity_dofs(3, 0).size(), (k - 1) * k * (k + 1) / 2);
    fe::test::check_vector_element<T, 3>(e, fe::test::vector_monomials(3, fe::test::total_degree_monomials(3, k)), k);
    // The extra fields of the space, w ((k+3) x_i e_i - x) with w of degree k without x_i, in other coordinates.
    for (int i = 0; i < 3; ++i) {
      fe::test::check_field_reproduction<T, 3>(e, [&](const Point& x) -> Point {
        const Point y = x - Point(T(0.3), T(-0.2), T(0.7));
        const T w = std::pow(y((i + 1) % 3), T(k - 1)) * y((i + 2) % 3);
        Point u = -w * y;
        u(i) += T(k + 3) * w * y(i);
        return u;
      }, k);
    }
  }
}

TYPED_TEST(BDMHexahedron, FaceTracesAreTotalDegreeDG) {
  using T = TypeParam;
  const fe::HdivElement<T, 3> e(fe::Family::BDM, fe::Shape::hexahedron, 2);
  for (int f = 0; f < 6; ++f)
    EXPECT_EQ(e.trace(2, f).element, (fe::normalize({fe::Family::DG, fe::Shape::quadrangle, 2,
                                                       {fe::NodeFamily::standard, fe::PolynomialSpace::total_degree}})));
}
