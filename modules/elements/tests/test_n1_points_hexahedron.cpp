// N1_points on the hexahedron: point degrees of freedom.
#include "element_checks.hpp"

namespace {
template <class T>
class N1PointsHexahedron : public ::testing::Test {};
TYPED_TEST_SUITE(N1PointsHexahedron, fe::test::Scalars);
}  // namespace

TYPED_TEST(N1PointsHexahedron, GenericChecks) {
  using T = TypeParam;
  for (fe::NodeFamily nodes : {fe::NodeFamily::standard, fe::NodeFamily::gauss})
    for (int k = 0; k <= 2; ++k) {
      SCOPED_TRACE("k = " + std::to_string(k));
      const fe::HcurlElement<T, 3> e(fe::Family::N1_points, fe::Shape::hexahedron, k, {nodes});
      EXPECT_EQ(e.size(), 3 * (k + 1) * (k + 2) * (k + 2));
      fe::test::check_vector_element<T, 3>(e, fe::test::vector_monomials(3, fe::test::tensor_monomials(3, {k, k, k})), k);
    }
  const fe::HcurlElement<T, 3> e(fe::Family::N1_points, fe::Shape::hexahedron, {0, 1, 2});
  EXPECT_EQ(e.size(), 46);
  fe::test::check_vector_element<T, 3>(e, fe::test::vector_monomials(3, fe::test::tensor_monomials(3, {0, 1, 2})), 2);
}
