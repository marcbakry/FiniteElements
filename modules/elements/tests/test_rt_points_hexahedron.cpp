// RT_points on the hexahedron: point degrees of freedom.
#include "element_checks.hpp"

namespace {
template <class T>
class RTPointsHexahedron : public ::testing::Test {};
TYPED_TEST_SUITE(RTPointsHexahedron, fe::test::Scalars);
}  // namespace

TYPED_TEST(RTPointsHexahedron, GenericChecks) {
  using T = TypeParam;
  for (fe::NodeFamily nodes : {fe::NodeFamily::standard, fe::NodeFamily::gauss})
    for (int k = 0; k <= 2; ++k) {
      SCOPED_TRACE("k = " + std::to_string(k));
      const fe::HdivElement<T, 3> e(fe::Family::RT_points, fe::Shape::hexahedron, k, {nodes});
      EXPECT_EQ(e.size(), 3 * (k + 1) * (k + 1) * (k + 2));
      fe::test::check_vector_element<T, 3>(e, fe::test::vector_monomials(3, fe::test::tensor_monomials(3, {k, k, k})), k);
    }
  const fe::HdivElement<T, 3> e(fe::Family::RT_points, fe::Shape::hexahedron, {0, 1, 2});
  EXPECT_EQ(e.size(), 29);
  fe::test::check_vector_element<T, 3>(e, fe::test::vector_monomials(3, fe::test::tensor_monomials(3, {0, 1, 2})), 2);
}
