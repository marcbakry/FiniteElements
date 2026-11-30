// RT on the hexahedron: integral degrees of freedom.
#include "element_checks.hpp"

namespace {
template <class T>
class RTHexahedron : public ::testing::Test {};
TYPED_TEST_SUITE(RTHexahedron, fe::test::Scalars);
}  // namespace

TYPED_TEST(RTHexahedron, GenericChecks) {
  using T = TypeParam;
  for (fe::NodeFamily nodes : {fe::NodeFamily::standard})
    for (int k = 0; k <= 2; ++k) {
      SCOPED_TRACE("k = " + std::to_string(k));
      const fe::HdivElement<T, 3> e(fe::Family::RT, fe::Shape::hexahedron, k, {nodes});
      EXPECT_EQ(e.size(), 3 * (k + 1) * (k + 1) * (k + 2));
      fe::test::check_vector_element<T, 3>(e, fe::test::vector_monomials(3, fe::test::tensor_monomials(3, {k, k, k})), k);
    }
  const fe::HdivElement<T, 3> e(fe::Family::RT, fe::Shape::hexahedron, {0, 1, 2});
  EXPECT_EQ(e.size(), 29);
  fe::test::check_vector_element<T, 3>(e, fe::test::vector_monomials(3, fe::test::tensor_monomials(3, {0, 1, 2})), 2);
}
