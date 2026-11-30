// RT on the quadrangle: integral degrees of freedom.
#include "element_checks.hpp"

namespace {
template <class T>
class RTQuadrangle : public ::testing::Test {};
TYPED_TEST_SUITE(RTQuadrangle, fe::test::Scalars);
}  // namespace

TYPED_TEST(RTQuadrangle, GenericChecks) {
  using T = TypeParam;
  for (fe::NodeFamily nodes : {fe::NodeFamily::standard})
    for (int k = 0; k <= 4; ++k) {
      SCOPED_TRACE("k = " + std::to_string(k));
      const fe::HdivElement<T, 2> e(fe::Family::RT, fe::Shape::quadrangle, k, {nodes});
      EXPECT_EQ(e.size(), 2 * (k + 1) * (k + 2));
      fe::test::check_vector_element<T, 2>(e, fe::test::vector_monomials(2, fe::test::tensor_monomials(2, {k, k, k})), k);
    }
  const fe::HdivElement<T, 2> e(fe::Family::RT, fe::Shape::quadrangle, {1, 2});
  EXPECT_EQ(e.size(), 17);
  fe::test::check_vector_element<T, 2>(e, fe::test::vector_monomials(2, fe::test::tensor_monomials(2, {1, 2, 0})), 2);
}
