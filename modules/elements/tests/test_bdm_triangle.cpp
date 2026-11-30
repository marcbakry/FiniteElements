// BDM on the triangle: integral degrees of freedom.
#include "element_checks.hpp"

namespace {
template <class T>
class BDMTriangle : public ::testing::Test {};
TYPED_TEST_SUITE(BDMTriangle, fe::test::Scalars);
}  // namespace

TYPED_TEST(BDMTriangle, GenericChecks) {
  using T = TypeParam;
  for (fe::NodeFamily nodes : {fe::NodeFamily::standard})
    for (int k = 1; k <= 4; ++k) {
      SCOPED_TRACE("k = " + std::to_string(k));
      const fe::HdivElement<T, 2> e(fe::Family::BDM, fe::Shape::triangle, k, {nodes});
      EXPECT_EQ(e.size(), (k + 1) * (k + 2));
      fe::test::check_vector_element<T, 2>(e, fe::test::vector_monomials(2, fe::test::total_degree_monomials(2, k)), k);
    }
}
