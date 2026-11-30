// BDM on the quadrangle: integral degrees of freedom.
#include "element_checks.hpp"

namespace {
template <class T>
class BDMQuadrangle : public ::testing::Test {};
TYPED_TEST_SUITE(BDMQuadrangle, fe::test::Scalars);
}  // namespace

TYPED_TEST(BDMQuadrangle, GenericChecks) {
  using T = TypeParam;
  for (fe::NodeFamily nodes : {fe::NodeFamily::standard})
    for (int k = 1; k <= 4; ++k) {
      SCOPED_TRACE("k = " + std::to_string(k));
      const fe::HdivElement<T, 2> e(fe::Family::BDM, fe::Shape::quadrangle, k, {nodes});
      EXPECT_EQ(e.size(), (k + 1) * (k + 2) + 2);
      fe::test::check_vector_element<T, 2>(e, fe::test::vector_monomials(2, fe::test::total_degree_monomials(2, k)), k);
    }
}
