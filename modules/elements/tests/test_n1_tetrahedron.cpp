// N1 on the tetrahedron: integral degrees of freedom.
#include "element_checks.hpp"

namespace {
template <class T>
class N1Tetrahedron : public ::testing::Test {};
TYPED_TEST_SUITE(N1Tetrahedron, fe::test::Scalars);
}  // namespace

TYPED_TEST(N1Tetrahedron, GenericChecks) {
  using T = TypeParam;
  for (fe::NodeFamily nodes : {fe::NodeFamily::standard})
    for (int k = 0; k <= 3; ++k) {
      SCOPED_TRACE("k = " + std::to_string(k));
      const fe::HcurlElement<T, 3> e(fe::Family::N1, fe::Shape::tetrahedron, k, {nodes});
      EXPECT_EQ(e.size(), (k + 1) * (k + 3) * (k + 4) / 2);
      fe::test::check_vector_element<T, 3>(e, fe::test::vector_monomials(3, fe::test::total_degree_monomials(3, k)), k);
    }
}
