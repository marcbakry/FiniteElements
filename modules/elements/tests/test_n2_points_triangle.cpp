// N2_points on the triangle: point degrees of freedom.
#include "element_checks.hpp"

namespace {
template <class T>
class N2PointsTriangle : public ::testing::Test {};
TYPED_TEST_SUITE(N2PointsTriangle, fe::test::Scalars);
}  // namespace

TYPED_TEST(N2PointsTriangle, GenericChecks) {
  using T = TypeParam;
  for (fe::NodeFamily nodes : {fe::NodeFamily::standard})
    for (int k = 1; k <= 4; ++k) {
      SCOPED_TRACE("k = " + std::to_string(k));
      const fe::HcurlElement<T, 2> e(fe::Family::N2_points, fe::Shape::triangle, k, {nodes});
      EXPECT_EQ(e.size(), (k + 1) * (k + 2));
      fe::test::check_vector_element<T, 2>(e, fe::test::vector_monomials(2, fe::test::total_degree_monomials(2, k)), k);
    }
}
