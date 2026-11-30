// N2_points on the tetrahedron: point degrees of freedom.
#include "element_checks.hpp"

namespace {
template <class T>
class N2PointsTetrahedron : public ::testing::Test {};
TYPED_TEST_SUITE(N2PointsTetrahedron, fe::test::Scalars);
}  // namespace

TYPED_TEST(N2PointsTetrahedron, GenericChecks) {
  using T = TypeParam;
  for (fe::NodeFamily nodes : {fe::NodeFamily::standard})
    for (int k = 1; k <= 3; ++k) {
      SCOPED_TRACE("k = " + std::to_string(k));
      const fe::HcurlElement<T, 3> e(fe::Family::N2_points, fe::Shape::tetrahedron, k, {nodes});
      EXPECT_EQ(e.size(), (k + 1) * (k + 2) * (k + 3) / 2);
      fe::test::check_vector_element<T, 3>(e, fe::test::vector_monomials(3, fe::test::total_degree_monomials(3, k)), k);
    }
}
