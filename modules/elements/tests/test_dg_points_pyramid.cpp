// DG_points (discontinuous Lagrange) on the pyramid: the rational space by default, P_p with total_degree.
#include "element_checks.hpp"

namespace {
template <class T>
class DGPointsPyramid : public ::testing::Test {};
TYPED_TEST_SUITE(DGPointsPyramid, fe::test::Scalars);
}  // namespace

TYPED_TEST(DGPointsPyramid, GenericChecks) {
  using T = TypeParam;
  for (fe::NodeFamily nodes : {fe::NodeFamily::equispaced_open, fe::NodeFamily::equispaced})
    for (int p = 0; p <= 4; ++p) {
      SCOPED_TRACE("p = " + std::to_string(p));
      fe::test::check_dg_points<T, 3>(fe::Shape::pyramid, p, nodes, (p + 1) * (p + 2) * (2 * p + 3) / 6,
                                      fe::test::total_degree_monomials(3, p));
      fe::test::check_dg_points<T, 3>(fe::Shape::pyramid, p, nodes, (p + 1) * (p + 2) * (p + 3) / 6,
                                      fe::test::total_degree_monomials(3, p), fe::PolynomialSpace::total_degree);
    }
}

TYPED_TEST(DGPointsPyramid, Defaults) {
  using T = TypeParam;
  const fe::ScalarElement<T, 3> e(fe::Family::DG_points, fe::Shape::pyramid, 2);
  EXPECT_EQ(e.key().options.nodes, fe::NodeFamily::equispaced_open);
  EXPECT_EQ(e.key().options.space, fe::PolynomialSpace::tensor);
  EXPECT_EQ(e.size(), 14);
}
