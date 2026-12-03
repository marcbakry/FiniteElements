// DG_points (discontinuous Lagrange) on the prism: the tensor space by default, P_p with total_degree.
#include "element_checks.hpp"

namespace {
template <class T>
class DGPointsPrism : public ::testing::Test {};
TYPED_TEST_SUITE(DGPointsPrism, fe::test::Scalars);
}  // namespace

TYPED_TEST(DGPointsPrism, GenericChecks) {
  using T = TypeParam;
  for (fe::NodeFamily nodes : {fe::NodeFamily::equispaced_open, fe::NodeFamily::equispaced})
    for (int p = 0; p <= 4; ++p) {
      SCOPED_TRACE("p = " + std::to_string(p));
      fe::test::check_dg_points<T, 3>(fe::Shape::prism, p, nodes, (p + 1) * (p + 1) * (p + 2) / 2,
                                      fe::test::prism_monomials(p));
      fe::test::check_dg_points<T, 3>(fe::Shape::prism, p, nodes, (p + 1) * (p + 2) * (p + 3) / 6,
                                      fe::test::total_degree_monomials(3, p), fe::PolynomialSpace::total_degree);
    }
}

TYPED_TEST(DGPointsPrism, DefaultsAndPoints) {
  using T = TypeParam;
  const fe::ScalarElement<T, 3> e(fe::Family::DG_points, fe::Shape::prism, 1);
  EXPECT_EQ(e.key().options.nodes, fe::NodeFamily::equispaced_open);
  EXPECT_EQ(e.key().options.space, fe::PolynomialSpace::tensor);
  ASSERT_EQ(e.size(), 6);
  // Open lattice: triangle points (1/4, 1/4), (2/4, 1/4), (1/4, 2/4) at z = 1/3, then at z = 2/3.
  const T expected[6][3] = {{0.25, 0.25, T(1) / 3}, {0.5, 0.25, T(1) / 3}, {0.25, 0.5, T(1) / 3},
                            {0.25, 0.25, T(2) / 3}, {0.5, 0.25, T(2) / 3}, {0.25, 0.5, T(2) / 3}};
  for (int i = 0; i < 6; ++i)
    EXPECT_LT((e.dof_points().col(i) - Eigen::Matrix<T, 3, 1>(expected[i][0], expected[i][1], expected[i][2])).norm(),
              fe::test::tolerance<T>());
}
