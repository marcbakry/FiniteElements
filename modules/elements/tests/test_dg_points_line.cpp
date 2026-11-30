// DG_points (discontinuous Lagrange) on the line.
#include "element_checks.hpp"

namespace {
template <class T>
class DGPointsLine : public ::testing::Test {};
TYPED_TEST_SUITE(DGPointsLine, fe::test::Scalars);
}  // namespace

TYPED_TEST(DGPointsLine, GenericChecks) {
  using T = TypeParam;
  for (fe::NodeFamily nodes : {fe::NodeFamily::equispaced_open, fe::NodeFamily::equispaced, fe::NodeFamily::gauss, fe::NodeFamily::gauss_lobatto})
    for (int p = (nodes == fe::NodeFamily::gauss_lobatto ? 1 : 0); p <= 7; ++p) {
      SCOPED_TRACE("p = " + std::to_string(p));
      fe::test::check_dg_points<T, 1>(fe::Shape::line, p, nodes, p + 1, fe::test::tensor_monomials(1, {p, p, p}));
    }
}

TYPED_TEST(DGPointsLine, DegreeZeroIsTheCentre) {
  using T = TypeParam;
  const fe::ScalarElement<T, 1> e(fe::Family::DG_points, fe::Shape::line, 0);
  EXPECT_EQ(e.key().options.nodes, fe::NodeFamily::equispaced_open);
  EXPECT_NEAR(e.dof_points()(0, 0), T(0.5), fe::test::tolerance<T>());
}
