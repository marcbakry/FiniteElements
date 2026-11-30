// DG_points (discontinuous Lagrange) on the triangle.
#include "element_checks.hpp"

namespace {
template <class T>
class DGPointsTriangle : public ::testing::Test {};
TYPED_TEST_SUITE(DGPointsTriangle, fe::test::Scalars);
}  // namespace

TYPED_TEST(DGPointsTriangle, GenericChecks) {
  using T = TypeParam;
  for (fe::NodeFamily nodes : {fe::NodeFamily::equispaced_open, fe::NodeFamily::equispaced})
    for (int p = (nodes == fe::NodeFamily::gauss_lobatto ? 1 : 0); p <= 6; ++p) {
      SCOPED_TRACE("p = " + std::to_string(p));
      fe::test::check_dg_points<T, 2>(fe::Shape::triangle, p, nodes, (p + 1) * (p + 2) / 2, fe::test::total_degree_monomials(2, p));
    }
}

TYPED_TEST(DGPointsTriangle, OpenLattice) {
  using T = TypeParam;
  // Open lattice of degree 1: (1/4, 1/4), (2/4, 1/4), (1/4, 2/4).
  const fe::ScalarElement<T, 2> e(fe::Family::DG_points, fe::Shape::triangle, 1);
  EXPECT_NEAR(e.dof_points()(0, 1), T(0.5), fe::test::tolerance<T>());
  EXPECT_NEAR(e.dof_points()(1, 1), T(0.25), fe::test::tolerance<T>());
}
