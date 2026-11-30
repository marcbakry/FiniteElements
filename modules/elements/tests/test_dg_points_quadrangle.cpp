// DG_points (discontinuous Lagrange) on the quadrangle.
#include "element_checks.hpp"

namespace {
template <class T>
class DGPointsQuadrangle : public ::testing::Test {};
TYPED_TEST_SUITE(DGPointsQuadrangle, fe::test::Scalars);
}  // namespace

TYPED_TEST(DGPointsQuadrangle, GenericChecks) {
  using T = TypeParam;
  for (fe::NodeFamily nodes : {fe::NodeFamily::equispaced_open, fe::NodeFamily::equispaced, fe::NodeFamily::gauss, fe::NodeFamily::gauss_lobatto})
    for (int p = (nodes == fe::NodeFamily::gauss_lobatto ? 1 : 0); p <= 5; ++p) {
      SCOPED_TRACE("p = " + std::to_string(p));
      fe::test::check_dg_points<T, 2>(fe::Shape::quadrangle, p, nodes, (p + 1) * (p + 1), fe::test::tensor_monomials(2, {p, p, p}));
    }
  fe::test::check_dg_points<T, 2>(fe::Shape::quadrangle, {1, 3}, fe::NodeFamily::gauss_lobatto, 8, fe::test::tensor_monomials(2, {1, 3, 0}));
}

TYPED_TEST(DGPointsQuadrangle, TotalDegreeSpaceOnPaduaPoints) {
  using T = TypeParam;
  const fe::PolynomialSpace total = fe::PolynomialSpace::total_degree;
  for (int p = 0; p <= 6; ++p) {
    SCOPED_TRACE("P_p, p = " + std::to_string(p));
    fe::test::check_dg_points<T, 2>(fe::Shape::quadrangle, p, fe::NodeFamily::padua, (p + 1) * (p + 2) / 2,
                                    fe::test::total_degree_monomials(2, p), total);
  }
  // Padua points are the default and the only points of P_p, and only of P_p.
  EXPECT_EQ(fe::normalize({fe::Family::DG_points, fe::Shape::quadrangle, 2, {fe::NodeFamily::standard, total}}).options.nodes,
            fe::NodeFamily::padua);
  EXPECT_THROW((fe::ScalarElement<T, 2>(fe::Family::DG_points, fe::Shape::quadrangle, 2, {fe::NodeFamily::equispaced, total})),
               std::invalid_argument);
  EXPECT_THROW((fe::ScalarElement<T, 2>(fe::Family::DG_points, fe::Shape::quadrangle, 2, {fe::NodeFamily::padua})),
               std::invalid_argument);
  // Degree 1: (cos(j pi), cos(k pi / 2)) with j + k odd, mapped onto [0, 1]^2.
  const fe::ScalarElement<T, 2> e(fe::Family::DG_points, fe::Shape::quadrangle, 1, {fe::NodeFamily::padua, total});
  fe::PointMatrix<T, 2> expected(2, 3);
  expected << 1, 0, 0, T(0.5), 1, 0;
  EXPECT_LT((e.dof_points() - expected).cwiseAbs().maxCoeff(), fe::test::tolerance<T>());
}
