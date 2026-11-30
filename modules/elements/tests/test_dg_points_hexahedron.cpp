// DG_points (discontinuous Lagrange) on the hexahedron.
#include "element_checks.hpp"

namespace {
template <class T>
class DGPointsHexahedron : public ::testing::Test {};
TYPED_TEST_SUITE(DGPointsHexahedron, fe::test::Scalars);
}  // namespace

TYPED_TEST(DGPointsHexahedron, GenericChecks) {
  using T = TypeParam;
  for (fe::NodeFamily nodes : {fe::NodeFamily::equispaced_open, fe::NodeFamily::equispaced, fe::NodeFamily::gauss})
    for (int p = (nodes == fe::NodeFamily::gauss_lobatto ? 1 : 0); p <= 3; ++p) {
      SCOPED_TRACE("p = " + std::to_string(p));
      fe::test::check_dg_points<T, 3>(fe::Shape::hexahedron, p, nodes, (p + 1) * (p + 1) * (p + 1), fe::test::tensor_monomials(3, {p, p, p}));
    }
}

TYPED_TEST(DGPointsHexahedron, TotalDegreeSpaceOnLejaLayeredPaduaPoints) {
  using T = TypeParam;
  const fe::PolynomialSpace total = fe::PolynomialSpace::total_degree;
  for (int p = 0; p <= 5; ++p) {
    SCOPED_TRACE("P_p, p = " + std::to_string(p));
    fe::test::check_dg_points<T, 3>(fe::Shape::hexahedron, p, fe::NodeFamily::padua, (p + 1) * (p + 2) * (p + 3) / 6,
                                    fe::test::total_degree_monomials(3, p), total);
  }
  EXPECT_EQ(fe::normalize({fe::Family::DG_points, fe::Shape::hexahedron, 2, {fe::NodeFamily::standard, total}}).options.nodes,
            fe::NodeFamily::padua);
  // Degree 1: the Padua points of degree 1 on the plane z = 1, then the centre of the plane z = 0.
  const fe::ScalarElement<T, 3> e(fe::Family::DG_points, fe::Shape::hexahedron, 1, {fe::NodeFamily::padua, total});
  fe::PointMatrix<T, 3> expected(3, 4);
  expected << 1, 0, 0, T(0.5), T(0.5), 1, 0, T(0.5), 1, 1, 1, 0;
  EXPECT_LT((e.dof_points() - expected).cwiseAbs().maxCoeff(), fe::test::tolerance<T>());
  // Degree 2: the heights are the Chebyshev-Lobatto points 1, -1, 0 (Leja order), i.e. z = 1, 0, 1/2.
  const fe::ScalarElement<T, 3> e2(fe::Family::DG_points, fe::Shape::hexahedron, 2, {fe::NodeFamily::padua, total});
  for (int i = 0; i < 6; ++i) EXPECT_NEAR(e2.dof_points()(2, i), T(1), fe::test::tolerance<T>());
  for (int i = 6; i < 9; ++i) EXPECT_NEAR(e2.dof_points()(2, i), T(0), fe::test::tolerance<T>());
  EXPECT_NEAR(e2.dof_points()(2, 9), T(0.5), fe::test::tolerance<T>());
}
