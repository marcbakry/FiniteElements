#include "element_checks.hpp"

namespace {
template <class T>
class LagrangeQuadrangle : public ::testing::Test {};
TYPED_TEST_SUITE(LagrangeQuadrangle, fe::test::Scalars);
}  // namespace

TYPED_TEST(LagrangeQuadrangle, GenericChecks) {
  using T = TypeParam;
  for (fe::NodeFamily nodes : {fe::NodeFamily::equispaced, fe::NodeFamily::gauss_lobatto})
    for (int p = 1; p <= 6; ++p) {
      SCOPED_TRACE("p = " + std::to_string(p));
      const fe::ScalarElement<T, 2> e(fe::Family::Lagrange, fe::Shape::quadrangle, p, {nodes});
      EXPECT_EQ(e.size(), (p + 1) * (p + 1));
      fe::test::check_scalar_element<T, 2>(e, fe::test::tensor_monomials(2, {p, p, p}), p);
    }
  const fe::ScalarElement<T, 2> e(fe::Family::Lagrange, fe::Shape::quadrangle, {1, 3});
  EXPECT_EQ(e.size(), 8);
  fe::test::check_scalar_element<T, 2>(e, fe::test::tensor_monomials(2, {1, 3, 0}), 3);
}

TYPED_TEST(LagrangeQuadrangle, DofLayoutForQ2) {
  using T = TypeParam;
  const fe::ScalarElement<T, 2> e(fe::Family::Lagrange, fe::Shape::quadrangle, 2);
  const std::vector<std::array<T, 2>> expected{{0, 0},   {1, 0},   {1, 1},   {0, 1},  {0.5, 0},
                                               {0.5, 1}, {0, 0.5}, {1, 0.5}, {0.5, 0.5}};
  ASSERT_EQ(e.size(), 9);
  for (int i = 0; i < 9; ++i) {
    EXPECT_NEAR(e.dof_points()(0, i), expected[static_cast<std::size_t>(i)][0], fe::test::tolerance<T>()) << "DOF " << i;
    EXPECT_NEAR(e.dof_points()(1, i), expected[static_cast<std::size_t>(i)][1], fe::test::tolerance<T>()) << "DOF " << i;
  }
}

TYPED_TEST(LagrangeQuadrangle, TracesKeepTheOrderOfTheirDirection) {
  using T = TypeParam;
  const fe::ScalarElement<T, 2> e(fe::Family::Lagrange, fe::Shape::quadrangle, {2, 3});
  EXPECT_EQ(e.trace(1, 0).element.orders, fe::Orders(2));  // edge along x
  EXPECT_EQ(e.trace(1, 2).element.orders, fe::Orders(3));  // edge along y
  EXPECT_EQ(e.entity_dofs(1, 0).size(), 1);
  EXPECT_EQ(e.entity_dofs(1, 2).size(), 2);
}

TYPED_TEST(LagrangeQuadrangle, ConversionBetweenPointFamilies) {
  using T = TypeParam;
  // Edge DOFs at the equispaced points from the Gauss-Lobatto DOFs of the edge closure: the values of the
  // Gauss-Lobatto line basis at the equispaced interior points.
  const fe::ScalarElement<T, 2> e(fe::Family::Lagrange, fe::Shape::quadrangle, 3, {fe::NodeFamily::gauss_lobatto});
  const fe::Matrix<T> c = e.dof_conversion(1, 0, fe::NodeFamily::equispaced);
  const fe::ScalarElement<T, 1> line(fe::Family::Lagrange, fe::Shape::line, 3, {fe::NodeFamily::gauss_lobatto});
  fe::PointMatrix<T, 1> x(1, 2);
  x << T(1) / 3, T(2) / 3;
  const fe::Matrix<T> expected = line.bf(x).transpose();
  ASSERT_EQ(c.rows(), 2);
  ASSERT_EQ(c.cols(), 4);
  EXPECT_LT((c - expected).cwiseAbs().maxCoeff(), fe::test::element_tolerance<T>(3));
  // Same points: identity on the owned DOFs.
  const fe::Matrix<T> same = e.dof_conversion(1, 0, fe::NodeFamily::gauss_lobatto);
  EXPECT_LT((same.rightCols(2) - fe::Matrix<T>::Identity(2, 2)).cwiseAbs().maxCoeff(), fe::test::element_tolerance<T>(3));
  EXPECT_LT(same.leftCols(2).cwiseAbs().maxCoeff(), fe::test::element_tolerance<T>(3));
}
