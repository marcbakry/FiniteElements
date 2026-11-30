#include "element_checks.hpp"

namespace {
template <class T>
class LagrangeHexahedron : public ::testing::Test {};
TYPED_TEST_SUITE(LagrangeHexahedron, fe::test::Scalars);
}  // namespace

TYPED_TEST(LagrangeHexahedron, GenericChecks) {
  using T = TypeParam;
  for (fe::NodeFamily nodes : {fe::NodeFamily::equispaced, fe::NodeFamily::gauss_lobatto})
    for (int p = 1; p <= 4; ++p) {
      SCOPED_TRACE("p = " + std::to_string(p));
      const fe::ScalarElement<T, 3> e(fe::Family::Lagrange, fe::Shape::hexahedron, p, {nodes});
      EXPECT_EQ(e.size(), (p + 1) * (p + 1) * (p + 1));
      fe::test::check_scalar_element<T, 3>(e, fe::test::tensor_monomials(3, {p, p, p}), p);
    }
  const fe::ScalarElement<T, 3> e(fe::Family::Lagrange, fe::Shape::hexahedron, {1, 2, 3});
  EXPECT_EQ(e.size(), 2 * 3 * 4);
  fe::test::check_scalar_element<T, 3>(e, fe::test::tensor_monomials(3, {1, 2, 3}), 3);
}

TYPED_TEST(LagrangeHexahedron, DofLayoutForQ2) {
  using T = TypeParam;
  const fe::ScalarElement<T, 3> e(fe::Family::Lagrange, fe::Shape::hexahedron, 2);
  ASSERT_EQ(e.size(), 27);
  for (int v = 0; v < 8; ++v) EXPECT_EQ(e.entity_dofs(0, v)[0], v);
  // Edge 1 = (3, 2) at y = 1, z = 0; face 2 = y = 0; the interior node is the centre.
  EXPECT_LT((e.dof_points().col(e.entity_dofs(1, 1)[0]) - Eigen::Matrix<T, 3, 1>(0.5, 1, 0)).norm(), fe::test::tolerance<T>());
  EXPECT_LT((e.dof_points().col(e.entity_dofs(2, 2)[0]) - Eigen::Matrix<T, 3, 1>(0.5, 0, 0.5)).norm(), fe::test::tolerance<T>());
  EXPECT_LT((e.dof_points().col(26) - Eigen::Matrix<T, 3, 1>::Constant(0.5)).norm(), fe::test::tolerance<T>());
  // Trace on face 4 (z = 0): the Q2 quadrangle with the vertices (0, 1, 2, 3).
  const fe::Trace& trace = e.trace(2, 4);
  EXPECT_EQ(trace.element.shape, fe::Shape::quadrangle);
  EXPECT_EQ(trace.dofs.size(), 9u);
  EXPECT_EQ(trace.dofs[0], 0);
  EXPECT_EQ(trace.dofs[2], 2);
}
