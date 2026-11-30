#include "element_checks.hpp"

namespace {
template <class T>
class LagrangeLine : public ::testing::Test {};
TYPED_TEST_SUITE(LagrangeLine, fe::test::Scalars);
}  // namespace

TYPED_TEST(LagrangeLine, GenericChecks) {
  using T = TypeParam;
  for (fe::NodeFamily nodes : {fe::NodeFamily::equispaced, fe::NodeFamily::gauss_lobatto})
    for (int p = 1; p <= 8; ++p) {
      SCOPED_TRACE("p = " + std::to_string(p));
      const fe::ScalarElement<T, 1> e(fe::Family::Lagrange, fe::Shape::line, p, {nodes});
      EXPECT_EQ(e.size(), p + 1);
      fe::test::check_scalar_element<T, 1>(e, fe::test::total_degree_monomials(1, p), p);
    }
}

TYPED_TEST(LagrangeLine, DofLayout) {
  using T = TypeParam;
  const T tol = fe::test::tolerance<T>();
  const fe::ScalarElement<T, 1> e(fe::Family::Lagrange, fe::Shape::line, 3);
  EXPECT_EQ(e.key().options.nodes, fe::NodeFamily::equispaced);
  const std::vector<T> expected{0, 1, T(1) / 3, T(2) / 3};
  for (int i = 0; i < 4; ++i) EXPECT_NEAR(e.dof_points()(0, i), expected[static_cast<std::size_t>(i)], tol);
  EXPECT_EQ(e.entity_dofs(0, 1).size(), 1);
  EXPECT_EQ(e.entity_dofs(0, 1)[0], 1);
  EXPECT_EQ(e.entity_dofs(1, 0).size(), 2);
  // Gauss-Lobatto nodes: the interior nodes of the 4-point rule, (1 -+ 1/sqrt(5)) / 2.
  const fe::ScalarElement<T, 1> g(fe::Family::Lagrange, fe::Shape::line, 3, {fe::NodeFamily::gauss_lobatto});
  EXPECT_NEAR(g.dof_points()(0, 2), (1 - 1 / std::sqrt(T(5))) / 2, tol);
  EXPECT_NEAR(g.dof_points()(0, 3), (1 + 1 / std::sqrt(T(5))) / 2, tol);
  // Lexicographic order: vertex 0, interior nodes, vertex 1.
  const fe::Indices order = e.lexicographic_order();
  ASSERT_EQ(order.size(), 4);
  EXPECT_EQ(order[0], 0);
  EXPECT_EQ(order[1], 2);
  EXPECT_EQ(order[2], 3);
  EXPECT_EQ(order[3], 1);
}

TYPED_TEST(LagrangeLine, TraceOnVertices) {
  using T = TypeParam;
  const fe::ScalarElement<T, 1> e(fe::Family::Lagrange, fe::Shape::line, 2);
  const fe::Trace& trace = e.trace(0, 1);
  EXPECT_EQ(trace.element.family, fe::Family::Lagrange);
  EXPECT_EQ(trace.element.shape, fe::Shape::point);
  ASSERT_EQ(trace.dofs.size(), 1u);
  EXPECT_EQ(trace.dofs[0], 1);
}
