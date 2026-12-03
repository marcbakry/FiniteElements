// Lagrange on the prism: P_p of the triangle times P_p of the line.
#include "element_checks.hpp"

namespace {
template <class T>
class LagrangePrism : public ::testing::Test {};
TYPED_TEST_SUITE(LagrangePrism, fe::test::Scalars);
}  // namespace

TYPED_TEST(LagrangePrism, GenericChecks) {
  using T = TypeParam;
  for (int p = 1; p <= 4; ++p) {
    SCOPED_TRACE("p = " + std::to_string(p));
    const fe::ScalarElement<T, 3> e(fe::Family::Lagrange, fe::Shape::prism, p);
    EXPECT_EQ(e.size(), (p + 1) * (p + 1) * (p + 2) / 2);
    EXPECT_EQ(e.key().options.space, fe::PolynomialSpace::tensor);
    EXPECT_EQ(e.lexicographic_order().size(), 0);
    fe::test::check_scalar_element<T, 3>(e, fe::test::prism_monomials(p), p);
  }
}

TYPED_TEST(LagrangePrism, TracesAndDofLayoutForP3) {
  using T = TypeParam;
  const fe::ScalarElement<T, 3> e(fe::Family::Lagrange, fe::Shape::prism, 3);
  EXPECT_EQ(e.size(), 40);
  // Triangle faces carry P_3, quadrangle faces Q_3, with the equispaced points of the tetrahedra and hexahedra.
  for (int f = 0; f < 5; ++f) {
    const fe::ElementKey& trace = e.trace(2, f).element;
    EXPECT_EQ(trace.family, fe::Family::Lagrange);
    EXPECT_EQ(trace.orders, fe::Orders(3));
    EXPECT_EQ(trace.options.nodes, fe::NodeFamily::equispaced);
    EXPECT_EQ(trace.shape, f < 2 ? fe::Shape::triangle : fe::Shape::quadrangle);
    EXPECT_EQ(e.entity_dofs(2, f).size(), f < 2 ? 1 : 4);
  }
  for (int edge = 0; edge < 9; ++edge) EXPECT_EQ(e.entity_dofs(1, edge).size(), 2);
  EXPECT_EQ(e.entity_dofs(3, 0).size(), 2);  // one triangle node at z = 1/3 and z = 2/3
  // Vertex DOFs at the vertices.
  const auto& reference = fe::reference_element<T, 3>(fe::Shape::prism);
  for (int v = 0; v < 6; ++v)
    EXPECT_LT((e.dof_points().col(e.entity_dofs(0, v)[0]) - reference.vertices().col(v)).norm(), fe::test::tolerance<T>());
  // The same element as a key with explicit points.
  const fe::ScalarElement<T, 3> same(fe::Family::Lagrange, fe::Shape::prism, 3, {fe::NodeFamily::equispaced, fe::PolynomialSpace::total_degree});
  EXPECT_EQ(same.key(), e.key());
}
