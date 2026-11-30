// Serendipity on the hexahedron (Arnold-Awanou 2011): values at the vertices, at the edge points of Lagrange, at the
// open Padua points of degree p - 4 inside the faces and at the open Leja-layered Padua points of degree p - 6 inside.
#include "element_checks.hpp"

namespace {
template <class T>
class SerendipityHexahedron : public ::testing::Test {};
TYPED_TEST_SUITE(SerendipityHexahedron, fe::test::Scalars);
}  // namespace

TYPED_TEST(SerendipityHexahedron, GenericChecks) {
  using T = TypeParam;
  const auto& reference = fe::reference_element<T, 3>(fe::Shape::hexahedron);
  const int dimensions[] = {0, 8, 20, 32, 50, 74, 105, 144};  // Table 1 of the paper
  for (fe::NodeFamily nodes : {fe::NodeFamily::equispaced, fe::NodeFamily::gauss_lobatto})
    for (int p = 1; p <= (nodes == fe::NodeFamily::equispaced ? 7 : 4); ++p) {
      SCOPED_TRACE("p = " + std::to_string(p));
      const fe::ScalarElement<T, 3> e(fe::Family::Serendipity, fe::Shape::hexahedron, p, {nodes});
      EXPECT_EQ(e.size(), dimensions[p]);
      EXPECT_EQ(e.entity_dofs(1, 0).size(), p - 1);
      EXPECT_EQ(e.entity_dofs(2, 0).size(), p >= 4 ? (p - 3) * (p - 2) / 2 : 0);
      EXPECT_EQ(e.entity_dofs(3, 0).size(), p >= 6 ? (p - 5) * (p - 4) * (p - 3) / 6 : 0);
      for (int i : e.entity_dofs(3, 0)) EXPECT_TRUE(reference.contains(e.dof_points().col(i), T(-1e-3)));
      fe::test::check_scalar_element<T, 3>(e, fe::test::serendipity_monomials(3, p), p);
      EXPECT_EQ(e.trace(1, 0).element, (fe::normalize({fe::Family::Lagrange, fe::Shape::line, p, {nodes}})));
      EXPECT_EQ(e.trace(2, 0).element, (fe::normalize({fe::Family::Serendipity, fe::Shape::quadrangle, p, {nodes}})));
    }
}

TYPED_TEST(SerendipityHexahedron, TwentyNodeBrick) {
  using T = TypeParam;
  const fe::ScalarElement<T, 3> h20(fe::Family::Serendipity, fe::Shape::hexahedron, 2);
  ASSERT_EQ(h20.size(), 20);
  // 8 vertices, then the 12 edge midpoints: every coordinate is 0, 1/2 or 1, with exactly one 1/2 on the edges.
  for (int i = 0; i < 20; ++i) {
    int halves = 0;
    for (int d = 0; d < 3; ++d) halves += std::abs(h20.dof_points()(d, i) - T(0.5)) < fe::test::tolerance<T>() ? 1 : 0;
    EXPECT_EQ(halves, i < 8 ? 0 : 1) << "DOF " << i;
  }
}
