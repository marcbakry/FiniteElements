#include "element_checks.hpp"

namespace {
template <class T>
class LagrangeTetrahedron : public ::testing::Test {};
TYPED_TEST_SUITE(LagrangeTetrahedron, fe::test::Scalars);
}  // namespace

TYPED_TEST(LagrangeTetrahedron, GenericChecks) {
  using T = TypeParam;
  for (int p = 1; p <= 5; ++p) {
    SCOPED_TRACE("p = " + std::to_string(p));
    const fe::ScalarElement<T, 3> e(fe::Family::Lagrange, fe::Shape::tetrahedron, p);
    EXPECT_EQ(e.size(), (p + 1) * (p + 2) * (p + 3) / 6);
    fe::test::check_scalar_element<T, 3>(e, fe::test::total_degree_monomials(3, p), p);
  }
}

TYPED_TEST(LagrangeTetrahedron, DofLayoutForP4) {
  using T = TypeParam;
  const fe::ScalarElement<T, 3> e(fe::Family::Lagrange, fe::Shape::tetrahedron, 4);
  EXPECT_EQ(e.entity_dofs(0, 3).size(), 1);
  EXPECT_EQ(e.entity_dofs(1, 0).size(), 3);
  EXPECT_EQ(e.entity_dofs(2, 0).size(), 3);
  EXPECT_EQ(e.entity_dofs(3, 0).size(), 1);
  // Face 0 = (1, 2, 3): its DOFs follow the lattice of the face, (1/4, 1/4) then (2/4, 1/4) then (1/4, 2/4)
  // in the face coordinates x = v1 + s (v2 - v1) + t (v3 - v1).
  const fe::Indices face = e.entity_dofs(2, 0);
  const std::vector<std::array<T, 2>> st{{0.25, 0.25}, {0.5, 0.25}, {0.25, 0.5}};
  for (int a = 0; a < 3; ++a) {
    const T s = st[static_cast<std::size_t>(a)][0], t = st[static_cast<std::size_t>(a)][1];
    const Eigen::Matrix<T, 3, 1> expected(1 - s - t, s, t);
    EXPECT_LT((e.dof_points().col(face[a]) - expected).norm(), fe::test::tolerance<T>());
  }
  // Interior DOF at the centroid.
  EXPECT_LT((e.dof_points().col(e.entity_dofs(3, 0)[0]) - Eigen::Matrix<T, 3, 1>::Constant(0.25)).norm(), fe::test::tolerance<T>());
}
