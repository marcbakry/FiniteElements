#include "element_checks.hpp"

namespace {
template <class T>
class LagrangeTriangle : public ::testing::Test {};
TYPED_TEST_SUITE(LagrangeTriangle, fe::test::Scalars);
}  // namespace

TYPED_TEST(LagrangeTriangle, GenericChecks) {
  using T = TypeParam;
  for (int p = 1; p <= 7; ++p) {
    SCOPED_TRACE("p = " + std::to_string(p));
    const fe::ScalarElement<T, 2> e(fe::Family::Lagrange, fe::Shape::triangle, p);
    EXPECT_EQ(e.size(), (p + 1) * (p + 2) / 2);
    fe::test::check_scalar_element<T, 2>(e, fe::test::total_degree_monomials(2, p), p);
  }
}

TYPED_TEST(LagrangeTriangle, LinearBasisIsBarycentric) {
  using T = TypeParam;
  const fe::ScalarElement<T, 2> e(fe::Family::Lagrange, fe::Shape::triangle, 1);
  const fe::PointMatrix<T, 2> x = fe::test::sample_points<T, 2>(fe::Shape::triangle);
  const fe::Matrix<T> phi = e.bf(x);
  for (Eigen::Index q = 0; q < x.cols(); ++q) {
    EXPECT_NEAR(phi(0, q), 1 - x(0, q) - x(1, q), fe::test::tolerance<T>());
    EXPECT_NEAR(phi(1, q), x(0, q), fe::test::tolerance<T>());
    EXPECT_NEAR(phi(2, q), x(1, q), fe::test::tolerance<T>());
  }
}

TYPED_TEST(LagrangeTriangle, DofLayoutForP3) {
  using T = TypeParam;
  const fe::ScalarElement<T, 2> e(fe::Family::Lagrange, fe::Shape::triangle, 3);
  // vertices, edge (1,2), edge (0,2), edge (0,1) (each from its first vertex), interior
  const std::vector<std::array<T, 2>> expected{{0, 0},         {1, 0},         {0, 1},         {T(2) / 3, T(1) / 3},
                                               {T(1) / 3, T(2) / 3}, {0, T(1) / 3}, {0, T(2) / 3}, {T(1) / 3, 0},
                                               {T(2) / 3, 0},  {T(1) / 3, T(1) / 3}};
  ASSERT_EQ(e.size(), 10);
  for (int i = 0; i < 10; ++i) {
    EXPECT_NEAR(e.dof_points()(0, i), expected[static_cast<std::size_t>(i)][0], fe::test::tolerance<T>()) << "DOF " << i;
    EXPECT_NEAR(e.dof_points()(1, i), expected[static_cast<std::size_t>(i)][1], fe::test::tolerance<T>()) << "DOF " << i;
  }
  EXPECT_EQ(e.entity_dofs(1, 0).size(), 2);
  EXPECT_EQ(e.entity_dofs(2, 0).size(), 1);
  EXPECT_EQ(e.lexicographic_order().size(), 0);
  // Trace on edge 0: the P3 line element, vertex 1 then vertex 2 then the edge DOFs.
  const fe::Trace& trace = e.trace(1, 0);
  EXPECT_EQ(trace.element.shape, fe::Shape::line);
  EXPECT_EQ(trace.dofs, (std::vector<int>{1, 2, 3, 4}));
}
