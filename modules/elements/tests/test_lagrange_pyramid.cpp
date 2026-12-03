// Lagrange on the pyramid: the rational space of Bergot, Cohen and Durufle, nodal basis by a solve.
#include "element_checks.hpp"

namespace {
template <class T>
class LagrangePyramid : public ::testing::Test {};
TYPED_TEST_SUITE(LagrangePyramid, fe::test::Scalars);
}  // namespace

TYPED_TEST(LagrangePyramid, GenericChecks) {
  using T = TypeParam;
  const int sizes[] = {0, 5, 14, 30, 55};
  for (int p = 1; p <= 4; ++p) {
    SCOPED_TRACE("p = " + std::to_string(p));
    const fe::ScalarElement<T, 3> e(fe::Family::Lagrange, fe::Shape::pyramid, p);
    EXPECT_EQ(e.size(), sizes[p]);
    EXPECT_EQ(e.key().options.space, fe::PolynomialSpace::tensor);
    EXPECT_EQ(e.lexicographic_order().size(), 0);
    // P_p is contained in the space; the rational functions are checked below.
    fe::test::check_scalar_element<T, 3>(e, fe::test::total_degree_monomials(3, p), p);
  }
}

TYPED_TEST(LagrangePyramid, ReproducesTheRationalFunction) {
  using T = TypeParam;
  // x y / (1 - z) belongs to the space of every order; its limit at the apex is 0.
  const auto g = [](const Eigen::Matrix<T, 3, 1>& x) { return x(2) == T(1) ? T(0) : x(0) * x(1) / (1 - x(2)); };
  for (int p = 1; p <= 4; ++p) {
    const fe::ScalarElement<T, 3> e(fe::Family::Lagrange, fe::Shape::pyramid, p);
    const fe::PointMatrix<T, 3>& X = e.interpolation_points();
    fe::Vector<T> f(X.cols());
    for (Eigen::Index q = 0; q < X.cols(); ++q) f(q) = g(X.col(q));
    const fe::Vector<T> u = e.bf(fe::test::sample_points<T, 3>(fe::Shape::pyramid)).transpose() *
                            (e.interpolation_matrix() * f);
    const fe::PointMatrix<T, 3> x = fe::test::sample_points<T, 3>(fe::Shape::pyramid);
    for (Eigen::Index q = 0; q < x.cols(); ++q) EXPECT_NEAR(u(q), g(x.col(q)), fe::test::element_tolerance<T>(p));
  }
  // Order 1: the classical function of vertex 0, (1 - x - z) (1 - y - z) / (1 - z).
  const fe::ScalarElement<T, 3> e(fe::Family::Lagrange, fe::Shape::pyramid, 1);
  const fe::PointMatrix<T, 3> x = fe::test::sample_points<T, 3>(fe::Shape::pyramid);
  const fe::Matrix<T> phi = e.bf(x);
  const int v0 = e.entity_dofs(0, 0)[0];
  for (Eigen::Index q = 0; q < x.cols(); ++q)
    EXPECT_NEAR(phi(v0, q), (1 - x(0, q) - x(2, q)) * (1 - x(1, q) - x(2, q)) / (1 - x(2, q)), fe::test::element_tolerance<T>(1));
}

TYPED_TEST(LagrangePyramid, TracesAndApex) {
  using T = TypeParam;
  const fe::ScalarElement<T, 3> e(fe::Family::Lagrange, fe::Shape::pyramid, 2);
  EXPECT_EQ(e.trace(2, 0).element.shape, fe::Shape::quadrangle);
  EXPECT_EQ(e.trace(2, 0).element.options.space, fe::PolynomialSpace::tensor);
  for (int f = 1; f < 5; ++f) {
    EXPECT_EQ(e.trace(2, f).element.shape, fe::Shape::triangle);
    EXPECT_EQ(e.trace(2, f).element.orders, fe::Orders(2));
  }
  EXPECT_EQ(e.entity_dofs(2, 0).size(), 1);  // the centre of the base
  EXPECT_EQ(e.entity_dofs(2, 1).size(), 0);
  EXPECT_EQ(e.entity_dofs(3, 0).size(), 0);
  // At the apex: values (1 for the apex function) and gradients are finite, second derivatives throw.
  fe::PointMatrix<T, 3> apex(3, 1);
  apex << T(0), T(0), T(1);
  const fe::Matrix<T> values = e.bf(apex);
  EXPECT_NEAR(values(e.entity_dofs(0, 4)[0], 0), T(1), fe::test::element_tolerance<T>(2));
  EXPECT_NEAR(values.sum(), T(1), fe::test::element_tolerance<T>(2));
  EXPECT_TRUE(e.grad_bf(apex).allFinite());
  EXPECT_THROW(e.hessian_bf(apex), std::invalid_argument);
}
