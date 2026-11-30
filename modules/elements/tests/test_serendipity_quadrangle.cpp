// Serendipity on the quadrangle (Arnold-Awanou 2011): values at the vertices, at the edge points of Lagrange and at the
// open Padua points of degree p - 4 inside.
#include "element_checks.hpp"

namespace {
template <class T>
class SerendipityQuadrangle : public ::testing::Test {};
TYPED_TEST_SUITE(SerendipityQuadrangle, fe::test::Scalars);
}  // namespace

TYPED_TEST(SerendipityQuadrangle, GenericChecks) {
  using T = TypeParam;
  const auto& reference = fe::reference_element<T, 2>(fe::Shape::quadrangle);
  const int dimensions[] = {0, 4, 8, 12, 17, 23, 30, 38};  // Table 1 of the paper
  for (fe::NodeFamily nodes : {fe::NodeFamily::equispaced, fe::NodeFamily::gauss_lobatto})
    for (int p = 1; p <= 7; ++p) {
      SCOPED_TRACE("p = " + std::to_string(p));
      const fe::ScalarElement<T, 2> e(fe::Family::Serendipity, fe::Shape::quadrangle, p, {nodes});
      EXPECT_EQ(e.size(), dimensions[p]);
      EXPECT_EQ(e.entity_dofs(1, 0).size(), p - 1);
      EXPECT_EQ(e.entity_dofs(2, 0).size(), p >= 4 ? (p - 3) * (p - 2) / 2 : 0);
      for (int i : e.entity_dofs(2, 0)) EXPECT_TRUE(reference.contains(e.dof_points().col(i), T(-1e-3)));
      fe::test::check_scalar_element<T, 2>(e, fe::test::serendipity_monomials(2, p), p);
      // The edges carry the DOFs of Lagrange: the trace is Lagrange on the line, with the same points.
      EXPECT_EQ(e.trace(1, 0).element, (fe::normalize({fe::Family::Lagrange, fe::Shape::line, p, {nodes}})));
    }
}

TYPED_TEST(SerendipityQuadrangle, ClassicalElements) {
  using T = TypeParam;
  // The 8-node element: the vertices (0,0), (1,0), (1,1), (0,1), then the midpoints of the edges (0,1), (3,2), (0,3),
  // (1,2).
  const fe::ScalarElement<T, 2> q8(fe::Family::Serendipity, fe::Shape::quadrangle, 2);
  ASSERT_EQ(q8.size(), 8);
  fe::PointMatrix<T, 2> expected(2, 8);
  expected << 0, 1, 1, 0, T(0.5), T(0.5), 0, 1,  //
      0, 0, 1, 1, 0, 1, T(0.5), T(0.5);
  EXPECT_LT((q8.dof_points() - expected).cwiseAbs().maxCoeff(), fe::test::tolerance<T>());
  // x^2 y^2 is not in S_2: its interpolant differs from it at the centre.
  const fe::PointMatrix<T, 2> centre = fe::PointMatrix<T, 2>::Constant(2, 1, T(0.5));
  fe::Vector<T> f(q8.interpolation_points().cols());
  for (Eigen::Index q = 0; q < f.size(); ++q)
    f(q) = std::pow(q8.interpolation_points()(0, q), T(2)) * std::pow(q8.interpolation_points()(1, q), T(2));
  const T value = (q8.bf(centre).transpose() * (q8.interpolation_matrix() * f))(0);
  EXPECT_GT(std::abs(value - T(1) / T(16)), T(1e-3));
  // Other shapes: Lagrange is the same space there.
  EXPECT_THROW((fe::ScalarElement<T, 2>(fe::Family::Serendipity, fe::Shape::triangle, 2)), std::invalid_argument);
  EXPECT_THROW((fe::ScalarElement<T, 1>(fe::Family::Serendipity, fe::Shape::line, 2)), std::invalid_argument);
  EXPECT_THROW((fe::ScalarElement<T, 2>(fe::Family::Serendipity, fe::Shape::quadrangle, {2, 3})), std::invalid_argument);
  EXPECT_THROW((fe::ScalarElement<T, 2>(fe::Family::Serendipity, fe::Shape::quadrangle, 0)), std::invalid_argument);
  EXPECT_THROW((fe::ScalarElement<T, 2>(fe::Family::Serendipity, fe::Shape::quadrangle, 2, {fe::NodeFamily::equispaced_open})),
               std::invalid_argument);
}
