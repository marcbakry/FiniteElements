// Properties across elements: both versions coincide at the lowest order, traces depend only on the sub-entity
// (mixed meshes), and the lowest integral DOF is the flux or the circulation.
#include "element_checks.hpp"

namespace {

using fe::Family;
using fe::Shape;

template <class T>
class CrossElements : public ::testing::Test {};
TYPED_TEST_SUITE(CrossElements, fe::test::Scalars);

template <class T, int Dim, class Element>
void check_same_basis(const Element& a, const Element& b) {
  const fe::PointMatrix<T, Dim> x = fe::test::sample_points<T, Dim>(a.shape());
  EXPECT_LT((a.bf(x) - b.bf(x)).cwiseAbs().maxCoeff(), fe::test::element_tolerance<T>(1));
}

}  // namespace

TYPED_TEST(CrossElements, BothVersionsCoincideAtTheLowestOrder) {
  using T = TypeParam;
  for (Shape shape : {Shape::triangle, Shape::quadrangle}) {
    check_same_basis<T, 2>(fe::HdivElement<T, 2>(Family::RT, shape, 0), fe::HdivElement<T, 2>(Family::RT_points, shape, 0));
    check_same_basis<T, 2>(fe::HcurlElement<T, 2>(Family::N1, shape, 0), fe::HcurlElement<T, 2>(Family::N1_points, shape, 0));
  }
  for (Shape shape : {Shape::tetrahedron, Shape::hexahedron}) {
    check_same_basis<T, 3>(fe::HdivElement<T, 3>(Family::RT, shape, 0), fe::HdivElement<T, 3>(Family::RT_points, shape, 0));
    check_same_basis<T, 3>(fe::HcurlElement<T, 3>(Family::N1, shape, 0), fe::HcurlElement<T, 3>(Family::N1_points, shape, 0));
  }
}

TYPED_TEST(CrossElements, TracesDependOnlyOnTheSubEntity) {
  using T = TypeParam;
  // Triangle and quadrangle share edges.
  for (int k = 1; k <= 3; ++k) {
    EXPECT_EQ((fe::ScalarElement<T, 2>(Family::Lagrange, Shape::triangle, k).trace(1, 0).element),
              (fe::ScalarElement<T, 2>(Family::Lagrange, Shape::quadrangle, k).trace(1, 0).element));
    EXPECT_EQ((fe::ScalarElement<T, 2>(Family::Lagrange, Shape::triangle, k).trace(1, 0).element),
              (fe::ScalarElement<T, 2>(Family::Serendipity, Shape::quadrangle, k).trace(1, 0).element));
    EXPECT_EQ((fe::ScalarElement<T, 3>(Family::Lagrange, Shape::tetrahedron, k).trace(1, 0).element),
              (fe::ScalarElement<T, 3>(Family::Serendipity, Shape::hexahedron, k).trace(1, 0).element));
    for (Family f : {Family::RT, Family::RT_points, Family::BDM, Family::BDM_points})
      EXPECT_EQ((fe::HdivElement<T, 2>(f, Shape::triangle, k).trace(1, 0).element),
                (fe::HdivElement<T, 2>(f, Shape::quadrangle, k).trace(1, 0).element));
    for (Family f : {Family::N1, Family::N1_points, Family::N2, Family::N2_points})
      EXPECT_EQ((fe::HcurlElement<T, 2>(f, Shape::triangle, k).trace(1, 0).element),
                (fe::HcurlElement<T, 2>(f, Shape::quadrangle, k).trace(1, 0).element));
  }
  // Tetrahedron and hexahedron share edges; the faces of the tetrahedron carry the triangle elements.
  for (int k = 1; k <= 2; ++k) {
    EXPECT_EQ((fe::ScalarElement<T, 3>(Family::Lagrange, Shape::tetrahedron, k).trace(1, 0).element),
              (fe::ScalarElement<T, 3>(Family::Lagrange, Shape::hexahedron, k).trace(1, 0).element));
    for (Family f : {Family::N2, Family::N2_points})
      EXPECT_EQ((fe::HcurlElement<T, 3>(f, Shape::tetrahedron, k).trace(1, 0).element),
                (fe::HcurlElement<T, 3>(f, Shape::hexahedron, k).trace(1, 0).element));
    for (Family f : {Family::N1, Family::N1_points}) {
      EXPECT_EQ((fe::HcurlElement<T, 3>(f, Shape::tetrahedron, k).trace(1, 0).element),
                (fe::HcurlElement<T, 3>(f, Shape::hexahedron, k).trace(1, 0).element));
      EXPECT_EQ((fe::HcurlElement<T, 3>(f, Shape::tetrahedron, k).trace(2, 0).element),
                (fe::normalize({f, Shape::triangle, k, {}})));
      EXPECT_EQ((fe::HcurlElement<T, 3>(f, Shape::hexahedron, k).trace(2, 0).element),
                (fe::normalize({f, Shape::quadrangle, k, {}})));
    }
  }
}

TYPED_TEST(CrossElements, TraceFamilies) {
  using T = TypeParam;
  EXPECT_EQ((fe::HdivElement<T, 2>(Family::RT, Shape::triangle, 2).trace(1, 1).element), (fe::normalize({Family::DG, Shape::line, 2, {}})));
  EXPECT_EQ((fe::HdivElement<T, 2>(Family::RT_points, Shape::triangle, 2).trace(1, 1).element),
            (fe::normalize({Family::DG_points, Shape::line, 2, {fe::NodeFamily::equispaced_open}})));
  EXPECT_EQ((fe::HdivElement<T, 3>(Family::BDM_points, Shape::tetrahedron, 2).trace(2, 0).element),
            (fe::normalize({Family::DG_points, Shape::triangle, 2, {fe::NodeFamily::equispaced}})));
  EXPECT_EQ((fe::HdivElement<T, 3>(Family::RT, Shape::hexahedron, 1).trace(2, 0).element),
            (fe::normalize({Family::DG, Shape::quadrangle, 1, {}})));
  EXPECT_EQ((fe::HdivElement<T, 3>(Family::BDM_points, Shape::hexahedron, 2).trace(2, 0).element),
            (fe::normalize({Family::DG_points, Shape::quadrangle, 2, {fe::NodeFamily::padua, fe::PolynomialSpace::total_degree}})));
  EXPECT_THROW((fe::HdivElement<T, 3>(Family::RT, Shape::tetrahedron, 1).trace(1, 0)), std::invalid_argument);
}

TYPED_TEST(CrossElements, LowestIntegralDofIsTheFlux) {
  using T = TypeParam;
  // u = (1, 2) on the triangle: flux through edge 0, from (1, 0) to (0, 1), with the scaled normal (1, 1): 3.
  for (int k = 0; k <= 2; ++k) {
    const fe::HdivElement<T, 2> rt(Family::RT, Shape::triangle, k);
    const fe::PointMatrix<T, 2>& X = rt.interpolation_points();
    fe::Vector<T> f(2 * X.cols());
    for (Eigen::Index q = 0; q < X.cols(); ++q) {
      f(2 * q) = 1;
      f(2 * q + 1) = 2;
    }
    const fe::Vector<T> dofs = rt.interpolation_matrix() * f;
    EXPECT_NEAR(dofs(rt.entity_dofs(1, 0)[0]), T(3), fe::test::element_tolerance<T>(k));
    for (int j = 1; j < rt.entity_dofs(1, 0).size(); ++j) EXPECT_NEAR(dofs(rt.entity_dofs(1, 0)[j]), T(0), fe::test::element_tolerance<T>(k));
  }
}
