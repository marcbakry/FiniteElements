// Local matrices of the derivative operators (loop-star building blocks) and exact sequences.
#include "element_checks.hpp"

namespace {

using fe::Family;
using fe::Shape;

template <class T>
class DerivativeMatrix : public ::testing::Test {};
TYPED_TEST_SUITE(DerivativeMatrix, fe::test::Scalars);

/// d(phi_j) = sum_i D(i, j) psi_i at points inside the element.
template <class T, int Dim, class To, class Derivative>
void check_reproduces(const To& to, const fe::Matrix<T>& d, Derivative derivative, int order) {
  const fe::PointMatrix<T, Dim> x = fe::test::sample_points<T, Dim>(to.shape());
  const fe::Matrix<T> exact = derivative(x);
  const fe::Matrix<T> reproduced = d.transpose() * to.bf(x);
  EXPECT_LT((reproduced - exact).cwiseAbs().maxCoeff(), fe::test::element_tolerance<T>(order) * std::max(T(1), exact.cwiseAbs().maxCoeff()));
}

}  // namespace

TYPED_TEST(DerivativeMatrix, GradientOfLagrangeIsInN1) {
  using T = TypeParam;
  const auto run = [](auto dim, Shape shape) {
    constexpr int Dim = decltype(dim)::value;
    for (Family n1 : {Family::N1, Family::N1_points})
      for (int p = 1; p <= 3; ++p) {
        const fe::ScalarElement<T, Dim> lagrange(Family::Lagrange, shape, p);
        const fe::HcurlElement<T, Dim> to(n1, shape, p - 1);
        const fe::Matrix<T> d = fe::derivative_matrix(lagrange, to);
        check_reproduces<T, Dim>(to, d, [&](const fe::PointMatrix<T, Dim>& x) { return lagrange.grad_bf(x); }, p);
      }
  };
  run(std::integral_constant<int, 2>{}, Shape::triangle);
  run(std::integral_constant<int, 2>{}, Shape::quadrangle);
  run(std::integral_constant<int, 3>{}, Shape::tetrahedron);
  run(std::integral_constant<int, 3>{}, Shape::hexahedron);
}

TYPED_TEST(DerivativeMatrix, CurlOfLagrangeIsInRT) {
  using T = TypeParam;
  for (Shape shape : {Shape::triangle, Shape::quadrangle})
    for (int p = 1; p <= 3; ++p) {
      const fe::ScalarElement<T, 2> lagrange(Family::Lagrange, shape, p);
      const fe::HdivElement<T, 2> rt(Family::RT, shape, p - 1);
      const fe::Matrix<T> d = fe::derivative_matrix(lagrange, rt);
      check_reproduces<T, 2>(rt, d, [&](const fe::PointMatrix<T, 2>& x) {
        fe::Matrix<T> g = lagrange.grad_bf(x), r(g.rows(), g.cols());
        for (Eigen::Index q = 0; q < x.cols(); ++q) {
          r.col(2 * q) = g.col(2 * q + 1);
          r.col(2 * q + 1) = -g.col(2 * q);
        }
        return r;
      }, p);
    }
}

TYPED_TEST(DerivativeMatrix, CurlOfN1) {
  using T = TypeParam;
  // 2D: scalar curl into DG of the same index.
  for (Shape shape : {Shape::triangle, Shape::quadrangle})
    for (int k = 0; k <= 3; ++k) {
      const fe::HcurlElement<T, 2> n1(Family::N1, shape, k);
      const fe::ScalarElement<T, 2> dg(Family::DG, shape, k);
      check_reproduces<T, 2>(dg, fe::derivative_matrix(n1, dg), [&](const fe::PointMatrix<T, 2>& x) { return n1.curl_bf(x); }, k);
    }
  // 3D: curl into RT of the same index.
  for (Shape shape : {Shape::tetrahedron, Shape::hexahedron})
    for (int k = 0; k <= 2; ++k) {
      const fe::HcurlElement<T, 3> n1(Family::N1_points, shape, k);
      const fe::HdivElement<T, 3> rt(Family::RT, shape, k);
      check_reproduces<T, 3>(rt, fe::derivative_matrix(n1, rt), [&](const fe::PointMatrix<T, 3>& x) { return n1.curl_bf(x); }, k);
    }
}

TYPED_TEST(DerivativeMatrix, DivergenceOfRTIsInDG) {
  using T = TypeParam;
  const auto run = [](auto dim, Shape shape) {
    constexpr int Dim = decltype(dim)::value;
    for (int k = 0; k <= 3 - (Dim == 3 ? 1 : 0); ++k) {
      const fe::HdivElement<T, Dim> rt(Family::RT_points, shape, k);
      const fe::ScalarElement<T, Dim> dg(Family::DG_points, shape, k);
      check_reproduces<T, Dim>(dg, fe::derivative_matrix(rt, dg), [&](const fe::PointMatrix<T, Dim>& x) { return rt.div_bf(x); }, k);
    }
  };
  run(std::integral_constant<int, 2>{}, Shape::triangle);
  run(std::integral_constant<int, 2>{}, Shape::quadrangle);
  run(std::integral_constant<int, 3>{}, Shape::tetrahedron);
  run(std::integral_constant<int, 3>{}, Shape::hexahedron);
}

TYPED_TEST(DerivativeMatrix, SecondFamily) {
  using T = TypeParam;
  for (int k = 1; k <= 3; ++k) {
    // Lagrange k+1 -> N2 k (triangle, tetrahedron)
    const fe::ScalarElement<T, 2> l2(Family::Lagrange, Shape::triangle, k + 1);
    const fe::HcurlElement<T, 2> n2(Family::N2, Shape::triangle, k);
    check_reproduces<T, 2>(n2, fe::derivative_matrix(l2, n2), [&](const fe::PointMatrix<T, 2>& x) { return l2.grad_bf(x); }, k);
    const fe::ScalarElement<T, 3> l3(Family::Lagrange, Shape::tetrahedron, k + 1);
    const fe::HcurlElement<T, 3> n2t(Family::N2_points, Shape::tetrahedron, k);
    check_reproduces<T, 3>(n2t, fe::derivative_matrix(l3, n2t), [&](const fe::PointMatrix<T, 3>& x) { return l3.grad_bf(x); }, k);
    // BDM k -> DG P_{k-1}
    for (Shape shape : {Shape::triangle, Shape::quadrangle}) {
      const fe::HdivElement<T, 2> bdm(Family::BDM, shape, k);
      const fe::ScalarElement<T, 2> dg(Family::DG, shape, k - 1, {fe::NodeFamily::standard, fe::PolynomialSpace::total_degree});
      check_reproduces<T, 2>(dg, fe::derivative_matrix(bdm, dg), [&](const fe::PointMatrix<T, 2>& x) { return bdm.div_bf(x); }, k);
    }
  }
  // N2 k -> BDM k-1 on the tetrahedron and the hexahedron (Arnold-Awanou: curl S_k Lambda^1 is in S_{k-1} Lambda^2)
  for (Shape shape : {Shape::tetrahedron, Shape::hexahedron})
    for (int k = 2; k <= 3; ++k) {
      const fe::HcurlElement<T, 3> n2(Family::N2, shape, k);
      const fe::HdivElement<T, 3> bdm(shape == Shape::tetrahedron ? Family::BDM_points : Family::BDM, shape, k - 1);
      check_reproduces<T, 3>(bdm, fe::derivative_matrix(n2, bdm), [&](const fe::PointMatrix<T, 3>& x) { return n2.curl_bf(x); }, k);
    }
  // BDM k -> DG P_{k-1} on the hexahedron, and div curl = 0
  for (int k = 1; k <= 3; ++k) {
    const fe::HdivElement<T, 3> bdm(Family::BDM, Shape::hexahedron, k);
    const fe::ScalarElement<T, 3> dg(Family::DG, Shape::hexahedron, k - 1, {fe::NodeFamily::standard, fe::PolynomialSpace::total_degree});
    const fe::Matrix<T> div = fe::derivative_matrix(bdm, dg);
    check_reproduces<T, 3>(dg, div, [&](const fe::PointMatrix<T, 3>& x) { return bdm.div_bf(x); }, k);
    const fe::HcurlElement<T, 3> n2(Family::N2, Shape::hexahedron, k + 1);
    EXPECT_LT((div * fe::derivative_matrix(n2, bdm)).cwiseAbs().maxCoeff(), fe::test::element_tolerance<T>(k + 1));
  }
}

TYPED_TEST(DerivativeMatrix, SerendipityIsTheH1MemberOfTheSecondFamily) {
  using T = TypeParam;
  const T tol = fe::test::element_tolerance<T>(4);
  for (int p = 2; p <= 4; ++p) {
    // Quadrangle: gradient into N2_{p-1}, rotated gradient into BDM_{p-1}, then into DG P_{p-2}.
    const fe::ScalarElement<T, 2> s2(Family::Serendipity, Shape::quadrangle, p);
    const fe::HcurlElement<T, 2> n2(Family::N2, Shape::quadrangle, p - 1);
    const fe::HdivElement<T, 2> bdm(Family::BDM_points, Shape::quadrangle, p - 1);
    const fe::ScalarElement<T, 2> dg(Family::DG, Shape::quadrangle, p - 2, {fe::NodeFamily::standard, fe::PolynomialSpace::total_degree});
    const fe::Matrix<T> grad = fe::derivative_matrix(s2, n2), rot = fe::derivative_matrix(s2, bdm);
    check_reproduces<T, 2>(n2, grad, [&](const fe::PointMatrix<T, 2>& x) { return s2.grad_bf(x); }, p);
    EXPECT_LT((fe::derivative_matrix(n2, dg) * grad).cwiseAbs().maxCoeff(), tol);  // curl grad = 0
    EXPECT_LT((fe::derivative_matrix(bdm, dg) * rot).cwiseAbs().maxCoeff(), tol);  // div rot = 0
    // Hexahedron: gradient into N2_{p-1}, and curl grad = 0 into BDM_{p-2}.
    const fe::ScalarElement<T, 3> s3(Family::Serendipity, Shape::hexahedron, p);
    const fe::HcurlElement<T, 3> n23(Family::N2_points, Shape::hexahedron, p - 1);
    const fe::Matrix<T> grad3 = fe::derivative_matrix(s3, n23);
    check_reproduces<T, 3>(n23, grad3, [&](const fe::PointMatrix<T, 3>& x) { return s3.grad_bf(x); }, p);
    if (p >= 3) {
      const fe::HdivElement<T, 3> bdm3(Family::BDM, Shape::hexahedron, p - 2);
      EXPECT_LT((fe::derivative_matrix(n23, bdm3) * grad3).cwiseAbs().maxCoeff(), tol);
    }
  }
  // Lagrange Q_p is not contained: its gradients are not in N2 (that is what serendipity is for).
  EXPECT_THROW((fe::derivative_matrix(fe::ScalarElement<T, 2>(Family::Lagrange, Shape::quadrangle, 2),
                                      fe::HcurlElement<T, 2>(Family::N2, Shape::quadrangle, 1))),
               std::invalid_argument);
}

TYPED_TEST(DerivativeMatrix, ExactSequences) {
  using T = TypeParam;
  const T tol = fe::test::element_tolerance<T>(3);
  for (Shape shape : {Shape::tetrahedron, Shape::hexahedron}) {
    const fe::ScalarElement<T, 3> lagrange(Family::Lagrange, shape, 2);
    const fe::HcurlElement<T, 3> n1(Family::N1, shape, 1);
    const fe::HdivElement<T, 3> rt(Family::RT, shape, 1);
    const fe::ScalarElement<T, 3> dg(Family::DG, shape, 1);
    const fe::Matrix<T> grad = fe::derivative_matrix(lagrange, n1), curl = fe::derivative_matrix(n1, rt),
                        div = fe::derivative_matrix(rt, dg);
    EXPECT_LT((curl * grad).cwiseAbs().maxCoeff(), tol);  // curl grad = 0
    EXPECT_LT((div * curl).cwiseAbs().maxCoeff(), tol);   // div curl = 0
  }
  for (Shape shape : {Shape::triangle, Shape::quadrangle}) {
    const fe::ScalarElement<T, 2> lagrange(Family::Lagrange, shape, 3);
    const fe::HdivElement<T, 2> rt(Family::RT, shape, 2);
    const fe::HcurlElement<T, 2> n1(Family::N1, shape, 2);
    const fe::ScalarElement<T, 2> dg(Family::DG, shape, 2);
    EXPECT_LT((fe::derivative_matrix(rt, dg) * fe::derivative_matrix(lagrange, rt)).cwiseAbs().maxCoeff(), tol);
    EXPECT_LT((fe::derivative_matrix(n1, dg) * fe::derivative_matrix(lagrange, n1)).cwiseAbs().maxCoeff(), tol);
  }
}

TYPED_TEST(DerivativeMatrix, NotContained) {
  using T = TypeParam;
  // On the quadrangle, the H1 member of the second family is serendipity, not Lagrange Q_k.
  const fe::ScalarElement<T, 2> q2(Family::Lagrange, Shape::quadrangle, 2);
  const fe::HcurlElement<T, 2> n2(Family::N2, Shape::quadrangle, 1);
  EXPECT_THROW(fe::derivative_matrix(q2, n2), std::invalid_argument);
  const fe::HdivElement<T, 2> rt(Family::RT, Shape::triangle, 2);
  const fe::ScalarElement<T, 2> dg(Family::DG, Shape::triangle, 1);
  EXPECT_THROW(fe::derivative_matrix(rt, dg), std::invalid_argument);
}
