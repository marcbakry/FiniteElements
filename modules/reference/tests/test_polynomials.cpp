#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "fe/reference/polynomials.hpp"
#include "fe/reference/quadrature.hpp"
#include "fe_test_helpers.hpp"

namespace {

using fe::PolynomialSpace;
using fe::Shape;

template <class T>
class PolynomialTest : public ::testing::Test {};
TYPED_TEST_SUITE(PolynomialTest, fe::test::Scalars);

template <class T>
T loose_tolerance() {
  return std::is_same_v<T, float> ? T(2e-4) : T(1e-11);
}

/// Norm h_i of P_i^(a,b): integral of (1-x)^a (1+x)^b P_i^2 over [-1, 1].
double jacobi_norm(int i, double a, double b) {
  if (i == 0) return std::exp((a + b + 1) * std::log(2.0) + std::lgamma(a + 1) + std::lgamma(b + 1) - std::lgamma(a + b + 2));
  return std::exp((a + b + 1) * std::log(2.0) - std::log(2 * i + a + b + 1) + std::lgamma(i + a + 1) +
                  std::lgamma(i + b + 1) - std::lgamma(i + a + b + 1) - std::lgamma(i + 1.0));
}

/// The rule (points x, weights w) integrates P_i P_j exactly for i + j <= degree.
template <class T>
void check_orthogonality(int n, T a, T b, const fe::Vector<T>& x, const fe::Vector<T>& w, int degree) {
  fe::Matrix<T> p(degree + 1, x.size());
  fe::jacobi<T>(degree, a, b, x, p);
  for (int i = 0; i <= degree; ++i)
    for (int j = 0; i + j <= degree; ++j) {
      const T value = (p.row(i).array() * p.row(j).array() * w.transpose().array()).sum();
      const T expected = i == j ? static_cast<T>(jacobi_norm(i, a, b)) : T(0);
      EXPECT_NEAR(value, expected, loose_tolerance<T>() * std::max(T(1), std::abs(expected)))
          << "n = " << n << ", a = " << a << ", b = " << b << ", i = " << i << ", j = " << j;
    }
}

/// Orders of a quadrature exact for the products of two basis functions.
template <int Dim>
fe::Orders product_orders(const std::array<int, 3>& p) {
  if constexpr (Dim <= 1) return fe::Orders(2 * p[0]);
  else if constexpr (Dim == 2) return fe::Orders{2 * p[0], 2 * p[1]};
  else return fe::Orders{2 * p[0], 2 * p[1], 2 * p[2]};
}

template <class T, int Dim>
void check_orthonormal(Shape shape, std::array<int, 3> p, PolynomialSpace space, bool tensor_degrees) {
  SCOPED_TRACE(std::string(fe::detail::name(shape)) + " degrees " + std::to_string(p[0]) + " " + std::to_string(p[1]) +
               " " + std::to_string(p[2]));
  fe::Orders degrees = p[0];
  if constexpr (Dim == 2)
    if (tensor_degrees) degrees = fe::Orders{p[0], p[1]};
  if constexpr (Dim == 3)
    if (tensor_degrees) degrees = fe::Orders{p[0], p[1], p[2]};
  if (!tensor_degrees) p = {p[0], p[0], p[0]};
  const int size = fe::orthonormal_size(shape, degrees, space);
  const auto& rule = fe::quadrature<T, Dim>(shape, fe::detail::is_tensor(shape) ? product_orders<Dim>(p) : fe::Orders(2 * p[0]));
  fe::Matrix<T> phi(size, rule.size());
  fe::orthonormal_polynomials<T, Dim>(shape, degrees, space, rule.points(), phi);
  const T measure = fe::reference_element<T, Dim>(shape).measure();
  const fe::Matrix<T> mean = phi * rule.weights().asDiagonal() * phi.transpose() / measure;
  EXPECT_TRUE(fe::test::near_identity(mean, loose_tolerance<T>())) << "largest error "
                                                                   << (mean - fe::Matrix<T>::Identity(size, size)).cwiseAbs().maxCoeff();
  EXPECT_LT((phi.row(0).array() - T(1)).abs().maxCoeff(), loose_tolerance<T>());

  // Derivatives against central differences (double only).
  if constexpr (std::is_same_v<T, double> && Dim > 0) {
    fe::PointMatrix<T, Dim> x = rule.points().leftCols(std::min(rule.size(), 5));
    const Eigen::Index n = x.cols();
    fe::Matrix<T> value(size, n), gradient(size, Dim * n), hessian(size, Dim * Dim * n);
    fe::orthonormal_polynomials<T, Dim>(shape, degrees, space, x, value);
    fe::orthonormal_polynomials<T, Dim>(shape, degrees, space, x, gradient, 1);
    fe::orthonormal_polynomials<T, Dim>(shape, degrees, space, x, hessian, 2);
    const T h = 1e-5;
    for (int a = 0; a < Dim; ++a) {
      fe::PointMatrix<T, Dim> plus = x, minus = x;
      plus.row(a).array() += h;
      minus.row(a).array() -= h;
      fe::Matrix<T> vp(size, n), vm(size, n), gp(size, Dim * n), gm(size, Dim * n);
      fe::orthonormal_polynomials<T, Dim>(shape, degrees, space, plus, vp);
      fe::orthonormal_polynomials<T, Dim>(shape, degrees, space, minus, vm);
      fe::orthonormal_polynomials<T, Dim>(shape, degrees, space, plus, gp, 1);
      fe::orthonormal_polynomials<T, Dim>(shape, degrees, space, minus, gm, 1);
      for (Eigen::Index q = 0; q < n; ++q)
        for (int f = 0; f < size; ++f) {
          const T scale = std::max(T(1), value.col(q).cwiseAbs().maxCoeff()) * T(1 + p[0] * p[0]);
          EXPECT_NEAR(gradient(f, Dim * q + a), (vp(f, q) - vm(f, q)) / (2 * h), 1e-6 * scale);
          for (int b = 0; b < Dim; ++b) {
            EXPECT_NEAR(hessian(f, Dim * Dim * q + Dim * a + b), (gp(f, Dim * q + b) - gm(f, Dim * q + b)) / (2 * h),
                        1e-5 * scale * T(1 + p[0] * p[0]));
            EXPECT_NEAR(hessian(f, Dim * Dim * q + Dim * a + b), hessian(f, Dim * Dim * q + Dim * b + a), 1e-12 * scale);
          }
        }
    }
  }
}

}  // namespace

TYPED_TEST(PolynomialTest, LegendreValuesAndDerivatives) {
  using T = TypeParam;
  fe::Vector<T> x(5);
  x << T(-1), T(-0.5), T(0), T(0.3), T(1);
  fe::Matrix<T> p(4, 5), dp(4, 5), d2p(4, 5);
  fe::jacobi<T>(3, T(0), T(0), x, p);
  fe::jacobi<T>(3, T(0), T(0), x, dp, 1);
  fe::jacobi<T>(3, T(0), T(0), x, d2p, 2);
  const T tol = fe::test::tolerance<T>();
  for (int q = 0; q < 5; ++q) {
    const T X = x(q);
    EXPECT_NEAR(p(0, q), T(1), tol);
    EXPECT_NEAR(p(2, q), (3 * X * X - 1) / 2, tol);
    EXPECT_NEAR(p(3, q), (5 * X * X * X - 3 * X) / 2, tol);
    EXPECT_NEAR(dp(0, q), T(0), tol);
    EXPECT_NEAR(dp(3, q), (15 * X * X - 3) / 2, 10 * tol);
    EXPECT_NEAR(d2p(1, q), T(0), tol);
    EXPECT_NEAR(d2p(3, q), 15 * X, 10 * tol);
  }
}

TYPED_TEST(PolynomialTest, JacobiFirstDegree) {
  using T = TypeParam;
  fe::Vector<T> x(3);
  x << T(-0.7), T(0.1), T(0.9);
  fe::Matrix<T> p(2, 3);
  const T a = T(1.5), b = T(0.5);
  fe::jacobi<T>(1, a, b, x, p);
  for (int q = 0; q < 3; ++q) EXPECT_NEAR(p(1, q), ((a + b + 2) * x(q) + (a - b)) / 2, fe::test::tolerance<T>());
}

TYPED_TEST(PolynomialTest, GaussJacobiIsExact) {
  using T = TypeParam;
  const std::vector<std::pair<T, T>> parameters{{T(0), T(0)}, {T(1), T(0)}, {T(2), T(0)},
                                                {T(0.5), T(-0.5)}, {T(3), T(1)}, {T(-0.5), T(0.25)}};
  for (const auto& [a, b] : parameters)
    for (int n = 1; n <= 10; ++n) {
      fe::Vector<T> x, w;
      fe::gauss_jacobi<T>(n, a, b, x, w);
      ASSERT_EQ(x.size(), n);
      for (int i = 0; i < n; ++i) {
        EXPECT_GT(x(i), T(-1));
        EXPECT_LT(x(i), T(1));
        EXPECT_GT(w(i), T(0));
        if (i > 0) EXPECT_LT(x(i - 1), x(i));
      }
      check_orthogonality<T>(n, a, b, x, w, 2 * n - 1);
    }
}

TYPED_TEST(PolynomialTest, GaussLobattoJacobiIsExact) {
  using T = TypeParam;
  const std::vector<std::pair<T, T>> parameters{{T(0), T(0)}, {T(1), T(0)}, {T(1), T(2)}};
  for (const auto& [a, b] : parameters)
    for (int n = 2; n <= 10; ++n) {
      fe::Vector<T> x, w;
      fe::gauss_lobatto_jacobi<T>(n, a, b, x, w);
      ASSERT_EQ(x.size(), n);
      EXPECT_EQ(x(0), T(-1));
      EXPECT_EQ(x(n - 1), T(1));
      for (int i = 0; i < n; ++i) EXPECT_GT(w(i), T(0));
      check_orthogonality<T>(n, a, b, x, w, 2 * n - 3);
    }
}

TYPED_TEST(PolynomialTest, OrthonormalSize) {
  EXPECT_EQ(fe::orthonormal_size(Shape::point, 3, PolynomialSpace::total_degree), 1);
  EXPECT_EQ(fe::orthonormal_size(Shape::line, 4, PolynomialSpace::tensor), 5);
  EXPECT_EQ(fe::orthonormal_size(Shape::triangle, 3, PolynomialSpace::total_degree), 10);
  EXPECT_EQ(fe::orthonormal_size(Shape::quadrangle, {2, 3}, PolynomialSpace::tensor), 12);
  EXPECT_EQ(fe::orthonormal_size(Shape::quadrangle, 3, PolynomialSpace::total_degree), 10);
  EXPECT_EQ(fe::orthonormal_size(Shape::tetrahedron, 3, PolynomialSpace::total_degree), 20);
  EXPECT_EQ(fe::orthonormal_size(Shape::hexahedron, {1, 2, 3}, PolynomialSpace::tensor), 24);
  EXPECT_EQ(fe::orthonormal_size(Shape::hexahedron, 2, PolynomialSpace::total_degree), 10);
  EXPECT_EQ(fe::orthonormal_size(Shape::prism, 2, PolynomialSpace::tensor), 18);
  EXPECT_EQ(fe::orthonormal_size(Shape::prism, 2, PolynomialSpace::total_degree), 10);
  EXPECT_EQ(fe::orthonormal_size(Shape::pyramid, 2, PolynomialSpace::total_degree), 10);
  const int pyramid[] = {1, 5, 14, 30, 55};
  for (int p = 0; p <= 4; ++p) EXPECT_EQ(fe::orthonormal_size(Shape::pyramid, p, PolynomialSpace::tensor), pyramid[p]);
}

TYPED_TEST(PolynomialTest, OrthonormalOnEveryShape) {
  using T = TypeParam;
  check_orthonormal<T, 0>(Shape::point, {2, 2, 2}, PolynomialSpace::total_degree, false);
  for (int p = 0; p <= 8; ++p) {
    check_orthonormal<T, 1>(Shape::line, {p, p, p}, PolynomialSpace::tensor, false);
    check_orthonormal<T, 2>(Shape::triangle, {p, p, p}, PolynomialSpace::total_degree, false);
    check_orthonormal<T, 2>(Shape::quadrangle, {p, p, p}, PolynomialSpace::total_degree, false);
  }
  for (int p = 0; p <= 6; ++p) {
    check_orthonormal<T, 3>(Shape::tetrahedron, {p, p, p}, PolynomialSpace::total_degree, false);
    check_orthonormal<T, 3>(Shape::hexahedron, {p, p, p}, PolynomialSpace::total_degree, false);
  }
  for (int p = 0; p <= 6; ++p)
    for (PolynomialSpace space : {PolynomialSpace::total_degree, PolynomialSpace::tensor}) {
      check_orthonormal<T, 3>(Shape::prism, {p, p, p}, space, false);
      check_orthonormal<T, 3>(Shape::pyramid, {p, p, p}, space, false);
    }
  check_orthonormal<T, 2>(Shape::quadrangle, {3, 5, 0}, PolynomialSpace::tensor, true);
  check_orthonormal<T, 3>(Shape::hexahedron, {2, 3, 1}, PolynomialSpace::tensor, true);
  check_orthonormal<T, 3>(Shape::hexahedron, {4, 4, 4}, PolynomialSpace::tensor, true);
}

/// Largest residual of the least-squares fit of the rows of `target` by the rows of `basis` (sampled functions).
template <class T>
T fit_residual(const fe::Matrix<T>& basis, const fe::Matrix<T>& target) {
  const fe::Matrix<T> coefficients = basis.transpose().colPivHouseholderQr().solve(target.transpose());
  return (basis.transpose() * coefficients - target.transpose()).cwiseAbs().maxCoeff();
}

TYPED_TEST(PolynomialTest, SpacesOnThePrismAndThePyramid) {
  using T = TypeParam;
  const auto& rule = fe::quadrature<T, 3>(Shape::pyramid, 12);
  const auto& points = rule.points();
  const Eigen::Index n = points.cols();
  for (int p = 1; p <= 4; ++p) {
    // On both shapes, P_p is contained in the tensor space.
    for (Shape shape : {Shape::prism, Shape::pyramid}) {
      fe::Matrix<T> tensor(fe::orthonormal_size(shape, p, PolynomialSpace::tensor), n);
      fe::Matrix<T> total(fe::orthonormal_size(shape, p, PolynomialSpace::total_degree), n);
      fe::orthonormal_polynomials<T, 3>(shape, p, PolynomialSpace::tensor, points, tensor);
      fe::orthonormal_polynomials<T, 3>(shape, p, PolynomialSpace::total_degree, points, total);
      EXPECT_LT(fit_residual<T>(tensor, total), 10 * loose_tolerance<T>()) << fe::detail::name(shape) << " p = " << p;
    }
  }
  // Prism: x^p z^p is in the tensor space. Pyramid: x y / (1 - z) is in the tensor space of order 1.
  fe::Matrix<T> prism(fe::orthonormal_size(Shape::prism, 3, PolynomialSpace::tensor), n), target(1, n);
  fe::orthonormal_polynomials<T, 3>(Shape::prism, 3, PolynomialSpace::tensor, points, prism);
  for (Eigen::Index q = 0; q < n; ++q) target(0, q) = points(0, q) * points(0, q) * points(0, q) * points(2, q) * points(2, q) * points(2, q);
  EXPECT_LT(fit_residual<T>(prism, target), loose_tolerance<T>());
  fe::Matrix<T> pyramid(5, n);
  fe::orthonormal_polynomials<T, 3>(Shape::pyramid, 1, PolynomialSpace::tensor, points, pyramid);
  for (Eigen::Index q = 0; q < n; ++q) target(0, q) = points(0, q) * points(1, q) / (1 - points(2, q));
  EXPECT_LT(fit_residual<T>(pyramid, target), loose_tolerance<T>());
  fe::Matrix<T> linear(4, n);
  fe::orthonormal_polynomials<T, 3>(Shape::pyramid, 1, PolynomialSpace::total_degree, points, linear);
  EXPECT_GT(fit_residual<T>(linear, target), T(1e-3));
}

TYPED_TEST(PolynomialTest, PyramidApex) {
  using T = TypeParam;
  const T tol = std::is_same_v<T, float> ? T(2e-2) : T(1e-5);
  fe::PointMatrix<T, 3> apex(3, 1), near(3, 1);
  apex << T(0), T(0), T(1);
  near << T(0), T(0), T(1) - (std::is_same_v<T, float> ? T(1e-3) : T(1e-7));
  for (int p = 0; p <= 4; ++p)
    for (PolynomialSpace space : {PolynomialSpace::tensor, PolynomialSpace::total_degree}) {
      const int size = fe::orthonormal_size(Shape::pyramid, p, space);
      fe::Matrix<T> value(size, 1), value_near(size, 1), gradient(size, 3), gradient_near(size, 3), hessian(size, 9);
      fe::orthonormal_polynomials<T, 3>(Shape::pyramid, p, space, apex, value);
      fe::orthonormal_polynomials<T, 3>(Shape::pyramid, p, space, near, value_near);
      fe::orthonormal_polynomials<T, 3>(Shape::pyramid, p, space, apex, gradient, 1);
      fe::orthonormal_polynomials<T, 3>(Shape::pyramid, p, space, near, gradient_near, 1);
      EXPECT_TRUE(value.allFinite());
      EXPECT_TRUE(gradient.allFinite());
      const T scale = T(1 + p * p * p);
      EXPECT_LT((value - value_near).cwiseAbs().maxCoeff(), tol * scale) << "p = " << p;
      EXPECT_LT((gradient - gradient_near).cwiseAbs().maxCoeff(), tol * scale * scale) << "p = " << p;
      if (space == PolynomialSpace::tensor && p >= 1)
        EXPECT_THROW((fe::orthonormal_polynomials<T, 3>(Shape::pyramid, p, space, apex, hessian, 2)), std::invalid_argument);
      else
        EXPECT_NO_THROW((fe::orthonormal_polynomials<T, 3>(Shape::pyramid, p, space, apex, hessian, 2)));
    }
}

TYPED_TEST(PolynomialTest, InvalidArguments) {
  using T = TypeParam;
  EXPECT_THROW(fe::orthonormal_size(Shape::triangle, 2, PolynomialSpace::tensor), std::invalid_argument);
  EXPECT_THROW(fe::orthonormal_size(Shape::quadrangle, {1, 2}, PolynomialSpace::total_degree), std::invalid_argument);
  EXPECT_THROW(fe::orthonormal_size(Shape::line, {1, 2}, PolynomialSpace::tensor), std::invalid_argument);
  EXPECT_THROW(fe::orthonormal_size(Shape::tetrahedron, -1, PolynomialSpace::total_degree), std::invalid_argument);
  EXPECT_THROW(fe::orthonormal_size(Shape::prism, {1, 1, 2}, PolynomialSpace::tensor), std::invalid_argument);
  EXPECT_THROW(fe::orthonormal_size(Shape::pyramid, {1, 1, 2}, PolynomialSpace::tensor), std::invalid_argument);
  fe::PointMatrix<T, 2> x(2, 1);
  x << T(0.2), T(0.3);
  fe::Matrix<T> out(4, 1);
  EXPECT_THROW((fe::orthonormal_polynomials<T, 2>(Shape::tetrahedron, 1, PolynomialSpace::total_degree, x, out)),
               std::invalid_argument);
  fe::Vector<T> points, weights;
  EXPECT_THROW(fe::gauss_jacobi<T>(0, T(0), T(0), points, weights), std::invalid_argument);
  EXPECT_THROW(fe::gauss_jacobi<T>(3, T(-1), T(0), points, weights), std::invalid_argument);
}
