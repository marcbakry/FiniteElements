#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "fe/reference/quadrature.hpp"
#include "fe_test_helpers.hpp"

namespace {

using fe::QuadratureFamily;
using fe::Shape;

template <class T>
class QuadratureTest : public ::testing::Test {};
TYPED_TEST_SUITE(QuadratureTest, fe::test::Scalars);

template <class T>
T relative_tolerance() {
  return std::is_same_v<T, float> ? T(2e-4) : T(1e-11);
}

/// a! b! / (a + b)!
long double beta_ratio(int a, int b) {
  long double r = 1;
  for (int k = 1; k <= a; ++k) r *= static_cast<long double>(k) / (b + k);
  return r;
}

/// Integral of x^a y^b z^c over the reference element.
long double monomial_integral(Shape shape, int a, int b, int c) {
  switch (shape) {
    case Shape::line:
      return 1.0L / (a + 1);
    case Shape::quadrangle:
      return 1.0L / ((a + 1) * (b + 1));
    case Shape::hexahedron:
      return 1.0L / ((a + 1) * (b + 1) * (c + 1));
    case Shape::triangle:  // a! b! / (a + b + 2)!
      return beta_ratio(a, b) / ((a + b + 1) * static_cast<long double>(a + b + 2));
    case Shape::prism:
      return beta_ratio(a, b) / ((a + b + 1) * static_cast<long double>(a + b + 2) * (c + 1));
    case Shape::pyramid:  // integral of z^c (1 - z)^(a + b + 2) / ((a + 1) (b + 1))
      return beta_ratio(c, a + b + 2) / ((a + b + c + 3) * static_cast<long double>(a + 1) * (b + 1));
    default: {  // a! b! c! / (a + b + c + 3)!
      const int n = a + b + c;
      return beta_ratio(a, b) * beta_ratio(c, a + b) / ((n + 1) * static_cast<long double>(n + 2) * (n + 3));
    }
  }
}

/// The rule integrates exactly every monomial x^a y^b z^c with a <= pa, b <= pb, c <= pc and a + b + c <= total.
template <class T, int Dim>
void check_exactness(const fe::QuadratureRule<T, Dim>& rule, Shape shape, std::array<int, 3> p, int total) {
  const int n = rule.size();
  std::array<std::vector<std::vector<T>>, 3> powers;  // powers[d][k][q] = x_d(q)^k
  for (int d = 0; d < Dim; ++d) {
    powers[d].assign(static_cast<std::size_t>(p[d] + 1), std::vector<T>(static_cast<std::size_t>(n), T(1)));
    for (int k = 1; k <= p[d]; ++k)
      for (int q = 0; q < n; ++q)
        powers[d][static_cast<std::size_t>(k)][static_cast<std::size_t>(q)] =
            powers[d][static_cast<std::size_t>(k - 1)][static_cast<std::size_t>(q)] * rule.points()(d, q);
  }
  for (int d = Dim; d < 3; ++d) p[d] = 0;
  std::vector<T> wxy(static_cast<std::size_t>(n));
  for (int a = 0; a <= p[0]; ++a)
    for (int b = 0; b <= p[1] && a + b <= total; ++b) {
      for (int q = 0; q < n; ++q) {
        T w = rule.weights()(q);
        if (Dim >= 1) w *= powers[0][static_cast<std::size_t>(a)][static_cast<std::size_t>(q)];
        if (Dim >= 2) w *= powers[1][static_cast<std::size_t>(b)][static_cast<std::size_t>(q)];
        wxy[static_cast<std::size_t>(q)] = w;
      }
      for (int c = 0; c <= p[2] && a + b + c <= total; ++c) {
        T sum = T(0);
        for (int q = 0; q < n; ++q)
          sum += wxy[static_cast<std::size_t>(q)] * (Dim == 3 ? powers[2][static_cast<std::size_t>(c)][static_cast<std::size_t>(q)] : T(1));
        const long double exact = monomial_integral(shape, a, b, c);
        ASSERT_NEAR(sum, static_cast<T>(exact), relative_tolerance<T>() * static_cast<T>(exact))
            << fe::detail::name(shape) << ", " << n << " points, monomial " << a << " " << b << " " << c;
      }
    }
}

template <class T, int Dim>
void check_rule(const fe::QuadratureRule<T, Dim>& rule, Shape shape, int requested) {
  const auto& element = fe::reference_element<T, Dim>(shape);
  ASSERT_EQ(rule.points().cols(), rule.size());
  ASSERT_EQ(rule.weights().size(), rule.size());
  EXPECT_EQ(rule.shape(), shape);
  EXPECT_GE(rule.orders()[0], requested);
  EXPECT_NEAR(rule.weights().sum(), element.measure(), relative_tolerance<T>());
  for (int q = 0; q < rule.size(); ++q) {
    EXPECT_GT(rule.weights()(q), T(0));
    EXPECT_TRUE(element.contains(rule.points().col(q), T(0)));
  }
  const int degree = rule.orders()[0];
  check_exactness<T, Dim>(rule, shape, {degree, degree, degree}, degree);
}

/// Every point of a symmetric rule is mapped by every symmetry onto a point with the same weight.
template <class T, int Dim>
void check_symmetry(const fe::QuadratureRule<T, Dim>& rule) {
  const auto& element = fe::reference_element<T, Dim>(rule.shape());
  const T tol = 100 * fe::test::tolerance<T>();
  for (int s = 0; s < element.num_symmetries(); ++s) {
    const auto& map = element.symmetry_map(s);
    for (int q = 0; q < rule.size(); ++q) {
      const Eigen::Matrix<T, Dim, 1> image = map.origin + map.jacobian * rule.points().col(q);
      bool found = false;
      for (int r = 0; r < rule.size() && !found; ++r)
        found = (rule.points().col(r) - image).norm() < tol && std::abs(rule.weights()(r) - rule.weights()(q)) < tol;
      EXPECT_TRUE(found) << "symmetry " << s << ", point " << q;
    }
  }
}

}  // namespace

TYPED_TEST(QuadratureTest, Line) {
  using T = TypeParam;
  for (QuadratureFamily family : {QuadratureFamily::gauss_legendre, QuadratureFamily::gauss_lobatto})
    for (int order = 0; order <= 50; ++order) {
      const auto& rule = fe::quadrature<T, 1>(Shape::line, order, family);
      const int expected = family == QuadratureFamily::gauss_legendre ? order / 2 + 1 : (order + 4) / 2;
      ASSERT_EQ(rule.size(), expected);
      EXPECT_TRUE(rule.symmetric());
      EXPECT_EQ(&rule.factor(0), &rule);
      check_rule<T, 1>(rule, Shape::line, order);
      if (family == QuadratureFamily::gauss_lobatto) {
        EXPECT_EQ(rule.points()(0, 0), T(0));
        EXPECT_EQ(rule.points()(0, rule.size() - 1), T(1));
      }
      for (int q = 0; q < rule.size(); ++q)
        EXPECT_NEAR(rule.points()(0, q) + rule.points()(0, rule.size() - 1 - q), T(1), fe::test::tolerance<T>());
    }
}

TYPED_TEST(QuadratureTest, Quadrangle) {
  using T = TypeParam;
  for (QuadratureFamily family : {QuadratureFamily::gauss_legendre, QuadratureFamily::gauss_lobatto})
    for (int order = 0; order <= 41; ++order) {
      const auto& rule = fe::quadrature<T, 2>(Shape::quadrangle, order, family);
      EXPECT_TRUE(rule.symmetric());
      check_rule<T, 2>(rule, Shape::quadrangle, order);
    }
  const auto& rule = fe::quadrature<T, 2>(Shape::quadrangle, {2, 5});
  EXPECT_FALSE(rule.symmetric());
  EXPECT_EQ(rule.orders(), (fe::Orders{3, 5}));
  EXPECT_EQ(rule.factor(0).size(), 2);
  EXPECT_EQ(rule.factor(1).size(), 3);
  EXPECT_EQ(&rule.factor(1), (&fe::quadrature<T, 1>(Shape::line, 5)));
  check_exactness<T, 2>(rule, Shape::quadrangle, {3, 5, 0}, 8);
  check_symmetry<T, 2>(fe::quadrature<T, 2>(Shape::quadrangle, 6, QuadratureFamily::gauss_lobatto));
}

TYPED_TEST(QuadratureTest, Hexahedron) {
  using T = TypeParam;
  for (int order : {0, 1, 2, 3, 5, 8, 13, 20, 29, 40}) {
    const auto& rule = fe::quadrature<T, 3>(Shape::hexahedron, order);
    check_rule<T, 3>(rule, Shape::hexahedron, order);
  }
  check_rule<T, 3>(fe::quadrature<T, 3>(Shape::hexahedron, 9, QuadratureFamily::gauss_lobatto), Shape::hexahedron, 9);
  const auto& rule = fe::quadrature<T, 3>(Shape::hexahedron, {1, 4, 7});
  EXPECT_FALSE(rule.symmetric());
  EXPECT_EQ(rule.size(), 1 * 3 * 4);
  check_exactness<T, 3>(rule, Shape::hexahedron, {1, 5, 7}, 13);
  check_symmetry<T, 3>(fe::quadrature<T, 3>(Shape::hexahedron, 5));
}

TYPED_TEST(QuadratureTest, Triangle) {
  using T = TypeParam;
  for (int order = 0; order <= 40; ++order) {
    const auto& rule = fe::quadrature<T, 2>(Shape::triangle, order);
    EXPECT_TRUE(rule.symmetric());
    EXPECT_EQ(rule.orders()[0], std::max(order, 1));
    check_rule<T, 2>(rule, Shape::triangle, order);
    if (order <= 12) check_symmetry<T, 2>(rule);
  }
  for (int order : {41, 45, 50}) {
    const auto& rule = fe::quadrature<T, 2>(Shape::triangle, order);
    EXPECT_FALSE(rule.symmetric());
    check_rule<T, 2>(rule, Shape::triangle, order);
  }
}

TYPED_TEST(QuadratureTest, Tetrahedron) {
  using T = TypeParam;
  for (int order = 0; order <= 40; ++order) {
    const auto& rule = fe::quadrature<T, 3>(Shape::tetrahedron, order);
    EXPECT_TRUE(rule.symmetric());
    EXPECT_EQ(rule.orders()[0], std::max(order, 1));
    check_rule<T, 3>(rule, Shape::tetrahedron, order);
    if (order <= 8) check_symmetry<T, 3>(rule);
  }
  for (int order : {41, 46}) {
    const auto& rule = fe::quadrature<T, 3>(Shape::tetrahedron, order);
    EXPECT_FALSE(rule.symmetric());
    check_rule<T, 3>(rule, Shape::tetrahedron, order);
  }
}

TYPED_TEST(QuadratureTest, Prism) {
  using T = TypeParam;
  for (int order = 0; order <= 40; ++order) {
    const auto& rule = fe::quadrature<T, 3>(Shape::prism, order);
    EXPECT_TRUE(rule.symmetric());
    EXPECT_GE(rule.orders()[0], order);
    EXPECT_EQ(rule.size(), (fe::quadrature<T, 2>(Shape::triangle, order).size() * (order / 2 + 1)));
    check_rule<T, 3>(rule, Shape::prism, order);
    if (order <= 8) check_symmetry<T, 3>(rule);
  }
  const auto& rule = fe::quadrature<T, 3>(Shape::prism, 43);
  EXPECT_FALSE(rule.symmetric());
  check_rule<T, 3>(rule, Shape::prism, 43);
  EXPECT_THROW(rule.factor(0), std::invalid_argument);
}

TYPED_TEST(QuadratureTest, Pyramid) {
  using T = TypeParam;
  for (int order = 0; order <= 30; ++order) {
    const auto& rule = fe::quadrature<T, 3>(Shape::pyramid, order);
    const int n = order / 2 + 1;
    EXPECT_FALSE(rule.symmetric());
    EXPECT_EQ(rule.orders()[0], 2 * n - 1);
    EXPECT_EQ(rule.size(), n * n * n);
    check_rule<T, 3>(rule, Shape::pyramid, order);
    for (int q = 0; q < rule.size(); ++q) EXPECT_LT(rule.points()(2, q), T(1));
  }
  EXPECT_EQ((&fe::quadrature<T, 3>(Shape::pyramid, 4)), (&fe::quadrature<T, 3>(Shape::pyramid, 5)));
}

TYPED_TEST(QuadratureTest, Point) {
  using T = TypeParam;
  const auto& rule = fe::quadrature<T, 0>(Shape::point, 3);
  EXPECT_EQ(rule.size(), 1);
  EXPECT_EQ(rule.weights()(0), T(1));
}

TYPED_TEST(QuadratureTest, RulesAreCachedAndShared) {
  using T = TypeParam;
  const auto line = [](int order) { return &fe::quadrature<T, 1>(Shape::line, order); };
  const auto quadrangle = [](fe::Orders orders) { return &fe::quadrature<T, 2>(Shape::quadrangle, orders); };
  const auto triangle = [](int order) { return &fe::quadrature<T, 2>(Shape::triangle, order); };
  const auto edge = [](int order) { return &fe::entity_quadrature<T, 2>(Shape::triangle, 1, 0, order); };
  EXPECT_EQ(line(4), line(5));
  EXPECT_EQ(quadrangle(3), quadrangle({3, 3}));
  EXPECT_EQ(triangle(0), triangle(1));
  EXPECT_NE(triangle(5), triangle(6));
  EXPECT_EQ(edge(4), edge(5));
  EXPECT_EQ((&fe::entity_quadrature<T, 2>(Shape::triangle, 2, 0, 4)), triangle(4));
}

TYPED_TEST(QuadratureTest, SubEntityRules) {
  using T = TypeParam;
  const T tol = relative_tolerance<T>();
  // Hypotenuse of the triangle, from (1, 0) to (0, 1).
  const auto& edge = fe::entity_quadrature<T, 2>(Shape::triangle, 1, 0, 3);
  EXPECT_EQ(edge.shape(), Shape::line);
  EXPECT_NEAR(edge.weights().sum(), std::sqrt(T(2)), tol);
  EXPECT_NEAR(edge.weights().dot(edge.points().row(0).transpose()), std::sqrt(T(2)) / 2, tol);
  for (int q = 0; q < edge.size(); ++q) EXPECT_NEAR(edge.points()(0, q) + edge.points()(1, q), T(1), tol);
  EXPECT_EQ(edge.factor(0).size(), edge.size());
  // Face 0 of the tetrahedron, x + y + z = 1.
  const auto& face = fe::entity_quadrature<T, 3>(Shape::tetrahedron, 2, 0, 2);
  EXPECT_EQ(face.shape(), Shape::triangle);
  EXPECT_NEAR(face.weights().sum(), std::sqrt(T(3)) / 2, tol);
  EXPECT_NEAR(face.weights().dot(face.points().row(0).transpose()), std::sqrt(T(3)) / 6, tol);
  for (int q = 0; q < face.size(); ++q) EXPECT_NEAR(face.points().col(q).sum(), T(1), tol);
  // Face x = 1 of the hexahedron: integral of y z.
  const auto& square = fe::entity_quadrature<T, 3>(Shape::hexahedron, 2, 1, 2, QuadratureFamily::gauss_lobatto);
  EXPECT_EQ(square.shape(), Shape::quadrangle);
  EXPECT_NEAR(square.weights().dot((square.points().row(1).array() * square.points().row(2).array()).matrix().transpose()),
              T(0.25), tol);
  for (int q = 0; q < square.size(); ++q) EXPECT_EQ(square.points()(0, q), T(1));
  EXPECT_EQ(&square.factor(0), (&fe::quadrature<T, 1>(Shape::line, 2, QuadratureFamily::gauss_lobatto)));
  // Face 2 of the prism, x + y = 1, and face 4 of the pyramid, x + z = 1.
  const auto& side = fe::entity_quadrature<T, 3>(Shape::prism, 2, 2, 3);
  EXPECT_EQ(side.shape(), Shape::quadrangle);
  EXPECT_NEAR(side.weights().sum(), std::sqrt(T(2)), tol);
  for (int q = 0; q < side.size(); ++q) EXPECT_NEAR(side.points()(0, q) + side.points()(1, q), T(1), tol);
  const auto& slope = fe::entity_quadrature<T, 3>(Shape::pyramid, 2, 4, 3);
  EXPECT_EQ(slope.shape(), Shape::triangle);
  EXPECT_NEAR(slope.weights().sum(), std::sqrt(T(2)) / 2, tol);
  for (int q = 0; q < slope.size(); ++q) EXPECT_NEAR(slope.points()(0, q) + slope.points()(2, q), T(1), tol);
  // Vertex 2 of the quadrangle.
  const auto& vertex = fe::entity_quadrature<T, 2>(Shape::quadrangle, 0, 2, 7);
  ASSERT_EQ(vertex.size(), 1);
  EXPECT_EQ(vertex.weights()(0), T(1));
  EXPECT_EQ(vertex.points()(0, 0), T(1));
  EXPECT_EQ(vertex.points()(1, 0), T(1));
}

TYPED_TEST(QuadratureTest, InvalidArguments) {
  using T = TypeParam;
  EXPECT_THROW((fe::quadrature<T, 2>(Shape::triangle, 3, QuadratureFamily::gauss_lobatto)), std::invalid_argument);
  EXPECT_THROW((fe::quadrature<T, 2>(Shape::triangle, {1, 2})), std::invalid_argument);
  EXPECT_THROW((fe::quadrature<T, 2>(Shape::quadrangle, {1, 2, 3})), std::invalid_argument);
  EXPECT_THROW((fe::quadrature<T, 1>(Shape::line, -1)), std::invalid_argument);
  EXPECT_THROW((fe::quadrature<T, 2>(Shape::tetrahedron, 2)), std::invalid_argument);
  EXPECT_THROW((fe::entity_quadrature<T, 2>(Shape::triangle, 1, 3, 2)), std::invalid_argument);
  EXPECT_THROW((fe::entity_quadrature<T, 2>(Shape::triangle, 3, 0, 2)), std::invalid_argument);
  EXPECT_THROW((fe::quadrature<T, 2>(Shape::triangle, 2).factor(0)), std::invalid_argument);
  EXPECT_THROW((fe::quadrature<T, 3>(Shape::prism, 3, QuadratureFamily::gauss_lobatto)), std::invalid_argument);
  EXPECT_THROW((fe::quadrature<T, 3>(Shape::pyramid, 3, QuadratureFamily::gauss_lobatto)), std::invalid_argument);
  EXPECT_THROW((fe::quadrature<T, 3>(Shape::prism, {1, 2, 3})), std::invalid_argument);
  EXPECT_THROW((fe::quadrature<T, 3>(Shape::pyramid, {2, 2, 3})), std::invalid_argument);
}
