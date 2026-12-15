// Tests of the potentials: Green's representation formula, which is exact on any closed surface or line, for a harmonic
// function and its gradient, at every distance from the interface and on it, from both sides; the jumps of the
// potentials of finite element fields; their agreement with the operators; every kind of field and of product; a kernel
// that decays; the right sides, the threads, the options and the errors. Then the medium of points around nested,
// disjoint, open and touching interfaces.

#include <gtest/gtest.h>

#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <string>
#include <vector>

#include "bem_test_helpers.hpp"
#include "fe/bem/assemble.hpp"
#include "fe/bem/potential.hpp"

namespace fe {
namespace {

using C = std::complex<double>;

template <class T, int D>
using PlainModel = BemModel<T, D, Medium<T>>;

/// An interface between two media without coefficients: 0 behind its normals, 1 in front of them.
template <class T, int D>
PlainModel<T, D> between(const Mesh<T, D - 1, D>& mesh) {
  return PlainModel<T, D>({Medium<T>::other(0), Medium<T>::other(1)}, {{&mesh, 0, 1}});
}

/// A harmonic polynomial u and its gradient.
template <int D>
double harmonic(const Eigen::Matrix<double, D, 1>& y) {
  return 1 + 2 * y(0) - y(1) + y(0) * y(0) - y(1) * y(1) + (D == 3 ? y(0) * y(D - 1) : 0.0);
}
template <int D>
Eigen::Matrix<double, D, 1> harmonic_gradient(const Eigen::Matrix<double, D, 1>& y) {
  Eigen::Matrix<double, D, 1> g = Eigen::Matrix<double, D, 1>::Zero();
  g(0) = 2 + 2 * y(0) + (D == 3 ? y(D - 1) : 0.0);
  g(1) = -1 - 2 * y(1);
  if (D == 3) g(D - 1) = y(0);
  return g;
}

/// Green's representation of this function by its own traces, G du/dn - dG/dn u, and its gradient in x, (1 + D) x 1: a
/// kernel of the user, to integrate against the density 1. Its gradient is hypersingular.
template <class T, int D>
struct GreenKernel {
  using Scalar = T;
  using Vec = Eigen::Matrix<double, D, 1>;
  int rows() const { return 1 + D; }
  int cols() const { return 1; }
  KernelInfo<T> info() const { return {Singularity::hyper, 0, false}; }
  void operator()(const KernelPoints<T, D>& p, MatrixOut<T> v) const {
    for (Index j = 0; j < p.d.cols(); ++j) {
      const Vec d = p.d.col(j).template cast<double>(), n = p.ny.col(j).template cast<double>();
      const Vec y = p.y.col(j).template cast<double>();
      const double r = d.norm(), u = harmonic<D>(y), q = harmonic_gradient<D>(y).dot(n), dn = d.dot(n);
      const double c = (D == 3 ? 0.25 : 0.5) / test::pi, f = c / std::pow(r, D);  // grad_x G = -f d, dG/dn_y = f d . n
      v(0, j) = T((D == 3 ? c / r : -c * std::log(r)) * q - f * dn * u);
      v.col(j).template tail<D>() = (-f * d * q - u * f * (n - D * dn / (r * r) * d)).template cast<T>();
    }
  }
};

/// The largest errors of u and of its gradient at a set of distances (in cells) from points of the first cells, on both
/// sides. From the inside, the formula gives u; from the outside, 0.
template <class T, int D>
void check_green(const std::string& name, const Mesh<T, D - 1, D>& mesh, double value_bound, double gradient_bound) {
  const PlainModel<T, D> model = between<T, D>(mesh);
  const FunctionSpace<T, D - 1, D> constant(mesh, Family::DG_points, 0);
  const Matrix<T> one = Matrix<T>::Ones(constant.num_dofs(), 1);
  for (const double distance : {0.3, 0.05, 1e-3, 5e-5, 1e-7, 0.0}) {
    double worst = 0, worst_gradient = 0;
    for (const Side side : {Side::inside, Side::outside}) {
      Potential<T, PlainModel<T, D>> p(model, {{&constant}}, 1 + D);
      p.add(0, Operator::value, side, GreenKernel<T, D>());
      for (const Index cell : {Index(0), mesh.num_cells() / 2})
        for (const double s : {0.3, 0.02, 0.0}) {  // in the cell, close to its edge, at a vertex
          const auto [foot, n] = mesh.normals(cell, PointMatrix<T, D - 1>::Constant(D - 1, 1, T(s)));
          const double move = (side == Side::inside ? -1 : 1) * distance * double(mesh.size(cell));
          const PointMatrix<T, D> x =
              (foot.col(0).template cast<double>() + move * n.col(0).template cast<double>()).template cast<T>();
          Matrix<T> v = Matrix<T>::Zero(1 + D, 1);
          evaluate(p, x, one, v);
          const Eigen::Matrix<double, D, 1> at = x.col(0).template cast<double>();
          const double u = side == Side::inside ? harmonic<D>(at) : 0;
          Eigen::Matrix<double, D, 1> g = harmonic_gradient<D>(at);
          if (side == Side::outside) g.setZero();
          worst = std::max(worst, std::abs(double(v(0)) - u));
          worst_gradient = std::max(worst_gradient, (v.col(0).template tail<D>().template cast<double>() - g).norm());
        }
    }
    std::printf("%s, at %.0e: errors %.1e, of the gradient %.1e\n", name.c_str(), distance, worst, worst_gradient);
    EXPECT_LT(worst, value_bound) << name << " at " << distance;
    // Next to the interface, the rounding errors limit the hypersingular kernel in float.
    if (std::is_same_v<T, double> || distance >= 0.05)
      EXPECT_LT(worst_gradient, gradient_bound) << name << " at " << distance;
  }
}

TEST(BemPotentials, GreenFormula) {
  check_green<double, 3>("sphere of 32 triangles of order 3", test::sphere<double>(1, 3), 5e-5, 5e-4);
  check_green<double, 3>("sphere of 24 quadrangles of order 4", test::quadrangle_cube<double>(2, 4, true), 1e-6, 1e-4);
  check_green<double, 3>("cube of 12 triangles", test::triangle_cube<double>(), 2e-5, 2e-4);
  check_green<double, 2>("circle of 8 lines of order 4", test::circle<double>(8, 4), 1e-5, 1e-4);
  check_green<double, 2>("polygon of 12 lines", test::circle<double>(12, 1), 1e-5, 3e-4);
  check_green<float, 2>("circle of 8 lines of order 3, float", test::circle<float>(8, 3), 1e-3, 1e-3);
  check_green<float, 3>("sphere of 32 triangles of order 3, float", test::sphere<float>(1, 3), 1e-3, 1e-3);
}

/// A point inside a cell, and the value there of a function of a space.
template <class T, int D>
std::pair<PointMatrix<T, D>, Matrix<T>> sample(const FunctionSpace<T, D - 1, D>& space, const Vector<T>& u, Index cell,
                                               Matrix<T>* normal = nullptr) {
  CellValues<T, D - 1, D> v(space);
  v.reinit(cell, PointMatrix<T, D - 1>::Constant(D - 1, 1, T(0.3)));
  Matrix<T> value = Matrix<T>::Zero(space.value_size(), 1);
  for (int i = 0; i < v.size(); ++i) value += u(v.dofs()[i]) * v.bf()[0].row(i).transpose();
  if (normal) *normal = v.normals();
  return {v.points(), value};
}

TEST(BemPotentials, Jumps) {
  // With n the normal of the mesh: seen from each medium with its own normal n_m, the limit of K_m u is (its principal
  // value) - u / 2, so that the sum of the two is -u; the single layer is continuous, and the sum of n_m . grad (V_m q)
  // is q.
  const auto mesh = test::quadrangle_cube<double>(2, 2, true);
  const PlainModel<double, 3> model = between<double, 3>(mesh);
  const FunctionSpace<double, 2, 3> p2(mesh, Family::Lagrange, 2);
  const Vector<double> u = test::interpolate(p2, [](const Eigen::Vector3d& x) { return 1 + x(0) - 2 * x(1) * x(2); });
  for (const Index cell : {0, 7, 20}) {
    Matrix<double> n;
    const auto [x, value] = sample<double, 3>(p2, u, cell, &n);
    Matrix<double> k[2], v[2], g[2];
    for (const int m : {0, 1}) {
      const Side side = m == 0 ? Side::inside : Side::outside;
      auto twice = potential<double>(model, {{&p2}}, 1), single = potential<double>(model, {{&p2}}, 1);
      auto gradient = potential<double>(model, {{&p2}}, 3);
      twice.add(0, Operator::value, side, laplace(KernelPart::normal_y));
      single.add(0, Operator::value, side, laplace());
      gradient.add(0, Operator::value, side, laplace(KernelPart::gradient_x));
      k[m] = v[m] = Matrix<double>::Zero(1, 1);
      g[m] = Matrix<double>::Zero(3, 1);
      evaluate(twice, x, u, k[m]);
      evaluate(single, x, u, v[m]);
      evaluate(gradient, x, u, g[m]);
    }
    EXPECT_NEAR(k[0](0) + k[1](0), -value(0), 1e-6);
    // In one potential, each of the two terms takes the limit from its side.
    auto both = potential<double>(model, {{&p2}}, 1);
    both.add(0, Operator::value, Side::both, laplace(KernelPart::normal_y));
    Matrix<double> sum = Matrix<double>::Zero(1, 1);
    evaluate(both, x, u, sum);
    EXPECT_NEAR(sum(0), -value(0), 1e-6);
    EXPECT_NEAR(v[0](0), v[1](0), 1e-6);
    EXPECT_LT((g[0] - g[1] - value(0) * n).norm(), 1e-5);  // n . grad jumps by q, the tangential part is continuous
  }
}

TEST(BemPotentials, AgreeWithTheOperators) {
  // <V u, v> and <K u, v> from the operators, and by integrating the limits of the potentials at the points of a rule,
  // with the identity of the jump: the limit of the double layer is K u - u / 2.
  const auto mesh = test::quadrangle_cube<double>(1, 3, true);
  const BemModel<double, 3> model({Medium<C>::acoustic(0, 1, 3, 1), Medium<C>::acoustic(1, 1, C(4, -0.3), 1)},
                                  {{&mesh, 0, 1}});
  const FunctionSpace<double, 2, 3> p2(mesh, Family::Lagrange, 2);
  const Vector<C> u =
      test::interpolate(p2, [](const Eigen::Vector3d& x) { return x(0) + 2 * x(1) * x(2); }).cast<C>() * C(1, 0.5);
  for (const Side side : {Side::inside, Side::outside}) {
    BemQuadrature fine;
    fine.degree = 12, fine.near_degree = 14, fine.singular_order = {9, 9, 9};
    auto op = boundary_operator<C>(model, {{&p2}}, fine);
    op.add(0, Operator::value, 0, Operator::value, side, helmholtz())
        .add(0, Operator::value, 0, Operator::value, side, helmholtz(KernelPart::normal_y), C(2))
        .add_local(0, Operator::value, 0, Operator::value, C(-1));
    auto p = potential<C>(model, {{&p2}}, 1, fine);
    p.add(0, Operator::value, side, helmholtz()).add(0, Operator::value, side, helmholtz(KernelPart::normal_y), C(2));
    Matrix<C> A;
    assemble(op, A);
    Vector<C> tested = Vector<C>::Zero(p2.num_dofs());
    CellValues<double, 2, 3> v(p2);
    for (Index c = 0; c < mesh.num_cells(); ++c) {
      v.reinit(c, quadrature<double, 2>(Shape::quadrangle, 14));
      Matrix<C> values = Matrix<C>::Zero(v.num_points(), 1);
      evaluate(p, v.points(), u, values);
      for (int q = 0; q < v.num_points(); ++q)
        for (int i = 0; i < v.size(); ++i) tested(v.dofs()[i]) += v.weights()(q) * v.bf()[q](i, 0) * values(q);
    }
    EXPECT_LT((tested - A * u).norm(), 2e-4 * (A * u).norm());
  }
}

TEST(BemPotentials, FieldsAndProducts) {
  // Every kind of density against the sum over a fine rule, at points away from the interface: copies, a basis, vector
  // functions with the dot and the cross products, a matrix kernel, surface operators, oriented fields, and several
  // fields and components in one potential.
  const auto mesh = test::sphere<double>(1, 2);
  const PlainModel<double, 3> model({Medium<double>::other(0), Medium<double>::other(1)}, {{&mesh, 0, 1}});
  const FunctionSpace<double, 2, 3> p1(mesh, Family::Lagrange, 1), rt(mesh, Family::RT, 0);
  Eigen::SparseMatrix<double> basis(p1.num_dofs(), 2);  // two combinations of the hat functions
  basis.insert(0, 0) = 2, basis.insert(3, 0) = -1, basis.insert(5, 1) = 1;
  const std::vector<BoundaryField<double, 3>> fields = {{&p1, 3}, {&p1, 1, &basis}, {&rt, 1, nullptr, true}};
  const PointMatrix<double, 3> points =
      (PointMatrix<double, 3>(3, 3) << 3, -2, 0.1, 1, 2.5, 0, 0.5, 3, -0.2).finished();
  for (const Side side : {Side::inside, Side::outside}) {
    const double s = side == Side::inside ? 1 : -1;
    BemQuadrature rules;
    rules.degree = rules.near_degree = 12;
    auto p = potential<double>(model, fields, 5, rules);
    p.add(0, Operator::value, side, laplace(), 2.0)                                              // G u, 3 copies
        .add(1, Operator::grad, side, laplace())                                                 // G grad u
        .add(1, Operator::curlS, side, laplace())                                                // G curlS u
        .add(2, Operator::value, side, laplace(KernelPart::gradient_x), 1.0, Product::cross, 1)  // grad G x J
        .add(2, Operator::div, side, laplace(KernelPart::gradient_x), 1.0, Product::dot, 2)      // grad G div J
        .add(1, Operator::value, side, laplace(KernelPart::normal_y), 3.0, Product::dot, 4);     // dG/dn u
    ASSERT_EQ(p.size(), 3 * p1.num_dofs() + 2 + rt.num_dofs());
    Matrix<double> x(p.size(), 2);
    for (Index i = 0; i < x.rows(); ++i) x(i, 0) = std::sin(1.0 + double(i)), x(i, 1) = std::cos(3.0 * double(i));
    Matrix<double> values = Matrix<double>::Constant(5 * points.cols(), 2, 0.25);  // added into
    evaluate(p, points, x, values);
    Matrix<double> expected = Matrix<double>::Constant(5 * points.cols(), 2, 0.25);
    CellValues<double, 2, 3> vs(p1), vv(rt);
    for (Index r = 0; r < 2; ++r) {
      const Eigen::Map<const Matrix<double>> copies(x.col(r).data(), p1.num_dofs(), 3);
      const Vector<double> w = basis * x.col(r).segment(p.offset(1), 2), J = x.col(r).tail(rt.num_dofs());
      for (Index c = 0; c < mesh.num_cells(); ++c) {
        vs.reinit(c, quadrature<double, 2>(Shape::triangle, 12));
        vv.reinit(c, quadrature<double, 2>(Shape::triangle, 12));
        for (int q = 0; q < vs.num_points(); ++q) {
          Eigen::Vector3d u = Eigen::Vector3d::Zero(), g = u, curl = u, j = u;
          double value = 0, div = 0;
          for (int i = 0; i < vs.size(); ++i) {
            u += vs.bf()[q](i, 0) * copies.row(vs.dofs()[i]).transpose();
            value += vs.bf()[q](i, 0) * w(vs.dofs()[i]);
            g += w(vs.dofs()[i]) * vs.grad_bf()[q].row(i).transpose();
          }
          for (int i = 0; i < vv.size(); ++i) {
            j += s * J(vv.dofs()[i]) * vv.bf()[q].row(i).transpose();
            div += s * J(vv.dofs()[i]) * vv.div_bf()[q](i, 0);
          }
          const Eigen::Vector3d n = s * vs.normals().col(q);
          curl = g.cross(n);
          for (Index k = 0; k < points.cols(); ++k) {
            const Eigen::Vector3d d = points.col(k) - vs.points().col(q);
            const double G = 1 / (4 * test::pi * d.norm()), weight = vs.weights()(q);
            const Eigen::Vector3d grad = -d * G / d.squaredNorm();
            expected.col(r).segment<3>(5 * k) += weight * G * (2 * u + g + curl);
            expected.col(r).segment<3>(5 * k + 1) += weight * grad.cross(j);
            expected.col(r).segment<3>(5 * k + 2) += weight * div * grad;
            expected(5 * k + 4, r) -= weight * 3 * value * grad.dot(n);
          }
        }
      }
    }
    EXPECT_LT((values - expected).cwiseAbs().maxCoeff(), 1e-9 * expected.cwiseAbs().maxCoeff());
  }
}

TEST(BemPotentials, TwoDimensions) {
  // The cross product and the surface curl in the plane, against a fine rule.
  const auto line = test::circle<double>(6, 3);
  const PlainModel<double, 2> model = between<double, 2>(line);
  const FunctionSpace<double, 1, 2> p2(line, Family::Lagrange, 2);
  const Vector<double> u = test::interpolate(p2, [](const Eigen::Vector2d& x) { return x(0) - 3 * x(0) * x(1); });
  const Eigen::Vector2d at(1.9, -0.7);
  for (const Side side : {Side::inside, Side::outside}) {
    BemQuadrature rules;
    rules.degree = rules.near_degree = 20;
    auto p = potential<double>(model, {{&p2}}, 2, rules);
    p.add(0, Operator::grad, side, laplace(KernelPart::gradient_x), 1.0, Product::cross)
        .add(0, Operator::curlS, side, laplace(), 1.0, Product::dot, 1);
    Matrix<double> values = Matrix<double>::Zero(2, 1);
    evaluate(p, at, u, values);
    double cross = 0, curl = 0;
    CellValues<double, 1, 2> v(p2);
    for (Index c = 0; c < line.num_cells(); ++c) {
      v.reinit(c, quadrature<double, 1>(Shape::line, 20));
      for (int q = 0; q < v.num_points(); ++q) {
        Eigen::Vector2d g = Eigen::Vector2d::Zero();
        for (int i = 0; i < v.size(); ++i) g += u(v.dofs()[i]) * v.grad_bf()[q].row(i).transpose();
        const Eigen::Vector2d d = at - v.points().col(q), n = (side == Side::inside ? 1 : -1) * v.normals().col(q);
        const double r = d.norm();
        cross -= v.weights()(q) * (d(0) * g(1) - d(1) * g(0)) / (2 * test::pi * r * r);
        curl -= v.weights()(q) * (g(0) * n(1) - g(1) * n(0)) * std::log(r) / (2 * test::pi);
      }
    }
    EXPECT_NEAR(values(0), cross, 1e-10);
    EXPECT_NEAR(values(1), curl, 1e-10);
  }
}

TEST(BemPotentials, Decay) {
  // The single layer of the density 1 of the unit sphere for exp(-kappa r) / (4 pi r): sinh(kappa) exp(-kappa r) /
  // (kappa r) outside, exp(-kappa) sinh(kappa r) / (kappa r) inside. Far away, the cells are negligible and the value
  // is 0.
  const double kappa = 12;
  const auto mesh = test::sphere<double>(2, 3);
  const PlainModel<double, 3> model({Medium<double>::screened(0, kappa), Medium<double>::screened(1, kappa)},
                                    {{&mesh, 0, 1}});
  const FunctionSpace<double, 2, 3> one(mesh, Family::DG_points, 0);
  auto p = potential<double>(model, {{&one}}, 1);
  p.add(0, Operator::value, Side::inside, modified_helmholtz());
  const Eigen::Vector3d e = Eigen::Vector3d(1, 2, -1).normalized();
  const std::vector<double> radii = {0.5, 0.9, 1.0, 1.1, 1.5, 4.0};
  PointMatrix<double, 3> x(3, 6);
  for (std::size_t k = 0; k < radii.size(); ++k) x.col(Index(k)) = radii[k] * e;
  Matrix<double> values = Matrix<double>::Zero(6, 1);
  evaluate(p, x, Matrix<double>::Ones(one.num_dofs(), 1), values);
  for (std::size_t k = 0; k < 5; ++k) {
    const double r = radii[k];
    const double exact = r < 1 ? std::exp(-kappa) * std::sinh(kappa * r) / (kappa * r)
                               : std::sinh(kappa) * std::exp(-kappa * r) / (kappa * r);
    EXPECT_NEAR(values(Index(k)) / exact, 1, 2e-2) << r;
  }
  EXPECT_EQ(values(5), 0);
  // Beside a kernel that does not decay, nothing is left out: the single layer of Laplace is 1 / r.
  p.add(0, Operator::value, Side::inside, laplace());
  values.setZero();
  evaluate(p, x, Matrix<double>::Ones(one.num_dofs(), 1), values);
  EXPECT_NEAR(values(5), 1 / radii[5], 1e-3);
}

TEST(BemPotentials, RightSidesAndThreads) {
  const auto mesh = test::sphere<double>(1, 2);
  const PlainModel<double, 3> model = between<double, 3>(mesh);
  const FunctionSpace<double, 2, 3> p1(mesh, Family::Lagrange, 1);
  auto p = potential<double>(model, {{&p1}}, 1);
  p.add(0, Operator::value, Side::inside, laplace(KernelPart::normal_y));
  PointMatrix<double, 3> x(3, 40);
  for (Index j = 0; j < x.cols(); ++j)
    x.col(j) = (0.05 * double(j) + 0.1) * Eigen::Vector3d(std::sin(double(j)), std::cos(double(j)), 0.3).normalized();
  Matrix<double> X(p1.num_dofs(), 70);  // more columns than a group
  for (Index i = 0; i < X.size(); ++i) X.data()[i] = std::sin(double(i));
  Matrix<double> all = Matrix<double>::Zero(40, 70), parallel = all, one = Matrix<double>::Zero(40, 1);
  evaluate(p, x, X, all);
  EvaluationOptions options;
  options.threads = 0;
  evaluate(p, x, X, parallel, options);
  EXPECT_TRUE(all == parallel);
  evaluate(p, x, X.col(50), one);
  EXPECT_LT((all.col(50) - one).cwiseAbs().maxCoeff(), 1e-14 * one.cwiseAbs().maxCoeff());
}

TEST(BemPotentials, RulesOfTheUser) {
  // degree_rule replaces the rules of the cells that are not close; a richer rule everywhere agrees with it.
  const auto mesh = test::sphere<double>(1, 2);
  const PlainModel<double, 3> model = between<double, 3>(mesh);
  const FunctionSpace<double, 2, 3> p1(mesh, Family::Lagrange, 1);
  const Vector<double> u = test::interpolate(p1, [](const Eigen::Vector3d& x) { return x(0) + x(2); });
  BemQuadrature rich, user;
  rich.degree = rich.near_degree = user.near_degree = 12;
  int calls = 0;
  user.degree_rule = [&calls](double distance, double point, double cell) {
    ++calls;
    EXPECT_GE(distance, cell / 2);
    EXPECT_EQ(point, 0);
    return 12;
  };
  const PointMatrix<double, 3> x = Eigen::Vector3d(0.3, 0.4, 0.6);
  Matrix<double> a = Matrix<double>::Zero(1, 1), b = a;
  auto p = potential<double>(model, {{&p1}}, 1, rich), q = potential<double>(model, {{&p1}}, 1, user);
  p.add(0, Operator::value, Side::inside, laplace());
  q.add(0, Operator::value, Side::inside, laplace());
  evaluate(p, x, u, a);
  evaluate(q, x, u, b);
  EXPECT_GT(calls, 0);
  EXPECT_NEAR(a(0), b(0), 1e-13);
}

TEST(BemPotentials, Errors) {
  const auto mesh = test::sphere<double>(0, 1), other = test::sphere<double>(0, 1);
  const PlainModel<double, 3> model({Medium<double>::other(0), Medium<double>::rigid(1)}, {{&mesh, 0, 1}});
  const FunctionSpace<double, 2, 3> p1(mesh, Family::Lagrange, 1), elsewhere(other, Family::Lagrange, 1);
  EXPECT_THROW(potential<double>(model, {{&p1}}, 0), std::invalid_argument);
  EXPECT_THROW(potential<double>(model, {{&elsewhere}}, 1), std::invalid_argument);
  auto p = potential<double>(model, {{&p1}}, 2);
  EXPECT_THROW(p.add(1, Operator::value, Side::inside, laplace()), std::invalid_argument);
  EXPECT_THROW(p.add(0, Operator::div, Side::inside, laplace()), std::invalid_argument);
  EXPECT_THROW(p.add(0, Operator::value, Side::outside, laplace()), std::invalid_argument);  // no field there
  EXPECT_THROW(p.add(0, Operator::value, Side::inside, laplace(KernelPart::gradient_x)), std::invalid_argument);
  EXPECT_THROW(p.add(0, Operator::value, Side::inside, laplace(), 1.0, Product::dot, 2), std::invalid_argument);
  EXPECT_TRUE(p.terms().empty());
  p.add(0, Operator::value, Side::both, laplace(), 1.0, Product::dot, 1);
  EXPECT_EQ(p.terms().size(), 1u);  // the rigid side adds nothing
  const PointMatrix<double, 3> x = Eigen::Vector3d(2, 0, 0);
  const Matrix<double> u = Matrix<double>::Ones(p1.num_dofs(), 1);
  Matrix<double> v = Matrix<double>::Zero(2, 1), wrong = Matrix<double>::Zero(1, 1);
  EXPECT_THROW(evaluate(p, x, u, wrong), std::invalid_argument);
  EXPECT_THROW(evaluate(p, x, Matrix<double>::Ones(2, 1), v), std::invalid_argument);
  evaluate(p, x, u, v);
  EXPECT_EQ(v(0), 0);
  EXPECT_GT(v(1), 0);
  // There is no normal at a point: a kernel that reads it does not pass unseen.
  auto q = potential<double>(model, {{&p1}}, 1);
  q.add(0, Operator::value, Side::inside, laplace(KernelPart::normal_x));
  Matrix<double> nan = Matrix<double>::Zero(1, 1);
  evaluate(q, x, u, nan);
  EXPECT_TRUE(std::isnan(nan(0)));
}

// --- the medium of a point ---

PointMatrix<double, 3> along_x(const std::vector<double>& x) {
  PointMatrix<double, 3> points = PointMatrix<double, 3>::Zero(3, Index(x.size()));
  for (std::size_t k = 0; k < x.size(); ++k) points(0, Index(k)) = x[k];
  return points;
}

std::vector<Medium<double>> names(int count) {
  std::vector<Medium<double>> media;
  for (int i = 0; i < count; ++i) media.push_back(Medium<double>::other(i));
  return media;
}

Mesh<double, 2, 3> ball(double radius, double x = 0, int level = 0) {
  auto mesh = test::sphere<double>(level, 3, radius);
  mesh.translate({x, 0, 0});
  return mesh;
}

using Places = std::vector<int>;

TEST(BemLocate, NestedAndDisjoint) {
  // 0 around; 1 in a shell of radius 3 with the core 2 of radius 1; 3 in a small ball of the shell; 4 beside.
  const auto outer = ball(3), core = ball(1), small = ball(0.4, 2), beside = ball(1, 6);
  const PlainModel<double, 3> model(names(5), {{&small, 3, 1}, {&outer, 1, 0}, {&beside, 4, 0}, {&core, 2, 1}});
  const auto x = along_x({0, 0.9, 1.2, 2, 2.39, 2.6, 2.9999, 3.0001, 4.5, 6.5, 100, -2, -3.01});
  EXPECT_EQ(locate_media(model, x), (Places{2, 2, 1, 3, 3, 1, 1, 0, 0, 4, 0, 1, 0}));
  EvaluationOptions options;
  options.threads = 0;
  EXPECT_EQ(locate_media(model, x, options), locate_media(model, x));
}

TEST(BemLocate, NormalsIntoTheSurface) {
  // The normals of a closed interface may point into it: the outside medium is then the enclosed one.
  auto room = ball(2);
  room.reverse_orientation();
  const auto core = ball(0.5);
  const PlainModel<double, 3> model(names(3), {{&room, 0, 1}, {&core, 2, 1}});  // 0 around the room, 1 in it
  EXPECT_EQ(locate_media(model, along_x({0, 1, 3})), (Places{2, 1, 0}));
}

TEST(BemLocate, PartsOfOneInterface) {
  // One mesh for two balls; one mesh for the two surfaces of a shell, whose normals all point out of it, with the same
  // medium in its cavity and around it; and inclusions both in the cavity and around the shell.
  const auto two = [](const Mesh<double, 2, 3>& a, const Mesh<double, 2, 3>& b) {
    PointMatrix<double, 3> nodes(3, a.nodes().cols() + b.nodes().cols());
    nodes << a.nodes(), b.nodes();
    Mesh<double, 2, 3> mesh(nodes);
    for (const Mesh<double, 2, 3>* part : {&a, &b}) {
      IndexMatrix cells(part->cell_nodes(0).size(), part->num_cells());
      for (Index c = 0; c < part->num_cells(); ++c)
        for (Index k = 0; k < cells.rows(); ++k)
          cells(k, c) = part->cell_nodes(c)[k] + (part == &b ? a.nodes().cols() : 0);
      mesh.add_cells(ElementKey{Family::Lagrange, Shape::triangle, 3, {}}, cells);
    }
    return mesh;
  };
  auto cavity = ball(2);
  cavity.reverse_orientation();
  const auto shell = two(ball(3), cavity), inclusions = two(ball(0.5, 5), ball(0.5, 1));
  const PlainModel<double, 3> model(names(3), {{&shell, 1, 0}, {&inclusions, 2, 0}});
  const auto x = along_x({0, 1, 1.9, 2.5, 3.5, 5, 7});
  EXPECT_EQ(locate_media(model, x), (Places{0, 2, 0, 1, 0, 2, 0}));
  // The same shell as two interfaces: now they separate the two parts of the inclusions from each other.
  const auto outer = ball(3), inner = ball(2);
  const PlainModel<double, 3> split(names(3), {{&inclusions, 2, 0}, {&outer, 1, 0}, {&inner, 0, 1}});
  EXPECT_EQ(locate_media(split, x), (Places{0, 2, 0, 1, 0, 2, 0}));
}

TEST(BemLocate, TorusAndScreens) {
  // The hole of a torus is around it; an open screen separates nothing; a model with screens only has one medium.
  const int n = 8, m = 6;
  PointMatrix<double, 3> nodes(3, n * m);
  IndexMatrix cells(4, n * m);
  const auto node = [&](int i, int j) { return (i % n) * m + j % m; };
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < m; ++j) {
      const double u = 2 * test::pi * i / n, v = 2 * test::pi * j / m, r = 1 + 0.4 * std::cos(v);
      nodes.col(node(i, j)) << r * std::cos(u), r * std::sin(u), 0.4 * std::sin(v);
      cells.col(node(i, j)) << node(i, j), node(i + 1, j), node(i + 1, j + 1), node(i, j + 1);
    }
  Mesh<double, 2, 3> torus(nodes);
  torus.add_cells(ElementKey{Family::Lagrange, Shape::quadrangle, 1, {}}, cells);
  auto screen = test::disk<double>(1);
  screen.translate({0, 0, 1});
  const PlainModel<double, 3> model({Medium<double>::other(0), Medium<double>::other(1), Medium<double>::rigid(2)},
                                    {{&screen, 2, 0}, {&torus, 1, 0}});
  EXPECT_EQ(locate_media(model, along_x({0, 1, 2})), (Places{0, 1, 0}));
  PointMatrix<double, 3> around = along_x({0.1, 0.1, 0.1});
  around.row(2) << 0.99, 1, 1.01;
  EXPECT_EQ(locate_media(model, around), (Places{0, -1, 0}));
  const PlainModel<double, 3> alone({Medium<double>::other(5), Medium<double>::rigid(2)}, {{&screen, 5, 2}});
  EXPECT_EQ(locate_media(alone, around), (Places{5, -1, 5}));
}

TEST(BemLocate, OnAndNextToTheInterface) {
  const auto mesh = test::sphere<double>(1, 3);
  const PlainModel<double, 3> model(names(2), {{&mesh, 1, 0}});
  for (const double s : {0.0, 0.2}) {  // at a vertex, in a cell
    const auto [x, n] = mesh.normals(3, PointMatrix<double, 2>::Constant(2, 1, s));
    for (const double distance : {1e-2, 1e-5, 1e-7}) {
      PointMatrix<double, 3> points(3, 3);
      points << x - distance * n, x, x + distance * n;
      EXPECT_EQ(locate_media(model, points), (Places{1, -1, 0})) << s << " " << distance;
    }
  }
  const auto in_float = test::sphere<float>(1, 3);
  const PlainModel<float, 3> single({Medium<float>::other(0), Medium<float>::other(1)}, {{&in_float, 1, 0}});
  const auto [x, n] = in_float.normals(3, PointMatrix<float, 2>::Constant(2, 1, 0.2f));
  PointMatrix<float, 3> points(3, 3);
  points << x - 1e-2f * n, x, x + 1e-2f * n;
  EXPECT_EQ(locate_media(single, points), (Places{1, -1, 0}));
}

TEST(BemLocate, TwoDimensions) {
  const auto outer = test::circle<double>(8, 3, 2), inner = test::circle<double>(6, 2, 1);
  const PlainModel<double, 2> model({Medium<double>::other(0), Medium<double>::other(1), Medium<double>::other(2)},
                                    {{&inner, 2, 1}, {&outer, 1, 0}});
  PointMatrix<double, 2> x(2, 5);
  x << 0, 0.5, 1.5, 2.5, -1, 0, 0.5, 0, 1, 1.2;
  EXPECT_EQ(locate_media(model, x), (Places{2, 2, 1, 0, 1}));
}

TEST(BemLocate, Errors) {
  // Two balls that overlap do not agree on the medium where they do.
  const auto a = ball(1), b = ball(1, -1.2);
  const PlainModel<double, 3> crossing(names(3), {{&a, 1, 0}, {&b, 2, 0}});
  EXPECT_EQ(locate_media(crossing, along_x({0.5, 2})), (Places{1, 0}));
  EXPECT_THROW(locate_media(crossing, along_x({-0.6})), std::invalid_argument);
  const PlainModel<double, 3> empty(names(1), {});
  EXPECT_THROW(locate_media(empty, along_x({0})), std::invalid_argument);
}

}  // namespace
}  // namespace fe
