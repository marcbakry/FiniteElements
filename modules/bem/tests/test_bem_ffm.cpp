// Tests of the evaluation of the potentials by the Fast Free Memory method (FE_USE_FFM), against the dense sums: every
// kernel that it knows, in space and in the plane, at points far from the interface, next to it, on it, and on the
// points of the rules; fields and products of every kind, with several right sides and interfaces; the kernels, the
// rules and the waves that stay dense; float; the media of points and the fields of the formulations; the options. In a
// framework built without the method, only its error is tested. The tree of the cells, which every evaluation uses, is
// tested against a loop over the cells.

#include <gtest/gtest.h>

#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

#include "bem_test_helpers.hpp"
#include "fe/bem/acoustic_formulation.hpp"
#include "fe/bem/maxwell_formulation.hpp"
#include "fe/bem/potential.hpp"

namespace fe {
namespace {

using C = std::complex<double>;
using test::pi;

#define FE_NEEDS_FFM() \
  if (!detail::ffm_available()) GTEST_SKIP() << "the framework was built without FE_USE_FFM"

EvaluationOptions dense() {
  EvaluationOptions o;
  o.threads = 0;
  return o;
}
EvaluationOptions fast(double tolerance = 1e-6) {
  EvaluationOptions o = dense();
  o.method = Evaluation::ffm;
  o.tolerance = tolerance;
  return o;
}

/// Two media of wavenumber k, 1 in front of the normals of the mesh.
template <class T, int D>
BemModel<T, D> between(const Mesh<T, D - 1, D>& mesh, std::complex<T> k) {
  using S = std::complex<T>;
  const S c = T(2 * pi) / k;
  return BemModel<T, D>({Medium<S>::acoustic(0, 1, c, S(1)), Medium<S>::acoustic(1, 1, c, S(1))}, {{&mesh, 1, 0}});
}

/// Points all around a mesh of size about 1, then points of the rule of degree 4 of its cells (the default one for
/// functions of degree 0 or 1), where the sources of the sums are, and points at small distances from them.
template <class T, int D>
PointMatrix<T, D> points_around(const Mesh<T, D - 1, D>& mesh, Index n) {
  PointMatrix<T, D> x = T(1.7) * PointMatrix<T, D>::Random(D, n);
  const double distances[] = {0, 1e-9, -1e-7, 1e-5, -1e-3, 0.02};
  for (Index j = 0; j < n / 4; ++j) {
    const Index c = (7 * j) % mesh.num_cells();
    const auto& rule = quadrature<T, D - 1>(mesh.cell_shape(c), 4);
    const auto [at, normal] = mesh.normals(c, PointMatrix<T, D - 1>(rule.points().col(j % rule.size())));
    x.col(j) = at.col(0) + T(distances[j % 6]) * normal.col(0);
  }
  return x;
}

/// Compares the two methods for the columns of X, relative to the largest value of each column, and checks that the
/// fast sums were used or not: they never give the same bits.
template <class S, class Model>
void compare(const std::string& name, const Potential<S, Model>& p,
             const PointMatrix<typename Model::Real, Model::space_dim>& x, const Matrix<S>& X, bool uses_ffm,
             double tolerance = 1e-6, double margin = 1) {
  Matrix<S> reference = Matrix<S>::Zero(p.components() * x.cols(), X.cols()), v = reference;
  evaluate(p, x, X, reference, dense());
  evaluate(p, x, X, v, fast(tolerance));
  ASSERT_TRUE(reference.allFinite() && v.allFinite()) << name;
  double worst = 0;
  for (Index r = 0; r < X.cols(); ++r)
    worst =
        std::max(worst, double((v - reference).col(r).cwiseAbs().maxCoeff() / reference.col(r).cwiseAbs().maxCoeff()));
  std::printf("%-58s tolerance %.0e, difference %.1e\n", name.c_str(), tolerance, worst);
  EXPECT_EQ(worst > 0, uses_ffm) << name;
  EXPECT_LT(worst, margin * tolerance) << name;
}

// --- the tree of the cells ---

template <class T, int D>
void check_tree(const Mesh<T, D - 1, D>& mesh) {
  const detail::CellTree<T, D> tree(detail::cell_balls(mesh));
  const PointMatrix<T, D> x = points_around(mesh, 200);
  Index found = 0;
  for (const T reach : {T(0), T(0.5), T(3), std::numeric_limits<T>::infinity()})
    for (Index j = 0; j < x.cols(); ++j) {
      const std::vector<detail::CellDistance<T>> cells = tree.within(x.col(j), reach);
      std::size_t next = 0;
      for (Index c = 0; c < mesh.num_cells(); ++c) {
        const T d = (tree.balls().centre.col(c) - x.col(j)).norm() - tree.balls().radius(c);
        if (!(d < reach * tree.balls().diameter(c))) continue;
        ASSERT_LT(next, cells.size());
        EXPECT_EQ(cells[next].cell, c);
        EXPECT_EQ(cells[next].distance, d);
        ++next;
      }
      EXPECT_EQ(next, cells.size());
      found += Index(next);
    }
  EXPECT_GT(found, 200 * mesh.num_cells());
}

TEST(BemCellTree, FindsTheCellsOfALoop) {
  check_tree<double, 3>(test::sphere<double>(2, 2));
  check_tree<double, 3>(test::quadrangle_cube<double>(2, 3, true));
  check_tree<float, 3>(test::unit_square<float>(5));
  check_tree<double, 2>(test::circle<double>(40, 3));
  check_tree<double, 2>(test::unit_segment<double>(3));  // a single leaf
}

// --- without the method ---

TEST(BemFfm, NotInTheBuild) {
  if (detail::ffm_available()) GTEST_SKIP() << "the framework was built with FE_USE_FFM";
  const auto mesh = test::sphere<double>(1, 1);
  const FunctionSpace<double, 2, 3> space(mesh, Family::Lagrange, 1);
  const auto model = between<double, 3>(mesh, 2);
  auto p = potential<C>(model, {{&space}}, 1);
  p.add(0, Operator::value, Side::outside, helmholtz());
  const PointMatrix<double, 3> x = PointMatrix<double, 3>::Constant(3, 1, 2);
  const Matrix<C> X = Matrix<C>::Ones(space.num_dofs(), 1);
  Matrix<C> v = Matrix<C>::Zero(1, 1);
  try {
    evaluate(p, x, X, v, fast());
    FAIL();
  } catch (const std::invalid_argument& e) {
    EXPECT_NE(std::string(e.what()).find("FE_USE_FFM"), std::string::npos) << e.what();
  }
  EXPECT_EQ(v, Matrix<C>::Zero(1, 1));
  EXPECT_THROW(locate_media(model, x, fast()), std::invalid_argument);
}

// --- each kernel ---

TEST(BemFfm, KernelsInSpace) {
  FE_NEEDS_FFM();
  const auto check = [](const std::string& where, const Mesh<double, 2, 3>& mesh, int order) {
    const FunctionSpace<double, 2, 3> space(mesh, Family::Lagrange, order);
    const PointMatrix<double, 3> x = points_around(mesh, 700);
    const Matrix<C> X = Matrix<C>::Random(space.num_dofs(), 2) + Matrix<C>::Ones(space.num_dofs(), 2);
    const BemModel<double, 3> waves = between<double, 3>(mesh, 3), lossy = between<double, 3>(mesh, C(2, 1));
    const BemModel<double, 3, Medium<double>> screened({Medium<double>::screened(0, 2), Medium<double>::screened(1, 2)},
                                                       {{&mesh, 1, 0}});
    for (const KernelPart part : {KernelPart::value, KernelPart::normal_y, KernelPart::gradient_x}) {
      const int components = part == KernelPart::gradient_x ? 3 : 1;
      const std::string name = where + ", part " + std::to_string(int(part)) + ", ";
      const auto run = [&](const std::string& what, const auto& model, const auto& kernel) {
        auto p = potential<C>(model, {{&space}}, components);
        p.add(0, Operator::value, Side::outside, kernel);  // the normals of the mesh, then the opposite ones
        compare<C>(name + what, p, x, X, true);
        auto q = potential<C>(model, {{&space}}, components);
        q.add(0, Operator::value, Side::both, kernel, C(0.5, 1));
        if (part != KernelPart::normal_y) compare<C>(name + what + ", both sides", q, x, X, true);
      };
      run("Laplace", waves, laplace(part));
      run("Helmholtz", waves, helmholtz(part));
      run("Helmholtz with losses", lossy, helmholtz(part));
      auto p = potential<double>(screened, {{&space}}, components);
      p.add(0, Operator::value, Side::inside, modified_helmholtz(part));
      compare<double>(name + "modified Helmholtz, real", p, x, X.real(), true);
    }
  };
  check("sphere of 128 triangles", test::sphere<double>(2, 2), 1);
  check("sphere of 24 quadrangles of order 4", test::quadrangle_cube<double>(2, 4, true), 2);
}

TEST(BemFfm, KernelsInThePlane) {
  FE_NEEDS_FFM();
  const auto check = [](const std::string& where, const Mesh<double, 1, 2>& mesh, int order) {
    const FunctionSpace<double, 1, 2> space(mesh, Family::Lagrange, order);
    const PointMatrix<double, 2> x = points_around(mesh, 700);
    const Matrix<C> X = Matrix<C>::Random(space.num_dofs(), 2) + Matrix<C>::Ones(space.num_dofs(), 2);
    const BemModel<double, 2> waves = between<double, 2>(mesh, 3), lossy = between<double, 2>(mesh, C(2, 1));
    const BemModel<double, 2, Medium<double>> screened({Medium<double>::screened(0, 2), Medium<double>::screened(1, 2)},
                                                       {{&mesh, 1, 0}});
    for (const KernelPart part : {KernelPart::value, KernelPart::normal_y, KernelPart::gradient_x}) {
      const int components = part == KernelPart::gradient_x ? 2 : 1;
      const std::string name = where + ", part " + std::to_string(int(part)) + ", ";
      const auto run = [&](const std::string& what, const auto& model, const auto& kernel) {
        auto p = potential<C>(model, {{&space}}, components);
        p.add(0, Operator::value, Side::outside, kernel);
        compare<C>(name + what, p, x, X, true);
      };
      run("Laplace", waves, laplace(part));
      run("Helmholtz", waves, helmholtz(part));
      run("Helmholtz with losses", lossy, helmholtz(part));
      auto p = potential<double>(screened, {{&space}}, components);
      p.add(0, Operator::value, Side::inside, modified_helmholtz(part));
      compare<double>(name + "modified Helmholtz, real", p, x, X.real(), true);
    }
  };
  check("circle of 60 lines", test::circle<double>(60, 2), 1);
  check("circle of 8 lines of order 4", test::circle<double>(8, 4), 2);
}

TEST(BemFfm, Tolerance) {
  FE_NEEDS_FFM();
  // Many wavelengths, where openffm goes through plane waves; then a mesh of 10^-6, in metres for instance.
  const auto mesh = test::sphere<double>(4, 2);
  const FunctionSpace<double, 2, 3> space(mesh, Family::Lagrange, 1);
  const PointMatrix<double, 3> x = points_around(mesh, 3000);
  const Matrix<C> X = Matrix<C>::Random(space.num_dofs(), 1);
  const BemModel<double, 3> model = between<double, 3>(mesh, 25);
  auto p = potential<C>(model, {{&space}}, 1);
  p.add(0, Operator::value, Side::outside, helmholtz(KernelPart::normal_y));
  for (const double tolerance : {1e-3, 1e-4}) compare<C>("sphere of 4 wavelengths in radius", p, x, X, true, tolerance);
  compare<C>("sphere of 4 wavelengths in radius", p, x, X, false, 9e-5);

  // Meshes of any size, in space and in the plane.
  for (const double size : {1e-6, 1e5}) {
    const std::string name = size < 1 ? "sphere and circle of radius 1e-6, " : "sphere and circle of radius 1e5, ";
    const auto ball = test::sphere<double>(2, 2, size);
    const auto circle = test::circle<double>(50, 2, size);
    const FunctionSpace<double, 2, 3> on_ball(ball, Family::Lagrange, 1);
    const FunctionSpace<double, 1, 2> on_circle(circle, Family::Lagrange, 1);
    const PointMatrix<double, 3> y = size * points_around(test::sphere<double>(2, 2), 700);
    const PointMatrix<double, 2> z = size * points_around(test::circle<double>(50, 2), 700);
    const BemModel<double, 3> space_model = between<double, 3>(ball, 3 / size);
    const BemModel<double, 2> plane_model = between<double, 2>(circle, 3 / size);
    const Matrix<C> U = Matrix<C>::Random(on_ball.num_dofs(), 1), V = Matrix<C>::Random(on_circle.num_dofs(), 1);
    for (const KernelPart part : {KernelPart::value, KernelPart::gradient_x}) {
      auto a = potential<C>(space_model, {{&on_ball}}, part == KernelPart::value ? 1 : 3);
      a.add(0, Operator::value, Side::outside, helmholtz(part));
      compare<C>(name + "part " + std::to_string(int(part)), a, y, U, true);
      auto b = potential<C>(plane_model, {{&on_circle}}, part == KernelPart::value ? 1 : 2);
      b.add(0, Operator::value, Side::outside, laplace(part));
      compare<C>(name + "part " + std::to_string(int(part)), b, z, V, true);
    }
  }
}

// --- fields, products, interfaces ---

TEST(BemFfm, CurrentsOnTwoInterfaces) {
  FE_NEEDS_FFM();
  // E and H of two currents, with a div, a cross product and a basis, on two interfaces of different meshes, for more
  // right sides than one group takes.
  const auto outer = test::quadrangle_cube<double>(2, 3, true), core = test::sphere<double>(1, 2, 0.4);
  const FunctionSpace<double, 2, 3> rt(outer, Family::RT, 0), rt_core(core, Family::RT, 1);
  const auto medium = [](int id, double k) { return Medium<C>::acoustic(id, 1, 2 * pi / k, 1); };
  const BemModel<double, 3> model({medium(0, 2), medium(1, 4), medium(2, 3)}, {{&core, 0, 1}, {&outer, 1, 2}});
  auto p = potential<C>(model, {{&rt_core}, {&rt}}, 6);
  const auto g = helmholtz(KernelPart::gradient_x);
  for (const int field : {0, 1})
    p.add(field, Operator::value, Side::both, helmholtz(), C(0, 2), Product::dot, 0)
        .add(field, Operator::div, Side::both, g, C(0, 0.5), Product::dot, 0)
        .add(field, Operator::value, Side::both, g, C(-1), Product::cross, 3);
  const Index n = rt.num_dofs() + rt_core.num_dofs();
  compare<C>("currents on two spheres, 12 right sides", p, points_around(outer, 600),
             Matrix<C>(Matrix<C>::Random(n, 12)), true, 1e-5);
}

/// A kernel of the user: exp(-|d|^2) / |d|, which no fast sum knows.
struct Bell {
  using Scalar = double;
  int rows() const { return 1; }
  int cols() const { return 1; }
  KernelInfo<double> info() const { return {Singularity::weak, 0, false}; }
  void operator()(const KernelPoints<double, 3>& p, MatrixOut<double> v) const {
    for (Index j = 0; j < p.d.cols(); ++j) v(0, j) = std::exp(-p.d.col(j).squaredNorm()) / p.d.col(j).norm();
  }
};

TEST(BemFfm, WhatStaysDense) {
  FE_NEEDS_FFM();
  const auto mesh = test::sphere<double>(2, 2);
  const FunctionSpace<double, 2, 3> space(mesh, Family::Lagrange, 1);
  const PointMatrix<double, 3> x = points_around(mesh, 300);
  const Matrix<C> X = Matrix<C>::Random(space.num_dofs(), 1);
  const auto run = [&](const std::string& name, C k, const BemQuadrature& rules, bool uses_ffm, auto&& add) {
    const BemModel<double, 3> model = between<double, 3>(mesh, k);
    auto p = potential<C>(model, {{&space}}, 1, rules);
    add(p);
    compare<C>(name, p, x, X, uses_ffm);
  };
  const auto bell = [](auto& p) { p.add(0, Operator::value, Side::outside, Bell()); };
  const auto wave = [](auto& p) { p.add(0, Operator::value, Side::outside, helmholtz()); };
  run("kernel of the user", 3, {}, false, bell);
  run("kernel of the user and Helmholtz", 3, {}, true, [&](auto& p) { bell(p), wave(p); });
  run("40 wavelengths with losses", C(130, 0.1), {}, false, wave);
  run("strong losses", C(15, 30), {}, false, wave);
  run("3 wavelengths with losses", C(5, 0.5), {}, true, wave);
  BemQuadrature rules;
  rules.degree_rule = [](double distance, double, double h) { return distance < h ? 10 : 5; };
  run("rule of the user", 3, rules, false, wave);
}

TEST(BemFfm, Float) {
  FE_NEEDS_FFM();
  // The sums are in double: the difference is the rounding errors of the dense ones. Points of the rules that went
  // through other roundings are at about 1e-7 of them.
  using S = std::complex<float>;
  const auto mesh = test::sphere<float>(2, 3);
  const FunctionSpace<float, 2, 3> space(mesh, Family::Lagrange, 1);
  const BemModel<float, 3> model = between<float, 3>(mesh, S(3));
  const Matrix<S> X = Matrix<S>::Random(space.num_dofs(), 2);
  for (const KernelPart part : {KernelPart::value, KernelPart::normal_y, KernelPart::gradient_x}) {
    auto p = potential<S>(model, {{&space}}, part == KernelPart::gradient_x ? 3 : 1);
    p.add(0, Operator::value, Side::outside, helmholtz(part));
    compare<S>("float, part " + std::to_string(int(part)), p, points_around(mesh, 700), X, true, 1e-5, 2);
  }
}

TEST(BemFfm, FewPointsAndThreads) {
  FE_NEEDS_FFM();
  const auto mesh = test::sphere<double>(3, 2);
  const FunctionSpace<double, 2, 3> space(mesh, Family::Lagrange, 1);
  const BemModel<double, 3> model = between<double, 3>(mesh, 3);
  auto p = potential<C>(model, {{&space}}, 1);
  p.add(0, Operator::value, Side::outside, helmholtz(KernelPart::normal_y));
  const Matrix<C> X = Matrix<C>::Random(space.num_dofs(), 1);
  compare<C>("one point", p, PointMatrix<double, 3>::Constant(3, 1, 0.9), X, true);
  compare<C>("40 times the same point", p, PointMatrix<double, 3>::Constant(3, 40, 0.9), X, true);
  compare<C>("one point far away", p, PointMatrix<double, 3>::Constant(3, 1, 300), X, true);
  Matrix<C> none = Matrix<C>::Zero(5, 0);
  EXPECT_NO_THROW(evaluate(p, PointMatrix<double, 3>(3, 5), Matrix<C>(space.num_dofs(), 0), none, fast()));
  // Any number of threads; the values add up into what is there.
  const PointMatrix<double, 3> x = points_around(mesh, 500);
  Matrix<C> one = Matrix<C>::Zero(500, 1), all = Matrix<C>::Constant(500, 1, C(2, 1));
  EvaluationOptions options = fast();
  options.threads = 1;
  evaluate(p, x, X, one, options);
  evaluate(p, x, X, all, fast());
  EXPECT_LT((all - one - Matrix<C>::Constant(500, 1, C(2, 1))).norm(), 1e-11 * one.norm());
}

TEST(BemFfm, Errors) {
  FE_NEEDS_FFM();
  const auto mesh = test::sphere<double>(1, 1);
  const FunctionSpace<double, 2, 3> space(mesh, Family::Lagrange, 1);
  const BemModel<double, 3> model = between<double, 3>(mesh, 2);
  auto p = potential<C>(model, {{&space}}, 1);
  p.add(0, Operator::value, Side::outside, helmholtz());
  const PointMatrix<double, 3> x = PointMatrix<double, 3>::Constant(3, 1, 2);
  const Matrix<C> X = Matrix<C>::Ones(space.num_dofs(), 1);
  Matrix<C> v = Matrix<C>::Zero(1, 1);
  for (const double tolerance : {0.0, -1e-3, 1.0, std::numeric_limits<double>::quiet_NaN()}) {
    EXPECT_THROW(evaluate(p, x, X, v, fast(tolerance)), std::invalid_argument) << tolerance;
    EXPECT_THROW(locate_media(model, x, fast(tolerance)), std::invalid_argument) << tolerance;
  }
  EvaluationOptions unused = dense();  // the dense sums have no tolerance
  unused.tolerance = 0;
  EXPECT_NO_THROW(evaluate(p, x, X, v, unused));
}

// --- the media and the formulations ---

TEST(BemFfm, Media) {
  FE_NEEDS_FFM();
  const auto outer = test::sphere<double>(3, 2), inner = test::quadrangle_cube<double>(2, 3, true);
  const PointMatrix<double, 3> x = points_around(outer, 2000);
  using M = Medium<C>;
  // A coated sphere, seen at half its size; normals that point into the surface.
  const auto core = test::sphere<double>(2, 2, 0.5);
  const BemModel<double, 3> coated({M::other(4), M::other(5), M::other(6)}, {{&core, 4, 5}, {&outer, 5, 6}});
  const std::vector<int> media = locate_media(coated, x, dense());
  EXPECT_EQ(locate_media(coated, x, fast()), media);
  for (const int medium : {4, 5, 6}) EXPECT_GT(std::count(media.begin(), media.end(), medium), 20) << medium;
  const BemModel<double, 3> inverted({M::other(0), M::other(1)}, {{&inner, 1, 0}});
  EXPECT_EQ(locate_media(inverted, x, fast(0.5)), locate_media(inverted, x, dense()));  // the tolerance is its own
  const auto circle = test::circle<double>(50, 2);
  const BemModel<double, 2> plane({M::other(0), M::other(1)}, {{&circle, 0, 1}});
  const PointMatrix<double, 2> y = points_around(circle, 2000);
  EXPECT_EQ(locate_media(plane, y, fast()), locate_media(plane, y, dense()));
}

template <class Formulation>
Matrix<C> solve(const Formulation& f) {
  Matrix<C> A, B;
  MatrixOptions options;
  options.threads = 0;
  assemble(f.op(), A, options);
  f.right_sides(B);
  return A.partialPivLu().solve(B);
}

TEST(BemFfm, Formulations) {
  FE_NEEDS_FFM();
  using M = Medium<C>;
  const Eigen::Vector3d direction = Eigen::Vector3d(1, 2, 2) / 3;
  const auto check = [](const std::string& name, const Matrix<C>& v, const Matrix<C>& reference) {
    const double difference = (v - reference).cwiseAbs().maxCoeff() / reference.cwiseAbs().maxCoeff();
    std::printf("%s: difference %.1e\n", name.c_str(), difference);
    EXPECT_GT(difference, 0) << name;
    EXPECT_LT(difference, 1e-5) << name;
  };
  {
    const auto mesh = test::sphere<double>(1, 3);
    const BemModel<double, 3> model({M::acoustic(0, 1, 2 * pi / 3, C(2)), M::acoustic(1, 1, 2 * pi / 2, C(1))},
                                    {{&mesh, 0, 1}});
    const AcousticPlaneWave<double, 3> wave(1, 1, direction);
    const AcousticFormulation formulation(model, {&wave});
    const Matrix<C> X = solve(formulation);
    const PointMatrix<double, 3> x = points_around(mesh, 500);
    Matrix<C> p(x.cols(), 1), reference(x.cols(), 1);
    formulation.pressure(X, x, reference, dense());
    formulation.pressure(X, x, p, fast());
    check("pressure", p, reference);
    Matrix<C> far(x.cols(), 1), far_reference(x.cols(), 1);  // the kernels of the far field have no fast sum
    formulation.far_field(X, x, far_reference, dense());
    formulation.far_field(X, x, far, fast());
    EXPECT_EQ(far, far_reference);
  }
  {
    const auto mesh = test::sphere<double>(1, 2);
    const double frequency = 2 * 299792458.0 / (2 * pi);  // a wavenumber of 2 in the vacuum
    const BemModel<double, 3> model({M::electromagnetic(0, frequency, 2.25), M::electromagnetic(1, frequency, 1)},
                                    {{&mesh, 0, 1}});
    const ElectromagneticPlaneWave<double> wave(1, 1, direction, Eigen::Vector3d(2, -2, 1).cast<C>());
    const MaxwellFormulation formulation(model, {&wave});
    const Matrix<C> X = solve(formulation);
    const PointMatrix<double, 3> x = points_around(mesh, 400);
    Matrix<C> E(3 * x.cols(), 1), H = E, E_reference = E, H_reference = E;
    formulation.fields(X, x, E_reference, H_reference, dense());
    formulation.fields(X, x, E, H, fast());
    check("electric field", E, E_reference);
    check("magnetic field", H, H_reference);
  }
}

}  // namespace
}  // namespace fe
