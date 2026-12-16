// Tests of the acoustic formulation: the traces on spheres and cylinders of fluid layers with a fluid, rigid or soft
// core against the exact series, for plane waves and for sources inside, on triangles, quadrangles and lines of order 1
// to 4, most of them with few cells; the resonances that the Burton-Miller equations remove; the frequencies close to
// zero; screens; the medium and the source of a user; float; the errors.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

#include "bem_test_helpers.hpp"
#include "fe/bem/acoustic_formulation.hpp"
#include "fe/bem/assemble.hpp"
#include "layered_acoustics.hpp"

namespace fe {
namespace {

using C = std::complex<double>;
using test::Core;
using test::Fluid;
using test::LayeredBody;

/// The solutions of a formulation, one column per source.
template <class Model>
Matrix<std::complex<typename Model::Real>> solve(const AcousticFormulation<Model>& f) {
  Matrix<std::complex<typename Model::Real>> A, B;
  MatrixOptions options;
  options.threads = 8;
  assemble(f.op(), A, options);
  f.right_sides(B);
  return A.partialPivLu().solve(B);
}

/// The smallest real part of the eigenvalues of the operator of a formulation with one unknown, relative to the
/// identity.
template <class Model>
double least_real_part(const AcousticFormulation<Model>& f) {
  auto identity = boundary_operator<C>(f.op().model(), {f.op().trial(0)});
  identity.add_local(0, Operator::value, 0, Operator::value);
  Matrix<C> A, M;
  assemble(f.op(), A);
  assemble(identity, M);
  return Eigen::ComplexEigenSolver<Eigen::MatrixXcd>(M.partialPivLu().solve(A), false).eigenvalues().real().minCoeff();
}

/// The ratio of the largest and the smallest singular values of the operator.
template <class Model>
double condition(const AcousticFormulation<Model>& f) {
  Matrix<C> A;
  MatrixOptions options;
  options.threads = 8;
  assemble(f.op(), A, options);
  const Eigen::VectorXd s = Eigen::BDCSVD<Eigen::MatrixXcd>(A).singularValues();
  return s(0) / s(s.size() - 1);
}

/// The relative error of unknown j in the L2 norm of its interface, whose exact values are exact(x); and the error of
/// the best approximation of exact(x) in the same space, if asked for.
template <class Model, class F>
double error(const AcousticFormulation<Model>& f, int j, const Vector<std::complex<typename Model::Real>>& x, F&& exact,
             double* best = nullptr) {
  using T = typename Model::Real;
  constexpr int D = Model::space_dim;
  const auto& field = f.op().trial(j);
  Vector<std::complex<T>> u = x.segment(f.op().col_offset(j), f.op().col_size(j));
  if (field.basis) u = (*field.basis * u).eval();
  CellValues<T, D - 1, D> v(*field.space);
  double difference = 0, norm = 0;
  const Index n = field.space->num_dofs();
  Matrix<double> mass = Matrix<double>::Zero(n, n);
  Vector<C> load = Vector<C>::Zero(n);
  for (Index c = 0; c < field.space->mesh().num_cells(); ++c) {
    v.reinit(c, quadrature<T, D - 1>(field.space->mesh().cell_shape(c), 12));
    for (int q = 0; q < v.num_points(); ++q) {
      const double w = double(v.weights()(q));
      const C reference = exact(Eigen::Matrix<double, D, 1>(v.points().col(q).template cast<double>()));
      C value = 0;
      for (int i = 0; i < v.size(); ++i) {
        const double b = double(v.bf()[q](i, 0));
        value += C(u(v.dofs()[i])) * b;
        load(v.dofs()[i]) += w * b * reference;
        for (int k = 0; k < v.size(); ++k) mass(v.dofs()[i], v.dofs()[k]) += w * b * double(v.bf()[q](k, 0));
      }
      difference += w * std::norm(value - reference);
      norm += w * std::norm(reference);
    }
  }
  // |g - P g|^2 = |g|^2 - |P g|^2 for the projection P on the space.
  if (best) *best = std::sqrt(std::max(0.0, 1 - load.dot(mass.cast<C>().llt().solve(load)).real() / norm));
  return std::sqrt(difference / norm);
}

/// The errors of the traces of a layered body: meshes[i] is interface i (from the core outwards), of radius radii[i],
/// between the regions i and i + 1. Printed, and at most `factor` times those of the best approximations of the traces
/// in the spaces, plus `geometry`, the error that the cells make on the sphere.
template <int D, class T = double>
void check_layers(const std::string& name, const std::vector<const Mesh<T, D - 1, D>*>& meshes,
                  const std::vector<double>& radii, const std::vector<Fluid>& regions, Core core, double geometry,
                  AcousticOptions options = {}, bool monopole = false, double factor = 1.5) {
  using S = std::complex<T>;
  const double frequency = 1, omega = 2 * test::pi * frequency;
  std::vector<Medium<S>> media;
  for (std::size_t i = 0; i < regions.size(); ++i) {
    if (i == 0 && core != Core::fluid)
      media.push_back(core == Core::rigid ? Medium<S>::rigid(0) : Medium<S>::soft(0));
    else
      media.push_back(Medium<S>::acoustic(int(i), T(frequency), S(omega / regions[i].k), S(T(regions[i].density))));
  }
  std::vector<Interface<T, D>> interfaces;
  for (std::size_t i = 0; i < meshes.size(); ++i) interfaces.push_back({meshes[i], int(i), int(i) + 1});
  const BemModel<T, D> model(media, interfaces);
  const Eigen::Matrix<double, D, 1> direction = Eigen::Vector3d(0.6, 0.8 * 0.6, 0.64).head<D>().normalized();
  const AcousticPlaneWave<T, D> wave(4, int(meshes.size()), direction.template cast<T>());
  const AcousticPointSource<T, D> centre(5, 0, Eigen::Matrix<T, D, 1>::Zero());
  const AcousticSource<T, D>* source = monopole ? static_cast<const AcousticSource<T, D>*>(&centre) : &wave;
  const LayeredBody<D> exact =
      monopole ? LayeredBody<D>(radii, regions) : LayeredBody<D>(radii, regions, core, direction);
  const AcousticFormulation formulation(model, {source}, options);
  const Matrix<S> X = solve(formulation);
  std::printf("%s:", name.c_str());
  for (int j = 0; j < formulation.op().num_trials(); ++j) {
    const auto& field = formulation.op().trial(j);
    const bool pressure = field.space->family() == Family::Lagrange;
    const int i = model.find(field.space->mesh());
    double best = 0;
    const double e = error(
        formulation, j, X.col(0),
        [&](const auto& x) {
          const auto trace = exact.trace(i, x);
          return pressure ? trace.first : trace.second;
        },
        &best);
    std::printf(" %s_%d %.1e (best %.1e)", pressure ? "p" : "dp/dn", i, e, best);
    EXPECT_LT(e, factor * best + geometry) << name << (pressure ? ", p" : ", dp/dn") << " on interface " << i;
  }
  std::printf("\n");
}

AcousticOptions options(int order, bool burton_miller = true) {
  AcousticOptions o;
  o.order = order;
  o.burton_miller = burton_miller;
  return o;
}

/// The same with richer rules, for cells longer than a third of a wavelength: the default ones would dominate the error
/// of functions of order 3 and 4 there.
AcousticOptions fine_rules(AcousticOptions o) {
  o.quadrature.degree += 6;
  o.quadrature.near_degree += 6;
  for (int& n : o.quadrature.singular_order) n += 3;
  return o;
}

TEST(BemAcoustics, Spheres) {
  // One sphere of radius 1 in a fluid with k = 2: rigid, soft, and of another fluid, lossy.
  const auto triangles = test::sphere<double>(2, 2);
  const auto quadrangles = test::quadrangle_cube<double>(2, 3, true);
  const Fluid water{2.0, 1.0}, other{C(3, 0.3), 2.5};
  for (const Core core : {Core::rigid, Core::soft, Core::fluid}) {
    const std::string kind = core == Core::rigid ? "rigid" : core == Core::soft ? "soft" : "fluid";
    check_layers<3>(kind + " sphere, 128 triangles of order 2, P1", {&triangles}, {1}, {other, water}, core, 1e-3);
    check_layers<3>(kind + " sphere, 24 quadrangles of order 3, P3", {&quadrangles}, {1}, {other, water}, core, 1e-3,
                    options(3));
    if (core != Core::fluid)
      check_layers<3>(kind + " sphere, 24 quadrangles of order 3, P3, without Burton-Miller", {&quadrangles}, {1},
                      {other, water}, core, 1e-3, options(3, false));
  }
}

TEST(BemAcoustics, Cylinders) {
  const auto lines = test::circle<double>(32, 2);
  const auto few = test::circle<double>(8, 4);
  const Fluid water{2.0, 1.0}, other{3.0, 2.5};
  for (const Core core : {Core::rigid, Core::soft, Core::fluid}) {
    const std::string kind = core == Core::rigid ? "rigid" : core == Core::soft ? "soft" : "fluid";
    check_layers<2>(kind + " cylinder, 32 lines of order 2, P1", {&lines}, {1}, {other, water}, core, 1e-4);
    check_layers<2>(kind + " cylinder, 8 lines of order 4, P4", {&few}, {1}, {other, water}, core, 1e-4,
                    fine_rules(options(4)));
    if (core != Core::fluid)
      check_layers<2>(kind + " cylinder, 8 lines of order 4, P4, without Burton-Miller", {&few}, {1}, {other, water},
                      core, 1e-4, fine_rules(options(4, false)));
  }
}

TEST(BemAcoustics, Layers) {
  // Two interfaces, whose shared fluid sees them with opposite normals; the fluids have densities far from 1. The core
  // meets the traces p and dp/dn of the outer interface in the same fluid.
  const Fluid inner{2.5, 700}, shell{C(3, 0.2), 2000}, water{1.5, 1000};
  const auto small3 = test::quadrangle_cube<double>(2, 3, true);
  const auto outer = test::sphere<double>(1, 3);
  Mesh<double, 2, 3> core3 = test::quadrangle_cube<double>(1, 4, true);
  core3.scale(0.5);
  const auto outer2 = test::circle<double>(12, 3), core2 = test::circle<double>(8, 4, 0.5);
  for (const Core core : {Core::rigid, Core::soft, Core::fluid}) {
    const std::string kind = core == Core::rigid ? "rigid" : core == Core::soft ? "soft" : "fluid";
    check_layers<3>(kind + " core in a sphere, 6 quadrangles and 32 triangles, P2", {&core3, &outer}, {0.5, 1},
                    {inner, shell, water}, core, 2e-3, options(2));
    check_layers<3>(kind + " core in a sphere, 6 and 24 quadrangles, P3", {&core3, &small3}, {0.5, 1},
                    {inner, shell, water}, core, 2e-3, options(3));
    check_layers<2>(kind + " core in a cylinder, 8 and 12 lines, P3", {&core2, &outer2}, {0.5, 1},
                    {inner, {3, 2000}, water}, core, 2e-4, options(3));
  }
}

TEST(BemAcoustics, SourcesInside) {
  // A monopole at the centre of a fluid sphere or cylinder, alone and in a layer.
  const auto sphere = test::quadrangle_cube<double>(1, 4, true);
  auto outer = test::quadrangle_cube<double>(2, 4, true);
  outer.scale(1.5);
  const auto circle = test::circle<double>(8, 4);
  const Fluid inner{2.5, 3}, shell{1.2, 2}, water{1.5, 1};
  check_layers<3>("monopole in a sphere", {&sphere}, {1}, {inner, water}, Core::fluid, 2e-3, fine_rules(options(3)),
                  true);
  check_layers<3>("monopole in two layers", {&sphere, &outer}, {1, 1.5}, {inner, shell, water}, Core::fluid, 2e-3,
                  fine_rules(options(2)), true);
  check_layers<2>("monopole in a cylinder", {&circle}, {1}, {inner, water}, Core::fluid, 1e-4, fine_rules(options(3)),
                  true);
  // A room: the fluid is inside a rigid sphere. p = G + a j_0, with dp/dr = 0 on the wall.
  const double k = 1.7;
  const BemModel<double, 3> room({Medium<C>::acoustic(0, 1, 2 * test::pi / k, 1), Medium<C>::rigid(1)},
                                 {{&sphere, 0, 1}});
  const AcousticPointSource<double, 3> centre(0, 0, {0, 0, 0});
  const C dg = std::exp(C(0, k)) * (C(0, k) - 1.0) / (4 * test::pi);
  const C exact = std::exp(C(0, k)) / (4 * test::pi) - dg / (std::cos(k) - std::sin(k) / k) * std::sin(k) / k;
  for (const bool burton_miller : {true, false}) {
    const AcousticFormulation f(room, {&centre}, fine_rules(options(3, burton_miller)));
    const double e = error(f, 0, solve(f).col(0), [&](const auto&) { return exact; });
    std::printf("monopole in a rigid sphere: p %.1e\n", e);
    EXPECT_LT(e, 2e-3) << burton_miller;
  }
}

TEST(BemAcoustics, Resonances) {
  // k = pi is the first frequency where a soft cavity of radius 1 resonates: the equations without the combination are
  // singular there, although the exterior problem is not. The wave from a rigid or soft sphere is unaffected.
  const auto mesh = test::quadrangle_cube<double>(2, 3, true);
  const auto run = [&](Core core, double k, bool burton_miller) {
    const BemModel<double, 3> model({Medium<C>::acoustic(1, 1, 2 * test::pi / k, 1),
                                     core == Core::rigid ? Medium<C>::rigid(0) : Medium<C>::soft(0)},
                                    {{&mesh, 0, 1}});
    return condition(AcousticFormulation<BemModel<double, 3>>(model, {}, options(2, burton_miller)));
  };
  for (const Core core : {Core::rigid, Core::soft}) {
    const double resonant = run(core, test::pi, false), away = run(core, 2.6, false);
    const double combined = run(core, test::pi, true), combined_away = run(core, 2.6, true);
    std::printf("%s sphere: condition numbers at k = pi and 2.6: %.0f and %.0f alone, %.0f and %.0f combined\n",
                core == Core::rigid ? "rigid" : "soft", resonant, away, combined, combined_away);
    EXPECT_GT(resonant, 30 * away);
    EXPECT_LT(combined, 1.5 * combined_away);
  }
  // The coupling i / k has the sign that keeps the eigenvalues of the combined operators on the right of the origin,
  // where the iterative solvers converge. With the opposite one, they turn around it.
  for (const auto& body : {Medium<C>::rigid(0), Medium<C>::soft(0)}) {
    const BemModel<double, 3> model({Medium<C>::acoustic(1, 1, 2 * test::pi / 2.6, 1), body}, {{&mesh, 0, 1}});
    const double least = least_real_part(AcousticFormulation<BemModel<double, 3>>(model, {}, options(2)));
    std::printf("least real part of the eigenvalues: %.2f\n", least);
    EXPECT_GT(least, 0.4);
  }
  const Fluid water{test::pi, 1.0};
  check_layers<3>("rigid sphere at k = pi", {&mesh}, {1}, {water, water}, Core::rigid, 1e-3, options(3));
  check_layers<3>("soft sphere at k = pi", {&mesh}, {1}, {water, water}, Core::soft, 1e-3, options(3));
}

TEST(BemAcoustics, LowFrequency) {
  // Down to the Laplace equation, the combined equations keep their condition number, and p tends to 1 on a rigid
  // sphere in a wave of amplitude 1, and dp/dn to 1 on a soft one, around which p = 1 - 1 / r.
  const auto mesh = test::quadrangle_cube<double>(1, 3, true);
  for (const Core core : {Core::rigid, Core::soft}) {
    double conditions[3];
    const double k[3] = {1, 1e-4, 0};
    for (int i = 0; i < 3; ++i) {
      const auto medium =
          k[i] > 0 ? Medium<C>::acoustic(1, k[i] / (2 * test::pi), 1, 1) : Medium<C>::acoustic(1, 0, 1, 1);
      const BemModel<double, 3> model({medium, core == Core::rigid ? Medium<C>::rigid(0) : Medium<C>::soft(0)},
                                      {{&mesh, 0, 1}});
      const AcousticPlaneWave<double, 3> wave(0, 1, {0, 0, 1});
      const AcousticFormulation f(model, {&wave}, options(2));
      conditions[i] = condition(f);
      if (i > 0) EXPECT_LT(error(f, 0, solve(f).col(0), [](const auto&) { return C(1); }), 1e-3) << i;
    }
    std::printf("condition numbers for k = 1, 1e-4 and 0: %.0f, %.0f, %.0f\n", conditions[0], conditions[1],
                conditions[2]);
    EXPECT_LT(conditions[1], 3 * conditions[0]);
    EXPECT_LT(conditions[2], 3 * conditions[0]);
  }
}

TEST(BemAcoustics, Screens) {
  // The unit disk across a slow plane wave (k = 1e-3), and the segment [-1, 1]. Rigid: the jump of p / (i k) is
  // (4 / pi) sqrt(1 - r^2) in 3D, whose integral is 8 / 3, and 2 sqrt(1 - x^2) in 2D, whose integral is pi. Soft, in
  // 3D: the integral of the jump of dp/dn is the charge of a disk of unit potential, 8. The potential of a flow along z
  // grows from the middle of the front face around the edge to the middle of the back face: p / (i k) is larger for z >
  // 0.
  const double k = 1e-3;
  const auto disk = test::disk<double>(2);
  const auto segment = test::curve_mesh<double>(64, 1, false, [](double t) { return Eigen::Vector2d(1 - 2 * t, 0); });
  const auto integral = [](const auto& f, const Vector<C>& x) {
    const auto& field = f.op().trial(0);
    const Vector<C> u = field.basis ? Vector<C>(*field.basis * x) : x;
    constexpr int D = std::decay_t<decltype(f)>::SpaceDim;
    CellValues<double, D - 1, D> v(*field.space);
    C sum = 0;
    for (Index c = 0; c < field.space->mesh().num_cells(); ++c) {
      v.reinit(c, quadrature<double, D - 1>(field.space->mesh().cell_shape(c), 6));
      for (int q = 0; q < v.num_points(); ++q)
        for (int i = 0; i < v.size(); ++i) sum += u(v.dofs()[i]) * v.weights()(q) * v.bf()[q](i, 0);
    }
    return sum;
  };
  const auto water = Medium<C>::acoustic(0, k / (2 * test::pi), 1, 1);
  const double side = disk.normals(0, quadrature<double, 2>(Shape::triangle, 1)).second(2, 0);  // of the normal along z
  const AcousticPlaneWave<double, 3> wave(0, 0, {0, 0, 1});
  for (const bool screen_inside : {true, false}) {  // the fluid on the side of the normal, or behind it
    const int in = screen_inside ? 1 : 0, out = 1 - in;
    const double sign = (screen_inside ? 1 : -1) * side;
    const BemModel<double, 3> rigid({water, Medium<C>::rigid(1)}, {{&disk, in, out}});
    const AcousticFormulation f(rigid, {&wave}, options(2));
    ASSERT_EQ(f.op().num_trials(), 1);
    ASSERT_NE(f.op().trial(0).basis, nullptr);
    const C jump = integral(f, solve(f).col(0)) / C(0, k);
    std::printf("rigid disk: %.4f, exact %.4f\n", jump.real(), sign * 8 / 3);
    EXPECT_LT(std::abs(jump - sign * 8 / 3), 0.1);
    const BemModel<double, 3> soft({water, Medium<C>::soft(1)}, {{&disk, in, out}});
    const AcousticFormulation g(soft, {&wave}, options(2));
    const C charge = integral(g, solve(g).col(0));
    // dp/dn along the normal of the mesh: p = 1 - the potential of the disk grows away from it on both faces.
    std::printf("soft disk: %.4f, exact %.4f\n", charge.real(), (screen_inside ? 1 : -1) * 8.0);
    EXPECT_LT(std::abs(charge - (screen_inside ? 8.0 : -8.0)), 0.3);
  }
  const BemModel<double, 2> plane({water, Medium<C>::rigid(1)}, {{&segment, 0, 1}});
  const AcousticPlaneWave<double, 2> flow(0, 0, {0, 1});
  const AcousticFormulation h(plane, {&flow});
  const double up = segment.normals(0, quadrature<double, 1>(Shape::line, 1)).second(1, 0);
  EXPECT_LT(std::abs(integral(h, solve(h).col(0)) / C(0, k) + up * test::pi), 3e-2);  // the fluid is behind the normal
}

/// Two monopoles out of phase, along z: the source of the API sample.
class Doublet final : public AcousticSource<double, 3> {
 public:
  Doublet(int id, int medium, const Eigen::Vector3d& x0, double d)
      : AcousticSource<double, 3>(id, medium), x0_(x0), d_(d) {}
  void incident(C k, PointsIn<double, 3> x, MatrixOut<C> values) const override {
    values.setZero();
    for (const double sign : {1.0, -1.0}) {
      const Eigen::Vector3d s = x0_ + sign * d_ / 2 * Eigen::Vector3d::UnitZ();
      for (Index j = 0; j < x.cols(); ++j) {
        const Eigen::Vector3d r = x.col(j) - s;
        const double n = r.norm();
        const C g = std::exp(C(0, 1) * k * n) / (4 * test::pi * n);
        values(0, j) += sign * g;
        values.col(j).tail<3>() += sign * g * (C(0, 1) * k - 1 / n) / n * r.cast<C>();
      }
    }
  }

 private:
  Eigen::Vector3d x0_;
  double d_;
};

/// A fluid of the user: its density depends on the frequency.
struct Foam {
  int number;
  double frequency;
  MediumKind what = MediumKind::acoustic;
  int id() const { return number; }
  bool has_field() const { return what == MediumKind::acoustic; }
  MediumKind kind() const { return what; }
  C wavenumber() const { return C(2, 0.1) * frequency; }
  C density() const { return 1.0 + 0.5 * C(0, 1) / frequency; }
};

TEST(BemAcoustics, SourcesAndMediaOfTheUser) {
  const auto mesh = test::quadrangle_cube<double>(1, 3, true);
  const BemModel<double, 3> model({Medium<C>::acoustic(0, 1, 4, 1), Medium<C>::rigid(1)}, {{&mesh, 1, 0}});
  const AcousticPointSource<double, 3> up(7, 0, {0, 0, 3.1}), down(3, 0, {0, 0, 2.9}, -1);
  const Doublet both(12, 0, {0, 0, 3}, 0.2);
  const AcousticFormulation f(model, {&up, &down, &both});
  EXPECT_EQ(f.column(7), 0);
  EXPECT_EQ(f.column(3), 1);
  EXPECT_EQ(f.column(12), 2);
  EXPECT_THROW(f.column(1), std::invalid_argument);
  Matrix<C> B;
  f.right_sides(B);
  ASSERT_EQ(B.rows(), f.op().rows());
  ASSERT_EQ(B.cols(), 3);
  EXPECT_GT(B.col(2).norm(), 1e-3 * B.col(0).norm());
  EXPECT_LT((B.col(0) + B.col(1) - B.col(2)).norm(), 1e-13 * B.col(0).norm());
  Matrix<C> twice = B;
  f.right_sides(twice);  // a filled one is added into
  EXPECT_LT((twice - 2.0 * B).norm(), 1e-13 * B.norm());
  Matrix<C> wrong(3, 3);
  EXPECT_THROW(f.right_sides(wrong), std::invalid_argument);

  // The user's medium and the built-in one with the same coefficients.
  const double frequency = 0.8;
  const Foam foam{2, frequency};
  const BemModel<double, 3, Foam> own({foam, {1, frequency, MediumKind::soft}}, {{&mesh, 1, 2}});
  const BemModel<double, 3> builtin(
      {Medium<C>::acoustic(2, frequency, 2 * test::pi * frequency / foam.wavenumber(), foam.density()),
       Medium<C>::soft(1)},
      {{&mesh, 1, 2}});
  const AcousticPlaneWave<double, 3> wave(0, 2, {1, 0, 0});
  const Matrix<C> x = solve(AcousticFormulation(own, {&wave})), y = solve(AcousticFormulation(builtin, {&wave}));
  EXPECT_LT((x - y).norm(), 1e-12 * y.norm());
}

TEST(BemAcoustics, SeveralBodies) {
  // Spheres of the same fluid as around them are transparent: p and dp/dn on them are those of the incident wave plus
  // what the other bodies scatter, and the other bodies do not see them.
  const auto mesh = test::quadrangle_cube<double>(1, 3, true);
  auto ghost = test::quadrangle_cube<double>(1, 3, true);
  ghost.translate({2.4, 0.3, 0});
  const auto water = Medium<C>::acoustic(0, 1, 4, 1), same = Medium<C>::acoustic(2, 1, 4, 1);
  const AcousticPlaneWave<double, 3> wave(0, 0, {0.6, 0, 0.8});
  for (const auto& body : {Medium<C>::rigid(1), Medium<C>::soft(1), Medium<C>::acoustic(1, 1, 3, 5)}) {
    const BemModel<double, 3> alone({water, body}, {{&mesh, 1, 0}});
    const BemModel<double, 3> two({water, body, same}, {{&ghost, 2, 0}, {&mesh, 1, 0}});
    const AcousticFormulation f(alone, {&wave}, options(3)), g(two, {&wave}, options(3));
    const Matrix<C> x = solve(f), y = solve(g);
    const double e = (y.bottomRows(x.rows()) - x).norm() / x.norm();
    std::printf("next to a transparent sphere: %.1e\n", e);
    EXPECT_LT(e, 1e-3);
  }
}

TEST(BemAcoustics, SymmetryOfTransmission) {
  // Between fluids, with the same outside medium, the operator is symmetric, as the LDL^T decomposition wants it.
  const auto mesh = test::quadrangle_cube<double>(1, 2, true);
  const BemModel<double, 3> model({Medium<C>::acoustic(0, 1, 4, 1), Medium<C>::acoustic(1, 1, 3, 5)}, {{&mesh, 1, 0}});
  const AcousticFormulation<BemModel<double, 3>> f(model, {}, options(2));
  Matrix<C> A;
  assemble(f.op(), A);
  EXPECT_LT((A - A.transpose()).cwiseAbs().maxCoeff(), 1e-5 * A.cwiseAbs().maxCoeff());
}

TEST(BemAcoustics, Float) {
  const auto mesh = test::quadrangle_cube<float>(1, 3, true);
  const auto circle = test::circle<float>(8, 3);
  const Fluid water{2.0, 1.0}, other{3.0, 2.5};
  check_layers<3, float>("rigid sphere, float", {&mesh}, {1}, {other, water}, Core::rigid, 1e-3, options(2));
  check_layers<3, float>("fluid sphere, float", {&mesh}, {1}, {other, water}, Core::fluid, 1e-3, options(2));
  check_layers<2, float>("soft cylinder, float", {&circle}, {1}, {other, water}, Core::soft, 1e-3, options(3));
}

TEST(BemAcoustics, Errors) {
  const auto mesh = test::sphere<double>(0, 1);
  const auto water = Medium<C>::acoustic(0, 1, 4, 1);
  const BemModel<double, 3> model({water, Medium<C>::rigid(1)}, {{&mesh, 1, 0}});
  const AcousticPlaneWave<double, 3> wave(0, 0, {1, 0, 0}), same_id(0, 0, {0, 1, 0}), in_rigid(1, 1, {1, 0, 0}),
      unknown(2, 9, {1, 0, 0});
  using F = AcousticFormulation<BemModel<double, 3>>;
  const auto message = [](const BemModel<double, 3>& m, std::vector<const AcousticSource<double, 3>*> sources,
                          AcousticOptions o = {}) -> std::string {
    try {
      F(m, std::move(sources), o);
    } catch (const std::invalid_argument& e) {
      return e.what();
    }
    return "";
  };
  EXPECT_EQ(message(model, {&wave}), "");
  EXPECT_NE(message(model, {&wave, &same_id}).find("two sources have the id 0"), std::string::npos);
  EXPECT_NE(message(model, {&in_rigid}).find("no field"), std::string::npos);
  EXPECT_NE(message(model, {&unknown}).find("no medium has the id 9"), std::string::npos);
  EXPECT_NE(message(model, {nullptr}).find("null"), std::string::npos);
  EXPECT_NE(message(model, {}, options(0)).find("order is 0"), std::string::npos);
  const BemModel<double, 3> optics({Medium<C>::electromagnetic(0, 1, 1), Medium<C>::rigid(1)}, {{&mesh, 1, 0}});
  EXPECT_NE(message(optics, {}).find("not acoustic"), std::string::npos);
  const BemModel<double, 3> one_medium({water}, {{&mesh, 0, 0}});
  EXPECT_NE(message(one_medium, {}).find("both sides"), std::string::npos);
  // Two halves of a sphere share their edge; two spheres that touch at a vertex do not share one.
  const auto upper = test::sphere<double>(1, 1, 1, 1), lower = test::sphere<double>(1, 1, 1, -1);
  const BemModel<double, 3> halves({water, Medium<C>::rigid(1)}, {{&upper, 1, 0}, {&lower, 1, 0}});
  EXPECT_NE(message(halves, {}).find("junction"), std::string::npos);
  auto next = test::sphere<double>(0, 1);
  next.translate({2, 0, 0});
  const BemModel<double, 3> touching({water, Medium<C>::rigid(1)}, {{&mesh, 1, 0}, {&next, 1, 0}});
  EXPECT_EQ(message(touching, {}), "");
  // In 2D, a common vertex is a junction.
  const auto circle = test::circle<double>(8, 1);
  auto beside = test::circle<double>(8, 1);
  beside.translate({2, 0});
  const BemModel<double, 2> plane({water, Medium<C>::rigid(1)}, {{&circle, 1, 0}, {&beside, 1, 0}});
  EXPECT_THROW((AcousticFormulation<BemModel<double, 2>>(plane, {})), std::invalid_argument);
}

}  // namespace
}  // namespace fe
