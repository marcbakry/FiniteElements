// Tests of the fields of the formulations, against exact solutions at points in every medium, close to the interfaces
// and on them: the pressure in and around spheres and cylinders of fluid layers with a fluid, rigid or soft core;
// screens; the fields of an electric dipole inside a glass sphere; a conductor; transparent bodies. Their far fields
// against the exact series, the optical theorem and the fields far away. With both kinds of currents, at low frequency
// too; several sources; float; the errors.

#include <gtest/gtest.h>

#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <string>
#include <vector>

#include "bem_test_helpers.hpp"
#include "fe/bem/acoustic_formulation.hpp"
#include "fe/bem/assemble.hpp"
#include "fe/bem/maxwell_formulation.hpp"
#include "layered_acoustics.hpp"
#include "layered_sphere.hpp"

namespace fe {
namespace {

using C = std::complex<double>;
using test::Core;
using test::Fluid;
using test::LayeredBody;

EvaluationOptions parallel() {
  EvaluationOptions o;
  o.threads = 0;
  return o;
}

template <class Formulation>
auto solve(const Formulation& f) {
  using S = typename Formulation::Complex;
  Matrix<S> A, B;
  MatrixOptions options;
  options.threads = 0;
  assemble(f.op(), A, options);
  f.right_sides(B);
  return Matrix<S>(A.partialPivLu().solve(B));
}

/// Directions all around, in no particular position.
template <int D>
std::vector<Eigen::Matrix<double, D, 1>> around() {
  std::vector<Eigen::Matrix<double, D, 1>> e;
  for (int k = 0; k < 5; ++k)
    e.push_back(Eigen::Vector3d(std::cos(1.3 * k + 0.2), std::sin(1.3 * k + 0.2), 0.8 * std::sin(2.1 * k))
                    .head<D>()
                    .normalized());
  return e;
}

/// The errors of the pressure of a layered body, relative to the largest exact value: in every region, next to the
/// interfaces, and on them; and those of the far field.
template <int D, class T = double>
void check_pressure(const std::string& name, const std::vector<const Mesh<T, D - 1, D>*>& meshes,
                    const std::vector<double>& radii, const std::vector<Fluid>& regions, Core core, int order,
                    double bound, bool monopole = false) {
  using S = std::complex<T>;
  std::vector<Medium<S>> media;
  for (std::size_t i = 0; i < regions.size(); ++i) {
    if (i == 0 && core != Core::fluid)
      media.push_back(core == Core::rigid ? Medium<S>::rigid(0) : Medium<S>::soft(0));
    else
      media.push_back(Medium<S>::acoustic(int(i), 1, S(2 * test::pi / regions[i].k), S(T(regions[i].density))));
  }
  std::vector<Interface<T, D>> interfaces;
  for (std::size_t i = 0; i < meshes.size(); ++i) interfaces.push_back({meshes[i], int(i), int(i) + 1});
  const BemModel<T, D> model(media, interfaces);
  const Eigen::Matrix<double, D, 1> direction = Eigen::Vector3d(0.6, 0.48, 0.64).head<D>().normalized();
  const AcousticPlaneWave<T, D> wave(4, int(meshes.size()), direction.template cast<T>());
  const AcousticPointSource<T, D> centre(5, 0, Eigen::Matrix<T, D, 1>::Zero());
  const AcousticSource<T, D>* source = monopole ? static_cast<const AcousticSource<T, D>*>(&centre) : &wave;
  const LayeredBody<D> exact =
      monopole ? LayeredBody<D>(radii, regions) : LayeredBody<D>(radii, regions, core, direction);
  AcousticOptions options;
  options.order = order;
  if (D == 2)
    options.quadrature.degree = 8, options.quadrature.near_degree = 12, options.quadrature.singular_order = {8, 8, 8};
  const AcousticFormulation formulation(model, {source}, options);
  const Matrix<S> X = solve(formulation);
  // The distances to the centre: far, in each region, next to the interfaces; then points on the meshes, and at 1e-5 of
  // them on both sides. The meshes are the spheres up to 1e-5 only: the exact values are those of the exact radius.
  std::vector<double> r = {3 * radii.back(), 1.3 * radii.back(), 0.5 * radii[0]};
  for (const double radius : radii) r.insert(r.end(), {0.97 * radius, 1.03 * radius});
  if (radii.size() > 1) r.push_back((radii[0] + radii[1]) / 2);
  std::vector<Eigen::Matrix<double, D, 1>> x;
  for (const double distance : r)
    for (const auto& e : around<D>()) x.push_back(distance * e);
  const std::size_t off = x.size();
  std::vector<double> sides;  // of the points next to the meshes: the radius of the exact value
  for (std::size_t i = 0; i < meshes.size(); ++i)
    for (const T s : {T(0.35), T(0)})
      for (const double distance : {0.0, 1e-5, -1e-5}) {
        const auto [at, n] =
            meshes[i]->normals(meshes[i]->num_cells() / 3, PointMatrix<T, D - 1>::Constant(D - 1, 1, s));
        x.push_back(at.template cast<double>() + distance * n.template cast<double>());
        sides.push_back(radii[i] * (distance < 0 ? 1 - 1e-9 : 1 + 1e-9));  // on the mesh, the limit from outside
      }
  PointMatrix<T, D> points(D, Index(x.size()));
  for (std::size_t k = 0; k < x.size(); ++k) points.col(Index(k)) = x[k].template cast<T>();
  Matrix<S> p = Matrix<S>::Constant(points.cols(), 1, S(7));  // written, not added into
  formulation.pressure(X, points, p, parallel());
  double largest = 0, error = 0, on = 0;
  for (std::size_t k = 0; k < x.size(); ++k) {
    const C reference =
        exact.pressure(k < off ? x[k] : Eigen::Matrix<double, D, 1>(x[k].normalized() * sides[k - off]));
    largest = std::max(largest, std::abs(reference));
    (k < off ? error : on) = std::max(k < off ? error : on, std::abs(C(p(Index(k))) - reference));
  }
  // The far field, in directions that are not unit vectors.
  PointMatrix<T, D> directions(D, 5);
  Matrix<S> far = Matrix<S>::Constant(5, 1, S(7));
  double far_error = 0, far_largest = 0;
  for (int k = 0; k < 5; ++k) directions.col(k) = (2.5 * around<D>()[std::size_t(k)]).template cast<T>();
  formulation.far_field(X, directions, far, parallel());
  for (int k = 0; k < 5; ++k) {
    const C reference = exact.far_field(around<D>()[std::size_t(k)]);
    far_largest = std::max(far_largest, std::abs(reference));
    far_error = std::max(far_error, std::abs(C(far(k)) - reference));
  }
  std::printf("%s: errors %.1e off the interfaces, %.1e on and next to them, %.1e far away\n", name.c_str(),
              error / largest, on / largest, far_error / far_largest);
  EXPECT_LT(error, bound * largest) << name;
  EXPECT_LT(on, bound * largest) << name;
  EXPECT_LT(far_error, bound * far_largest) << name;
}

TEST(BemFields, PressureOfSpheres) {
  const auto sphere = test::quadrangle_cube<double>(2, 4, true);
  auto core3 = test::quadrangle_cube<double>(1, 4, true);
  core3.scale(0.5);
  const Fluid inner{2.5, 700}, shell{C(3, 0.2), 2000}, water{1.5, 1000};
  for (const Core core : {Core::rigid, Core::soft, Core::fluid}) {
    const std::string kind = core == Core::rigid ? "rigid" : core == Core::soft ? "soft" : "fluid";
    check_pressure<3>(kind + " sphere", {&sphere}, {1}, {inner, water}, core, 3, 3e-3);
    check_pressure<3>(kind + " core in a sphere", {&core3, &sphere}, {0.5, 1}, {inner, shell, water}, core, 3, 8e-3);
  }
  check_pressure<3>("monopole in two layers", {&core3, &sphere}, {0.5, 1}, {inner, {2, 900}, water}, Core::fluid, 3,
                    3e-3, true);
}

TEST(BemFields, PressureOfCylinders) {
  const auto circle = test::circle<double>(10, 4);
  const auto core2 = test::circle<double>(8, 4, 0.5);
  const Fluid inner{2.5, 700}, shell{3, 2000}, water{1.5, 1000};
  for (const Core core : {Core::rigid, Core::soft, Core::fluid}) {
    const std::string kind = core == Core::rigid ? "rigid" : core == Core::soft ? "soft" : "fluid";
    check_pressure<2>(kind + " core in a cylinder", {&core2, &circle}, {0.5, 1}, {inner, shell, water}, core, 4, 1e-3);
  }
  check_pressure<2>("monopole in a cylinder", {&circle}, {1}, {inner, water}, Core::fluid, 4, 1e-4, true);
}

TEST(BemFields, Float) {
  const auto circle = test::circle<float>(10, 3);
  const auto sphere = test::quadrangle_cube<float>(1, 3, true);
  check_pressure<2, float>("soft cylinder, float", {&circle}, {1}, {{2, 1}, {1.5, 1}}, Core::soft, 3, 5e-3);
  check_pressure<3, float>("fluid sphere, float", {&sphere}, {1}, {{1.5, 2}, {1, 1}}, Core::fluid, 2, 3e-2);
}

TEST(BemFields, Screen) {
  // A rigid disk across a slow wave along z: the pressure behind and in front differ by the jump (4 / pi) i k sqrt(1 -
  // r^2), and on the screen, it is that of the side of the fluid that the model gives. Far from the disk, p is the
  // incident wave.
  const double k = 1e-3;
  const auto disk = test::disk<double>(2);
  const double up = disk.normals(0, quadrature<double, 2>(Shape::triangle, 1)).second(2, 0);
  const BemModel<double, 3> model({Medium<C>::acoustic(0, k / (2 * test::pi), 1, 1), Medium<C>::rigid(1)},
                                  {{&disk, 1, 0}});
  const AcousticPlaneWave<double, 3> wave(0, 0, {0, 0, 1});
  AcousticOptions options;
  options.order = 2;
  const AcousticFormulation f(model, {&wave}, options);
  PointMatrix<double, 3> x(3, 4);
  x << 0.2, 0.2, 0.2, 0, 0.1, 0.1, 0.1, 0, 1e-6, -1e-6, 0, 50;
  Matrix<C> p(4, 1);
  f.pressure(solve(f), x, p);
  const double jump = 4 / test::pi * std::sqrt(1 - 0.05) * k;
  std::printf("jump across a disk: %.4f, exact %.4f\n", (p(0) - p(1)).imag() / k, jump / k);
  EXPECT_NEAR((p(0) - p(1)).imag(), jump, 4e-2 * jump);
  EXPECT_NEAR(p(0).imag(), jump / 2, 4e-2 * jump);
  EXPECT_LT(std::abs(p(2) - p(up > 0 ? 0 : 1)), 1e-3 * jump);  // the fluid of the model is in front of the normals
  EXPECT_LT(std::abs(p(3) - std::exp(C(0, 50 * k))), 1e-3 * 50 * k);
}

// --- electromagnetism ---

using Vector3c = Eigen::Vector3cd;
const Eigen::Vector3d ahead(1.0 / 3, 2.0 / 3, 2.0 / 3), along_e(2.0 / 3, 1.0 / 3, -2.0 / 3);
const double eta0 = std::sqrt(constants::vacuum_permeability / constants::vacuum_permittivity);
double frequency(double k) { return k * 299792458.0 / (2 * test::pi); }

MaxwellOptions currents(int order, bool loop_star = false) {
  MaxwellOptions o;
  o.order = order;
  o.loop_star = loop_star;
  return o;
}

/// E and H of a source at points, 3 rows per point each.
std::pair<Vector<C>, Vector<C>> incident(const ElectromagneticSource<double>& s, C k, C eta,
                                         const PointMatrix<double, 3>& x) {
  Matrix<C> v(6, x.cols());
  s.incident(k, eta, x, v);
  return {v.topRows(3).reshaped(), v.bottomRows(3).reshaped()};
}

/// Points at the given distances from the origin, all around.
PointMatrix<double, 3> shells(const std::vector<double>& radii) {
  PointMatrix<double, 3> x(3, Index(5 * radii.size()));
  for (std::size_t i = 0; i < radii.size(); ++i)
    for (std::size_t k = 0; k < 5; ++k) x.col(Index(5 * i + k)) = radii[i] * around<3>()[k];
  return x;
}

TEST(BemFields, DipoleInGlass) {
  // An electric dipole of moment m at the centre of a glass sphere. Outside, the field is that of the same dipole in
  // the vacuum, times d; inside, that of the dipole in glass, plus a regular wave: the difference of an outgoing dipole
  // wave and of an incoming one (k and eta replaced by their opposites), times a / 2 i. a and d by the continuity of
  // the tangential H = grad u ^ m and E, through G' and F = -k^2 G - G' / r at r = 1.
  const double k0 = 1.2;
  const C e(2.5, 0.1), u = 1.3, k1 = k0 * std::sqrt(e * u), eta1 = eta0 * std::sqrt(u / e);
  const auto sphere = test::quadrangle_cube<double>(2, 4, true);
  const BemModel<double, 3> model(
      {Medium<C>::electromagnetic(0, frequency(k0), 1), Medium<C>::electromagnetic(1, frequency(k0), e, u)},
      {{&sphere, 1, 0}});
  const Vector3c m(1, C(0, 2), -1);
  const ElectricDipole<double> dipole(8, 1, {0, 0, 0}, m);
  const auto wave = [](C k) {
    const C g = std::exp(C(0, 1) * k) / (4 * test::pi);
    return std::pair<C, C>{g, g * (C(0, 1) * k - 1.0)};
  };
  const auto f_of = [](C k, const std::pair<C, C>& g) { return -k * k * g.first - g.second; };
  const auto g0 = wave(k0), g1 = wave(k1), in = wave(-k1);
  const std::pair<C, C> regular{g1.first - in.first, g1.second - in.second};
  Eigen::Matrix2cd A;
  A << g0.second, -regular.second, eta0 / k0 * f_of(k0, g0), -eta1 / k1 * f_of(k1, regular);
  const Eigen::Vector2cd c = A.fullPivLu().solve(Eigen::Vector2cd(g1.second, eta1 / k1 * f_of(k1, g1)));

  MaxwellOptions fine = currents(2);
  fine.quadrature.degree = 8, fine.quadrature.near_degree = 12, fine.quadrature.singular_order = {7, 7, 7};
  const MaxwellFormulation f(model, {&dipole}, fine);
  const Matrix<C> X = solve(f);
  const PointMatrix<double, 3> inside = shells({0.4, 0.9, 0.99}), outside = shells({1.01, 1.1, 2, 10});
  const auto check = [&](const PointMatrix<double, 3>& x, const Vector<C>& E, const Vector<C>& H, double bound,
                         const char* name) {
    Matrix<C> Eh(3 * x.cols(), 1), Hh(3 * x.cols(), 1);
    f.fields(X, x, Eh, Hh, parallel());
    double worst = 0;
    for (Index j = 0; j < x.cols(); ++j)
      worst = std::max({worst, (Eh.middleRows(3 * j, 3) - E.segment(3 * j, 3)).norm() / E.segment(3 * j, 3).norm(),
                        (Hh.middleRows(3 * j, 3) - H.segment(3 * j, 3)).norm() / H.segment(3 * j, 3).norm()});
    std::printf("dipole in a glass sphere, %s: largest relative error of E and H %.1e\n", name, worst);
    EXPECT_LT(worst, bound);
  };
  const auto out = incident(dipole, k0, eta0, outside);
  check(outside, c(0) * out.first, c(0) * out.second, 1e-2, "outside");
  const auto direct = incident(dipole, k1, eta1, inside), opposite = incident(dipole, -k1, -eta1, inside);
  check(inside, direct.first + c(1) * (direct.first - opposite.first),
        direct.second + c(1) * (direct.second - opposite.second), 1e-2, "inside");
  // On the sphere: the limit from outside. Its normal component of E differs from that inside by the factor e.
  const PointMatrix<double, 3> on = sphere.map(5, PointMatrix<double, 2>(Eigen::Vector2d(0.4, 0.7)));
  const auto there = incident(dipole, k0, eta0, on.colwise().normalized());
  check(on, c(0) * there.first, c(0) * there.second, 2e-2, "on the sphere");
  // The far field: that of the dipole in the vacuum, i k eta (m - (m . e) e) / (4 pi), times d.
  PointMatrix<double, 3> directions = shells({3});
  Matrix<C> far(15, 1);
  f.far_field(X, directions, far);
  for (Index j = 0; j < 5; ++j) {
    const Vector3c d = directions.col(j).normalized().cast<C>();
    const Vector3c expected = c(0) * C(0, k0 * eta0 / (4 * test::pi)) * (m - d * d.dot(m));
    EXPECT_LT((far.middleRows(3 * j, 3) - expected).norm(), 3e-3 * expected.norm());
  }
}

TEST(BemFields, ConductorAndOpticalTheorem) {
  // A coated conductor: no field inside it, E normal and H tangential on it. By the optical theorem, the extinction is
  // 4 pi / k Im(E_far(d) . conj(E_0)), d the direction of the wave: it is that of the Mie series, and the power that
  // the wave gives to the currents, whatever their accuracy (6 and 24 cells are few for RT_0). At a large distance, the
  // fields are the incident ones plus exp(i k r) / r times the far ones.
  const auto outer = test::quadrangle_cube<double>(2, 4, true);
  auto core = test::quadrangle_cube<double>(1, 4, true);
  core.scale(0.6);
  const C coat(2, 0.1), mu = 1.4;
  const BemModel<double, 3> model(
      {Medium<C>::electromagnetic(0, frequency(1), 1), Medium<C>::electromagnetic(1, frequency(1), coat, mu),
       Medium<C>::perfect_conductor(2)},
      {{&outer, 1, 0}, {&core, 2, 1}});
  const ElectromagneticPlaneWave<double> wave(0, 0, ahead, along_e.cast<C>());
  const double exact = test::layered_sphere({{0.6, 1}, {1, coat, mu}}, 1, true).extinction;
  for (const auto& options : {currents(2), currents(0), currents(0, true)}) {
    const MaxwellFormulation f(model, {&wave}, options);
    const Matrix<C> X = solve(f);
    Matrix<C> far(3, 1);
    f.far_field(X, ahead, far);
    const double extinction = 4 * test::pi * along_e.cast<C>().dot(far.col(0)).imag();
    std::printf("coated conductor, RT_%d%s: extinction %.5f by the optical theorem, exact %.5f\n", options.order,
                options.loop_star ? " with loop-star" : "", extinction, exact);
    Matrix<C> B;
    f.right_sides(B);
    EXPECT_NEAR(extinction / (-eta0 * X.col(0).dot(B.col(0)).real()), 1, 1e-4);
    EXPECT_NEAR(extinction / exact, 1, options.order == 2 ? 3e-3 : 0.2);
    if (options.order != 2) continue;
    const PointMatrix<double, 3> x = core.map(1, PointMatrix<double, 2>(Eigen::Vector2d(0.4, 0.6)));
    const Eigen::Vector3d n = x.col(0).normalized();
    Matrix<C> E(3, 1), H(3, 1);
    f.fields(X, x, E, H);
    EXPECT_GT(E.norm(), 0.1);
    EXPECT_LT((E - n.cast<C>() * n.cast<C>().dot(E.col(0))).norm(), 4e-2 * E.norm());
    EXPECT_LT(std::abs(n.cast<C>().dot(H.col(0))), 4e-2 * H.norm());
    f.fields(X, PointMatrix<double, 3>(Eigen::Vector3d(0.1, 0.2, 0.3)), E, H);
    EXPECT_EQ(E.norm(), 0);
    EXPECT_EQ(H.norm(), 0);
    const double r = 2000;
    const Eigen::Vector3d direction = Eigen::Vector3d(1, -2, 0.5).normalized();
    f.far_field(X, direction, far);
    f.fields(X, PointMatrix<double, 3>(r * direction), E, H);
    const auto alone = incident(wave, 1, eta0, r * direction);
    const Vector3c scattered = std::exp(C(0, r)) / r * far.col(0);
    Vector3c h;  // direction x E_far / eta
    h.real() = direction.cross(Eigen::Vector3d(scattered.real())) / eta0;
    h.imag() = direction.cross(Eigen::Vector3d(scattered.imag())) / eta0;
    EXPECT_LT((E.col(0) - alone.first - scattered).norm(), 2e-3 * scattered.norm());
    EXPECT_LT((H.col(0) - alone.second - h).norm(), 2e-3 * h.norm());
  }
}

TEST(BemFields, LoopStarAtLowFrequency) {
  // In a small glass sphere in a slow wave, E is uniform, 3 / (e + 2) E_0, and so is H, 3 / (u + 2) H_0: the static
  // solutions. With the loop-star option, at any low frequency.
  const double e = 3, u = 2;
  const auto sphere = test::sphere<double>(2, 2);
  const ElectromagneticPlaneWave<double> wave(0, 0, ahead, along_e.cast<C>());
  for (const double k : {1e-3, 1e-7}) {
    const BemModel<double, 3> model(
        {Medium<C>::electromagnetic(0, frequency(k), 1), Medium<C>::electromagnetic(1, frequency(k), e, u)},
        {{&sphere, 1, 0}});
    const MaxwellFormulation f(model, {&wave}, currents(0, true));
    const PointMatrix<double, 3> x = shells({0.2, 0.6});
    Matrix<C> E(30, 1), H(30, 1);
    f.fields(solve(f), x, E, H, parallel());
    double worst_e = 0, worst_h = 0;
    const Eigen::Vector3d E0 = 3 / (e + 2) * along_e, H0 = 3 / (u + 2) * ahead.cross(along_e) / eta0;
    for (Index j = 0; j < 10; ++j) {
      worst_e = std::max(worst_e, (E.middleRows(3 * j, 3) - E0.cast<C>()).norm() / E0.norm());
      worst_h = std::max(worst_h, (H.middleRows(3 * j, 3) - H0.cast<C>()).norm() / H0.norm());
    }
    std::printf("fields in a small glass sphere, k = %.0e: errors %.1e (E), %.1e (H)\n", k, worst_e, worst_h);
    EXPECT_LT(worst_e, 1e-2);
    EXPECT_LT(worst_h, 1e-2);
  }
}

TEST(BemFields, SeveralSources) {
  // One column per source, in the order of the formulation, each with its own incident field, in its own medium only.
  // The sphere is transparent, so that the fields are those of the sources alone, in their medium.
  const auto sphere = test::quadrangle_cube<double>(2, 3, true);
  const BemModel<double, 3> model(
      {Medium<C>::electromagnetic(0, frequency(1), 1), Medium<C>::electromagnetic(1, frequency(1), 1)},
      {{&sphere, 1, 0}});
  const ElectromagneticPlaneWave<double> wave(5, 0, ahead, along_e.cast<C>());
  const ElectricDipole<double> dipole(2, 1, {0.1, 0.2, 0}, {1, 0, C(0, 1)});
  const MaxwellFormulation f(model, {&wave, &dipole}, currents(1));
  const Matrix<C> X = solve(f);
  const PointMatrix<double, 3> x = shells({0.6, 1.5});  // in both media, in one call
  Matrix<C> E(30, 2), H(30, 2);
  f.fields(X, x, E, H, parallel());
  const ElectromagneticSource<double>* sources[2] = {&wave, &dipole};
  for (int c = 0; c < 2; ++c) {
    const auto [e, h] = incident(*sources[c], 1, eta0, x);
    const int column = f.column(sources[c]->id());
    EXPECT_LT((E.col(column) - e).norm(), 1e-2 * e.norm());
    EXPECT_LT((H.col(column) - h).norm(), 1e-2 * h.norm());
  }
  // Acoustics in the same way, with a transparent fluid.
  const BemModel<double, 3> fluids(
      {Medium<C>::acoustic(0, 1, 2 * test::pi, 1), Medium<C>::acoustic(1, 1, 2 * test::pi, 1)}, {{&sphere, 1, 0}});
  const AcousticPlaneWave<double, 3> sound(1, 0, {0, 1, 0});
  const AcousticPointSource<double, 3> point(0, 1, {0.1, 0.2, 0});
  AcousticOptions p2;
  p2.order = 2;
  const AcousticFormulation g(fluids, {&sound, &point}, p2);
  Matrix<C> p(10, 2), values(4, 10);
  g.pressure(solve(g), x, p);
  const AcousticSource<double, 3>* sounds[2] = {&sound, &point};
  for (int c = 0; c < 2; ++c) {
    sounds[c]->incident(1, x, values);
    EXPECT_LT((p.col(c) - values.row(0).transpose()).norm(), 1e-2 * values.row(0).norm());
  }
}

TEST(BemFields, Errors) {
  const auto sphere = test::sphere<double>(0, 1);
  const AcousticPointSource<double, 3> source(0, 0, {0, 0, 0});
  const BemModel<double, 3> room({Medium<C>::acoustic(0, 1, 4, 1), Medium<C>::rigid(1)}, {{&sphere, 0, 1}});
  const AcousticFormulation f(room, {&source});
  const Matrix<C> X = solve(f);
  const PointMatrix<double, 3> x = Eigen::Vector3d(0.1, 0.2, 0);
  Matrix<C> p(1, 1), wrong(2, 1);
  f.pressure(X, x, p);
  EXPECT_THROW(f.pressure(X, x, wrong), std::invalid_argument);
  EXPECT_THROW(f.pressure(Matrix<C>(X.topRows(2)), x, p), std::invalid_argument);
  EXPECT_THROW(f.pressure(Matrix<C>::Zero(X.rows(), 2), x, p), std::invalid_argument);
  EXPECT_THROW(f.far_field(X, x, p), std::invalid_argument);  // the medium around the room is rigid
  f.pressure(X, PointMatrix<double, 3>(Eigen::Vector3d(3, 0, 0)), p);
  EXPECT_EQ(p(0), C(0));
  const ElectricDipole<double> dipole(0, 0, {0, 0, 0}, {1, 0, 0});
  const BemModel<double, 3> cavity({Medium<C>::electromagnetic(0, 3e7, 1), Medium<C>::perfect_conductor(1)},
                                   {{&sphere, 0, 1}});
  const MaxwellFormulation g(cavity, {&dipole});
  const Matrix<C> Y = solve(g);
  Matrix<C> E(3, 1), H(3, 1);
  g.fields(Y, x, E, H);
  EXPECT_THROW(g.fields(Y, x, E, wrong), std::invalid_argument);
  EXPECT_THROW(g.far_field(Y, x, E), std::invalid_argument);
}

}  // namespace
}  // namespace fe
