// Tests of the Maxwell formulation: PMCHWT with the classical RT currents (the default) and with the loop-star option.
// The extinction, the currents and the far field of dielectric, lossy, magnetic, coated and conducting spheres against
// the Mie series; the same solution with both choices, on spheres, tori and open plates; the static dipoles and the
// condition numbers at low frequency; an electric dipole inside a sphere; the media of a user; float; the errors.

#include <gtest/gtest.h>

#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

#include "bem_test_helpers.hpp"
#include "fe/bem/assemble.hpp"
#include "fe/assembly/errors.hpp"
#include "fe/bem/maxwell_formulation.hpp"
#include "layered_sphere.hpp"

namespace fe {
namespace {

using C = std::complex<double>;
using Vector3c = Eigen::Vector3cd;

const Eigen::Vector3d wave_direction(1.0 / 3, 2.0 / 3, 2.0 / 3), wave_polarization(2.0 / 3, 1.0 / 3, -2.0 / 3);
constexpr double light = 299792458.0;

/// The frequency where the wavenumber of the vacuum is k.
template <class T = double>
T frequency(double k) {
  return T(k * light / (2 * test::pi));
}

MaxwellOptions currents(int order) {
  MaxwellOptions o;
  o.order = order;
  return o;
}
MaxwellOptions loop_star() {
  MaxwellOptions o;
  o.loop_star = true;
  return o;
}

template <class Model>
struct Solution {
  using S = std::complex<typename Model::Real>;
  Matrix<S> x, right;
  double condition = 0;
};

/// The solutions, the right sides and the condition number of the matrix, if asked for.
template <class Model>
Solution<Model> solve(const MaxwellFormulation<Model>& f, bool with_condition = false) {
  Solution<Model> s;
  Matrix<std::complex<typename Model::Real>> A;
  MatrixOptions options;
  options.threads = 8;
  assemble(f.op(), A, options);
  f.right_sides(s.right);
  s.x = A.partialPivLu().solve(s.right);
  if (with_condition) {
    const Eigen::VectorXd sigma = Eigen::BDCSVD<Eigen::MatrixXcd>(A.template cast<C>()).singularValues();
    s.condition = sigma(0) / sigma(sigma.size() - 1);
  }
  return s;
}

/// The currents J and M of interface `mesh` in the RT functions, from column c: the first half of its unknowns are the
/// parts of J, the second half those of M; on a conductor, all are parts of J.
template <class Model>
std::pair<Vector<C>, Vector<C>> currents_on(const MaxwellFormulation<Model>& f, const Solution<Model>& s,
                                            const Mesh<typename Model::Real, 2, 3>& mesh, bool conductor, Index c = 0) {
  std::vector<int> fields;
  for (int j = 0; j < f.op().num_trials(); ++j)
    if (&f.op().trial(j).space->mesh() == &mesh) fields.push_back(j);
  std::pair<Vector<C>, Vector<C>> out;
  const Index n = f.op().trial(fields[0]).space->num_dofs();
  out.first = out.second = Vector<C>::Zero(n);
  for (std::size_t k = 0; k < fields.size(); ++k) {
    const int j = fields[k];
    const auto& basis = f.op().trial(j).basis;
    const auto part = s.x.col(c).segment(f.op().col_offset(j), f.op().col_size(j));
    Vector<C>& current = conductor || k < fields.size() / 2 ? out.first : out.second;
    if (basis)
      current += (*basis * part).template cast<C>();
    else
      current += part.template cast<C>();
  }
  return out;
}

/// The extinction cross-section for a wave of amplitude 1 in the vacuum outside: eta_0 Re of the integral of
/// E . conj(J) + conj(H) . M, which is -eta_0 Re(x^* right) in any basis, since the right side is -(E, H).
template <class Model>
double extinction(const Solution<Model>& s) {
  const double eta0 = std::sqrt(constants::vacuum_permeability / constants::vacuum_permittivity);
  return -eta0 * double(s.x.col(0).dot(s.right.col(0)).real());
}

/// A layered sphere: relative permittivity and permeability of the media, from the outside (vacuum) inwards; interface
/// i is between the media i and i + 1. `conductor`: the last medium is a perfect conductor.
template <class T>
BemModel<T, 3> layered(const std::vector<std::pair<C, C>>& materials, const std::vector<const Mesh<T, 2, 3>*>& meshes,
                       bool conductor, double k) {
  using S = std::complex<T>;
  std::vector<Medium<S>> media;
  for (std::size_t m = 0; m < materials.size(); ++m)
    media.push_back(
        conductor && m + 1 == materials.size()
            ? Medium<S>::perfect_conductor(int(m))
            : Medium<S>::electromagnetic(int(m), frequency<T>(k), S(materials[m].first), S(materials[m].second)));
  std::vector<Interface<T, 3>> interfaces;
  for (std::size_t i = 0; i < meshes.size(); ++i) interfaces.push_back({meshes[i], int(i) + 1, int(i)});
  return BemModel<T, 3>(std::move(media), std::move(interfaces));
}

/// The largest of the errors of J and of M on the outer sphere, in the L2 norm and relative to the larger of the two
/// norms, and the error of the far field, relative to its largest value. The wave is that of `direction` and
/// `polarization`.
std::pair<double, double> current_and_far_errors(const MaxwellFormulation<BemModel<double, 3>>& f,
                                                 const Solution<BemModel<double, 3>>& s, const Mesh<double, 2, 3>& mesh,
                                                 bool conductor, const test::LayeredSphere& series) {
  Eigen::Matrix3d frame;  // where the wave of the series goes along z, with E along x
  frame << wave_polarization, wave_direction.cross(wave_polarization), wave_direction;
  const double eta = std::sqrt(constants::vacuum_permeability / constants::vacuum_permittivity);
  const auto& space = *f.op().trial(0).space;
  const auto [J, M] = currents_on(f, s, mesh, conductor);
  const auto difference = [&](const Vector<C>& u, bool magnetic) {
    return error_norm(
        space, u, Operator::value, mesh,
        [&](PointsIn<double, 3> x, MatrixOut<C> values) {
          for (Index q = 0; q < x.cols(); ++q) {
            const auto exact = series.currents(frame.transpose() * x.col(q));
            values.col(q) = frame * (magnetic ? exact.second : exact.first);
          }
        },
        10);
  };
  const Vector<C> zero = Vector<C>::Zero(J.size());
  const double error = std::max(difference(eta * J, false), difference(M, true)) /
                       std::max(difference(zero, false), difference(zero, true));
  const PointMatrix<double, 3> directions = PointMatrix<double, 3>::Random(3, 20).colwise().normalized();
  Matrix<C> far(60, 1);
  f.far_field(s.x, directions, far);
  double largest = 0, size = 0;
  for (Index j = 0; j < 20; ++j) {
    const Vector3c exact = frame * series.far_field(frame.transpose() * directions.col(j));
    largest = std::max(largest, (far.col(0).segment<3>(3 * j) - exact).norm());
    size = std::max(size, exact.norm());
  }
  return {error, largest / size};
}

TEST(BemMaxwell, ClassicalCurrentsByDefault) {
  // Without options: J and M of each interface in the whole RT_0 space, without a basis; one RT space per interface at
  // any order. The loop-star decomposition only comes on demand.
  const auto sphere = test::quadrangle_cube<double>(1, 2, true);
  const auto model = layered<double>({{1, 1}, {2, 1}}, {&sphere}, false, 1);
  using F = MaxwellFormulation<BemModel<double, 3>>;
  EXPECT_FALSE(MaxwellOptions().loop_star);
  for (const int order : {0, 1, 2}) {
    const F f = order == 0 ? F(model, {}) : F(model, {}, currents(order));
    ASSERT_EQ(f.op().num_trials(), 2);
    for (int j = 0; j < 2; ++j) {
      EXPECT_EQ(f.op().trial(j).space->family(), Family::RT);
      EXPECT_EQ(f.op().trial(j).space->orders()[0], order);
      EXPECT_EQ(f.op().trial(j).basis, nullptr);
      EXPECT_TRUE(f.op().trial(j).oriented);
    }
    EXPECT_EQ(f.op().rows(), 2 * f.op().trial(0).space->num_dofs());
  }
  const F split(model, {}, loop_star());
  ASSERT_EQ(split.op().num_trials(), 4);  // loops and stars of J, then of M: a sphere has no global loop
  EXPECT_EQ(split.op().rows(), F(model, {}).op().rows());
  // A conductor has no M; an open one, no flux through its edge.
  const auto conductor = layered<double>({{1, 1}, {1, 1}}, {&sphere}, true, 1);
  EXPECT_EQ(F(conductor, {}).op().num_trials(), 1);
  EXPECT_EQ(F(conductor, {}, loop_star()).op().num_trials(), 2);
  const auto plate = test::unit_square<double>(2);
  const auto screen = layered<double>({{1, 1}, {1, 1}}, {&plate}, true, 1);
  EXPECT_EQ(F(screen, {}).op().rows(), 8);  // 16 edges, 8 of them inside
  EXPECT_EQ(F(screen, {}, loop_star()).op().rows(), 8);
}

TEST(BemMaxwell, MieSeries) {
  const C lossy(2.25, 0.3), mu = 1.4, coat(2, 0.1);
  struct Case {
    const char* name;
    std::vector<std::pair<C, C>> materials;
    std::vector<double> radii;  // from the outside inwards
    bool conductor;
  };
  const std::vector<Case> cases = {{"lossy magnetic sphere", {{1, 1}, {lossy, mu}}, {1}, false},
                                   {"conducting sphere", {{1, 1}, {1, 1}}, {1}, true},
                                   {"coated glass", {{1, 1}, {coat, mu}, {4, 1}}, {1, 0.6}, false},
                                   {"coated conductor", {{1, 1}, {coat, mu}, {1, 1}}, {1, 0.6}, true}};
  const auto triangles = test::sphere<double>(2, 2), small_triangles = test::sphere<double>(2, 2, 0.6);
  const auto quadrangles = test::quadrangle_cube<double>(2, 4, true);
  auto small_quadrangles = test::quadrangle_cube<double>(1, 4, true);
  small_quadrangles.scale(0.6);
  const ElectromagneticPlaneWave<double> wave(1, 0, wave_direction, wave_polarization.cast<C>());
  for (const Case& c : cases) {
    std::vector<test::SphereLayer> layers;
    for (std::size_t i = c.radii.size(); i > 0; --i)
      layers.push_back({c.radii[i - 1], c.materials[i].first, c.materials[i].second});
    const test::LayeredSphere series(layers, 1.0, c.conductor);
    const double exact = series.cross_sections().extinction;
    const std::vector<const Mesh<double, 2, 3>*> fine{&triangles, &small_triangles},
        few{&quadrangles, &small_quadrangles};
    const auto on = [&](const auto& meshes) {
      return layered<double>(c.materials, {meshes.begin(), meshes.begin() + std::ptrdiff_t(c.radii.size())},
                             c.conductor, 1);
    };
    const auto model = on(fine), coarse = on(few);
    const MaxwellFormulation low(model, {&wave}), rich(coarse, {&wave}, currents(2));
    const auto low_solution = solve(low), rich_solution = solve(rich);
    const double classical = extinction(low_solution) / exact - 1;
    const double split = extinction(solve(MaxwellFormulation(model, {&wave}, loop_star()))) / exact - 1;
    const double high = extinction(rich_solution) / exact - 1;
    std::printf("%s: extinction %.5f, errors %.1e with RT_0, %.1e with loop-star, %.1e with RT_2 on few quadrangles\n",
                c.name, exact, classical, split, high);
    EXPECT_LT(std::abs(classical), 1.2e-2) << c.name;
    EXPECT_LT(std::abs(split - classical), 2e-5) << c.name;
    EXPECT_LT(std::abs(high), 2e-3) << c.name;
    const bool bare = c.conductor && c.radii.size() == 1;  // no M on the outer sphere
    const auto [low_current, low_far] = current_and_far_errors(low, low_solution, triangles, bare, series);
    const auto [high_current, high_far] = current_and_far_errors(rich, rich_solution, quadrangles, bare, series);
    std::printf("  currents: %.1e with RT_0, %.1e with RT_2; far field: %.1e and %.1e\n", low_current, high_current,
                low_far, high_far);
    EXPECT_LT(low_current, 0.15) << c.name;
    EXPECT_LT(high_current, 6e-3) << c.name;
    EXPECT_LT(low_far, 1e-2) << c.name;
    EXPECT_LT(high_far, 1e-3) << c.name;
  }
}

/// A torus of radii 1 and 0.4, as a closed grid of n x m quadrangles of order 2; normals outwards.
Mesh<double, 2, 3> torus(int n, int m) {
  const ElementKey key{Family::Lagrange, Shape::quadrangle, 2, {}};
  const PointMatrix<double, 2> ref = ScalarElement<double, 2>(key).dof_points();
  test::NodeSet<double, 3> nodes;
  IndexMatrix cells(ref.cols(), n * m);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < m; ++j)
      for (Index k = 0; k < ref.cols(); ++k) {
        const double u = 2 * test::pi * (i + ref(0, k)) / n, v = 2 * test::pi * (j + ref(1, k)) / m,
                     r = 1 + 0.4 * std::cos(v);
        cells(k, i * m + j) = nodes.add(Eigen::Vector3d(r * std::cos(u), r * std::sin(u), 0.4 * std::sin(v)));
      }
  Mesh<double, 2, 3> mesh(nodes.nodes());
  mesh.add_cells(key, cells);
  return mesh;
}

/// A square plate of side 1 with a square hole: 8 quadrangles.
Mesh<double, 2, 3> holed_plate() {
  test::NodeSet<double, 3> nodes;
  std::vector<std::array<Index, 4>> found;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      if (i != 1 || j != 1) {
        std::array<Index, 4> cell{};
        const int corner[4][2] = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
        for (std::size_t k = 0; k < 4; ++k)
          cell[k] = nodes.add(Eigen::Vector3d((i + corner[k][0]) / 3.0, (j + corner[k][1]) / 3.0, 0));
        found.push_back(cell);
      }
  IndexMatrix cells(4, Index(found.size()));
  for (std::size_t c = 0; c < found.size(); ++c)
    for (std::size_t k = 0; k < 4; ++k) cells(Index(k), Index(c)) = found[c][k];
  Mesh<double, 2, 3> mesh(nodes.nodes());
  mesh.add_cells(ElementKey{Family::Lagrange, Shape::quadrangle, 1, {}}, cells);
  return mesh;
}

TEST(BemMaxwell, SameSolutionWithLoopStar) {
  // Where the cells are longer than 1 / k, the two choices have the same blocks in two bases of the same space: the
  // currents agree to rounding, for the same right side. On several bodies, one of them a torus of glass and one an
  // open conducting plate with a hole, whose global loops count. The right sides of the loops come from Stokes'
  // theorem: they agree with those of the RT functions when the rules are fine.
  const auto ring = torus(4, 3);
  auto plate = holed_plate();
  plate.scale(4);
  plate.translate({-2, -2, 2});
  const double k = 2.7;
  const BemModel<double, 3> model(
      {Medium<C>::electromagnetic(0, frequency(k), 1), Medium<C>::electromagnetic(1, frequency(k), C(2.2, 0.1), 1.3),
       Medium<C>::perfect_conductor(2)},
      {{&ring, 1, 0}, {&plate, 2, 0}});
  const ElectromagneticPlaneWave<double> wave(1, 0, wave_direction, wave_polarization.cast<C>());
  const ElectricDipole<double> dipole(2, 0, {0.2, 0.1, 3.5}, {1, C(0, 1), 2});
  const MaxwellFormulation classical(model, {&wave, &dipole}), split(model, {&wave, &dipole}, loop_star());
  ASSERT_EQ(classical.op().num_trials(), 3);
  ASSERT_EQ(split.op().num_trials(), 8);  // three parts for J and M of the torus; on the plate, no loop: every vertex
                                          // is on its edge
  // The right sides of the classical functions, in the parts of the decomposition: the fields of split are, for each
  // current of each interface in turn, up to three parts.
  const auto decomposed = [&](const auto& f, const auto& g) {
    Matrix<C> B, out;
    f.right_sides(B);
    out.setZero(g.op().rows(), B.cols());
    int part = 0;
    for (int j = 0; j < f.op().num_tests(); ++j) {
      const auto& field = f.op().test(j);
      const Matrix<C> rows = B.middleRows(f.op().row_offset(j), f.op().row_size(j));
      const Matrix<C> in_rt = field.basis ? Matrix<C>(*field.basis * rows) : rows;
      for (int last = part + (j < 2 ? 3 : 2); part < last; ++part)
        out.middleRows(g.op().row_offset(part), g.op().row_size(part)) = g.op().test(part).basis->transpose() * in_rt;
    }
    return out;
  };
  const auto x = solve(classical);
  auto y = solve(split);
  Matrix<C> A;
  assemble(split.op(), A);
  y.x = A.partialPivLu().solve(decomposed(classical, split));
  MaxwellOptions fine, fine_split = loop_star();
  fine.quadrature.near_degree = fine_split.quadrature.near_degree = 40;
  const MaxwellFormulation f(model, {&wave, &dipole}, fine), g(model, {&wave, &dipole}, fine_split);
  Matrix<C> right;
  g.right_sides(right);
  const Matrix<C> expected = decomposed(f, g);
  for (int j = 0; j < g.op().num_tests(); ++j)
    for (Index c = 0; c < 2; ++c) {
      const auto a = right.col(c).segment(g.op().row_offset(j), g.op().row_size(j));
      const auto b = expected.col(c).segment(g.op().row_offset(j), g.op().row_size(j));
      EXPECT_GT(b.norm(), 0);
      EXPECT_LT((a - b).norm(), 1e-8 * b.norm()) << "field " << j << ", source " << c;
    }
  for (Index c = 0; c < 2; ++c)
    for (const Mesh<double, 2, 3>* mesh : std::initializer_list<const Mesh<double, 2, 3>*>{&ring, &plate}) {
      const auto a = currents_on(classical, x, *mesh, mesh == &plate, c),
                 b = currents_on(split, y, *mesh, mesh == &plate, c);
      EXPECT_GT(a.first.norm(), 1e-6);
      EXPECT_LT((a.first - b.first).norm(), 1e-9 * a.first.norm());
      EXPECT_LT((a.second - b.second).norm(), 1e-9 * std::max(a.second.norm(), 1e-300));
    }
}

/// The current moments of the electric and magnetic dipoles equivalent to the currents on a small body, in a vacuum of
/// wavenumber k: the integral of J and that of M, and the dipoles of their loops, (i k / (2 eta)) integral of x ^ M and
/// -(i k eta / 2) integral of x ^ J.
std::pair<Vector3c, Vector3c> moments(const FunctionSpace<double, 2, 3>& rt, const std::pair<Vector<C>, Vector<C>>& jm,
                                      double k) {
  const double eta = std::sqrt(constants::vacuum_permeability / constants::vacuum_permittivity);
  Vector3c total[2] = {Vector3c::Zero(), Vector3c::Zero()}, turn[2] = {Vector3c::Zero(), Vector3c::Zero()};
  CellValues<double, 2, 3> v(rt);
  for (Index c = 0; c < rt.mesh().num_cells(); ++c) {
    v.reinit(c, quadrature<double, 2>(rt.mesh().cell_shape(c), 8));
    for (int q = 0; q < v.num_points(); ++q)
      for (const int a : {0, 1}) {
        const Vector<C>& u = a == 0 ? jm.first : jm.second;
        Vector3c value = Vector3c::Zero();
        for (int i = 0; i < v.size(); ++i) value += u(v.dofs()[i]) * v.bf()[q].row(i).transpose().cast<C>();
        const Eigen::Vector3d x = v.points().col(q);
        const auto cross = [&x](const Eigen::Vector3d& b) { return Eigen::Vector3d(x.cross(b)); };
        total[a] += v.weights()(q) * value;
        turn[a].real() += v.weights()(q) * cross(value.real());
        turn[a].imag() += v.weights()(q) * cross(value.imag());
      }
  }
  return {total[0] + C(0, k / (2 * eta)) * turn[1], total[1] - C(0, k * eta / 2) * turn[0]};
}

TEST(BemMaxwell, StaticDipoles) {
  // A small sphere has the static dipoles p = 4 pi epsilon (e - 1) / (e + 2) E and m = 4 pi (u - 1) / (u + 2) H, up to
  // k^2; a conductor, those of e infinite and u = 0. Their current moments are -i omega p and -i omega mu m. E and H
  // are the incident fields at the centre, also in a field that is not uniform, such as that of an electric dipole
  // nearby: the static fields are harmonic. The E of this one is 1 / k times larger than its H: an error of E in the
  // rows of the loops would hide the response to H.
  const double eta = std::sqrt(constants::vacuum_permeability / constants::vacuum_permittivity);
  const auto triangles = test::sphere<double>(2, 2);
  const auto quadrangles = test::quadrangle_cube<double>(2, 3, true);
  const ElectromagneticPlaneWave<double> wave(1, 0, wave_direction, wave_polarization.cast<C>());
  const ElectricDipole<double> near(1, 0, {1.2, -1.5, 0.8}, {1, C(0.4, 1), 0.5});
  struct Case {
    const ElectromagneticSource<double>* source;
    double k;
  };
  const double e = 3, u = 2;
  for (const bool conductor : {false, true})
    for (const auto* mesh : {&triangles, &quadrangles})
      for (const auto& [source, k] : {Case{&wave, 1e-3}, Case{&wave, 1e-8}, Case{&near, 1e-3}, Case{&near, 1e-5}}) {
        Matrix<C> centre(6, 1);
        source->incident(k, eta, Eigen::Vector3d(0, 0, 0), centre);
        const Vector3c E = centre.col(0).head<3>(), H = centre.col(0).tail<3>();
        const auto model = layered<double>({{1, 1}, {e, u}}, {mesh}, conductor, k);
        const double electric = conductor ? 1 : (e - 1) / (e + 2), magnetic = conductor ? -0.5 : (u - 1) / (u + 2);
        const MaxwellFormulation f(model, {source}, loop_star());
        const auto m = moments(*f.op().trial(0).space, currents_on(f, solve(f), *mesh, conductor), k);
        const Vector3c p = C(0, -4 * test::pi * k * electric / eta) * E,
                       q = C(0, -4 * test::pi * k * eta * magnetic) * H;
        const double ep = (m.first - p).norm() / p.norm(), eq = (m.second - q).norm() / q.norm();
        std::printf("%s, %d cells, %s, k = %.0e: errors of the dipoles %.1e (electric), %.1e (magnetic)\n",
                    conductor ? "conductor" : "glass", int(mesh->num_cells()), source == &wave ? "wave" : "dipole", k,
                    ep, eq);
        EXPECT_LT(ep, mesh == &triangles ? 4e-3 : 2e-2);
        EXPECT_LT(eq, mesh == &triangles ? 4e-3 : 2e-2);
      }
}

TEST(BemMaxwell, DynamicKernel) {
  // The kernel of the loops, grad (G - G_0): against the difference of the two kernels where it loses no digits,
  // against its first term close to 0, and continuous where the series takes over (|k r| = 0.5). G_0 does not decay,
  // even when G does. On long cells, it is grad G.
  const auto at = [](const auto& kernel, const Eigen::Vector3d& d) {
    const PointMatrix<double, 3> x = d;
    Matrix<typename std::decay_t<decltype(kernel)>::Scalar> v(3, 1);
    v.setZero();
    kernel(KernelPoints<double, 3>{x, x, x, x, x}, v);
    return Vector3c(v.col(0).template cast<C>());
  };
  const Eigen::Vector3d unit = Eigen::Vector3d(1, -2, 2) / 3;
  for (const C k : {C(1), C(0.8, 0.6)}) {
    const detail::DynamicGradient<double> dynamic(k, 0.1);
    const Helmholtz<double, 3> full(k, KernelPart::gradient_x);
    const Laplace<double, 3> fixed(KernelPart::gradient_x);
    EXPECT_EQ(dynamic.info().decay, 0);
    for (const double r : {0.1, 0.499999, 0.500001, 2.0, 9.0}) {
      const Vector3c expected = at(full, r * unit) - at(fixed, r * unit);
      EXPECT_LT((at(dynamic, r * unit) - expected).norm(), 1e-12 * expected.norm()) << r;
    }
    const Vector3c limit = -k * k / (8 * test::pi) * unit;
    EXPECT_LT((at(dynamic, 1e-6 * unit) - limit).norm(), 1e-5 * limit.norm());
    const detail::DynamicGradient<double> plain(k, 2);
    EXPECT_EQ(at(plain, unit), at(full, unit));
    EXPECT_FALSE(plain == dynamic);
  }
}

TEST(BemMaxwell, ConditionAtLowFrequency) {
  // Bounded with the loop-star option, on a sphere and on a torus with its global loops, of glass and conducting. With
  // the classical currents, it grows when k decreases.
  const auto sphere = test::quadrangle_cube<double>(1, 3, true);
  const auto ring = torus(5, 4);
  for (const bool conductor : {false, true})
    for (const auto* mesh : {&sphere, &ring}) {
      double split[2], classical[2];
      std::pair<Vector3c, Vector3c> moment[2];
      const double k[2] = {1e-3, 1e-5};
      const ElectricDipole<double> dipole(1, 0, {2.5, -1, 1.5}, {1, C(0.4, 1), 0.5});
      for (const int i : {0, 1}) {
        const auto model = layered<double>({{1, 1}, {3, 2}}, {mesh}, conductor, k[i]);
        const MaxwellFormulation f(model, {&dipole}, loop_star());
        const auto s = solve(f, true);
        split[i] = s.condition;
        classical[i] = solve(MaxwellFormulation(model, {&dipole}), true).condition;
        moment[i] = moments(*f.op().trial(0).space, currents_on(f, s, *mesh, conductor), k[i]);
      }
      std::printf("%s %s, k = 1e-3 and 1e-5: condition numbers %.0f and %.0f with loop-star, %.1e and %.1e without\n",
                  conductor ? "conducting" : "glass", mesh == &ring ? "torus" : "sphere", split[0], split[1],
                  classical[0], classical[1]);
      EXPECT_LT(split[0], 2000);
      EXPECT_NEAR(split[1] / split[0], 1, 1e-2);
      EXPECT_GT(classical[1], 1e2 * classical[0]);
      // The static limit, for a dipole source: the induced electric dipole moves as E, like 1 / k, so that its current
      // moment has a limit; that of the magnetic dipole goes like k. The global loops of the torus take part in it.
      EXPECT_LT((moment[1].first - moment[0].first).norm(), 1e-4 * moment[0].first.norm());
      EXPECT_LT((moment[1].second / k[1] - moment[0].second / k[0]).norm(), 1e-3 * moment[0].second.norm() / k[0]);
    }
}

TEST(BemMaxwell, DipoleInside) {
  // An electric dipole of moment m at the centre of a glass sphere. With n the radial unit vector, the fields are those
  // of the radial functions G + a sin(k r) / r inside and d G outside, through H = grad u ^ m; a and d by the
  // continuity of H and E. On the sphere, J = d G' ((m . n) n - m) and M = -(i eta_0 / k_0) d F m ^ n, F = -k_0^2 G -
  // G' / r.
  const double k0 = 1.2, eta0 = std::sqrt(constants::vacuum_permeability / constants::vacuum_permittivity);
  const C e(2.5, 0.1), u = 1.3, k1 = k0 * std::sqrt(e * u), eta1 = eta0 * std::sqrt(u / e);
  const auto sphere = test::quadrangle_cube<double>(2, 4, true);
  const auto model = layered<double>({{1, 1}, {e, u}}, {&sphere}, false, k0);
  const Vector3c m(1, C(0, 2), -1);
  const ElectricDipole<double> dipole(8, 1, {0, 0, 0}, m);
  const auto outgoing = [](C k) {  // G and G' at r = 1
    const C g = std::exp(C(0, 1) * k) / (4 * test::pi);
    return std::pair<C, C>{g, g * (C(0, 1) * k - 1.0)};
  };
  const auto f_of = [](C k, const std::pair<C, C>& g) { return -k * k * g.first - g.second; };
  const std::pair<C, C> g0 = outgoing(k0), g1 = outgoing(k1), s{std::sin(k1), k1 * std::cos(k1) - std::sin(k1)};
  Eigen::Matrix2cd A;
  A << g0.second, -s.second, eta0 / k0 * f_of(k0, g0), -eta1 / k1 * f_of(k1, s);
  const Eigen::Vector2cd b(g1.second, eta1 / k1 * f_of(k1, g1));
  const C d = A.fullPivLu().solve(b)(0);
  MaxwellOptions fine = currents(2);
  fine.quadrature.degree += 4, fine.quadrature.near_degree += 4;
  for (int& n : fine.quadrature.singular_order) n += 2;
  std::vector<std::pair<double, double>> errors;
  for (const auto& options : {fine, currents(0), loop_star()}) {
    const MaxwellFormulation f(model, {&dipole}, options);
    const auto jm = currents_on(f, solve(f), sphere, false);
    CellValues<double, 2, 3> v(*f.op().trial(0).space);
    double difference[2] = {0, 0}, norm[2] = {0, 0};
    for (Index c = 0; c < sphere.num_cells(); ++c) {
      v.reinit(c, quadrature<double, 2>(Shape::quadrangle, 10));
      for (int q = 0; q < v.num_points(); ++q) {
        const Eigen::Vector3d n = v.points().col(q).normalized();
        Vector3c turn;  // m ^ n
        turn.real() = Eigen::Vector3d(m.real()).cross(n);
        turn.imag() = Eigen::Vector3d(m.imag()).cross(n);
        const Vector3c exact[2] = {d * g0.second * (n.cast<C>() * n.cast<C>().dot(m) - m),
                                   C(0, -eta0 / k0) * d * f_of(k0, g0) * turn};
        for (const int a : {0, 1}) {
          Vector3c value = Vector3c::Zero();
          for (int i = 0; i < v.size(); ++i)
            value += (a == 0 ? jm.first : jm.second)(v.dofs()[i]) * v.bf()[q].row(i).transpose().cast<C>();
          difference[a] += v.weights()(q) * (value - exact[a]).squaredNorm();
          norm[a] += v.weights()(q) * exact[a].squaredNorm();
        }
      }
    }
    const double ej = std::sqrt(difference[0] / norm[0]), em = std::sqrt(difference[1] / norm[1]);
    std::printf("dipole in a glass sphere, RT_%d%s: errors of J %.1e, of M %.1e\n", options.order,
                options.loop_star ? " with loop-star" : "", ej, em);
    errors.emplace_back(ej, em);
  }
  EXPECT_LT(errors[0].first, 2e-3);
  EXPECT_LT(errors[0].second, 5e-3);
  EXPECT_LT(errors[1].first, 0.1);  // 24 quadrangles are few for RT_0
  EXPECT_LT(errors[1].second, 0.25);
  EXPECT_NEAR(errors[2].first, errors[1].first, 1e-3);
  EXPECT_NEAR(errors[2].second, errors[1].second, 1e-3);
}

/// A material of the user: its wavenumber and impedance follow a resonance.
struct Resonant {
  int number;
  double omega;  ///< relative to the resonance; 0 for the vacuum, negative for a conductor
  double k0, eta0;
  int id() const { return number; }
  bool has_field() const { return omega >= 0; }
  C epsilon() const { return omega == 0 ? C(1) : 1.0 + 1.5 / (1 - omega * omega - C(0, 0.1) * omega); }
  C wavenumber() const { return k0 * std::sqrt(epsilon()); }
  C impedance() const { return eta0 / std::sqrt(epsilon()); }
};

TEST(BemMaxwell, MediaOfTheUser) {
  const double k = 1.1, eta0 = std::sqrt(constants::vacuum_permeability / constants::vacuum_permittivity);
  const auto outer = test::quadrangle_cube<double>(1, 2, true);
  auto inner = test::quadrangle_cube<double>(1, 2, true);
  inner.scale(0.5);
  const Resonant vacuum{0, 0, k, eta0}, material{1, 0.8, k, eta0}, metal{2, -1, k, eta0};
  const BemModel<double, 3, Resonant> own({vacuum, material, metal}, {{&outer, 1, 0}, {&inner, 2, 1}});
  const auto builtin = layered<double>({{1, 1}, {material.epsilon(), 1}, {1, 1}}, {&outer, &inner}, true, k);
  const ElectromagneticPlaneWave<double> wave(0, 0, wave_direction, wave_polarization.cast<C>());
  for (const auto& options : {MaxwellOptions(), loop_star()}) {
    const auto x = solve(MaxwellFormulation(own, {&wave}, options)).x;
    const auto y = solve(MaxwellFormulation(builtin, {&wave}, options)).x;
    ASSERT_EQ(x.rows(), y.rows());
    EXPECT_LT((x - y).norm(), 1e-9 * y.norm());
  }
}

TEST(BemMaxwell, SourcesAndColumns) {
  const auto sphere = test::quadrangle_cube<double>(1, 2, true);
  const auto model = layered<double>({{1, 1}, {2, 1}}, {&sphere}, false, 1);
  const ElectromagneticPlaneWave<double> wave(4, 0, wave_direction, wave_polarization.cast<C>());
  const ElectricDipole<double> dipole(2, 1, {0.1, 0, 0}, {1, 0, 0});
  const MaxwellFormulation both(model, {&wave, &dipole}), one(model, {&dipole});
  EXPECT_EQ(both.column(4), 0);
  EXPECT_EQ(both.column(2), 1);
  EXPECT_THROW(both.column(0), std::invalid_argument);
  Matrix<C> B, b;
  both.right_sides(B);
  one.right_sides(b);
  EXPECT_LT((B.col(1) - b.col(0)).norm(), 1e-14 * b.norm());
  Matrix<C> twice = B;
  both.right_sides(twice);
  EXPECT_LT((twice - 2.0 * B).norm(), 1e-13 * B.norm());
  EXPECT_THROW(one.right_sides(twice), std::invalid_argument);
}

TEST(BemMaxwell, Float) {
  const auto sphere = test::sphere<float>(1, 3);
  const auto reference = test::sphere<double>(1, 3);
  const ElectromagneticPlaneWave<float> wave(1, 0, wave_direction.cast<float>(),
                                             wave_polarization.cast<std::complex<float>>());
  const ElectromagneticPlaneWave<double> in_double(1, 0, wave_direction, wave_polarization.cast<C>());
  for (const bool split : {false, true}) {
    const auto model = layered<float>({{1, 1}, {C(2, 0.3), 1}}, {&sphere}, false, 1);
    const auto exact = layered<double>({{1, 1}, {C(2, 0.3), 1}}, {&reference}, false, 1);
    const double x = extinction(solve(MaxwellFormulation(model, {&wave}, split ? loop_star() : MaxwellOptions())));
    const double y = extinction(solve(MaxwellFormulation(exact, {&in_double}, split ? loop_star() : MaxwellOptions())));
    EXPECT_NEAR(x / y, 1, 5e-4);
  }
}

TEST(BemMaxwell, Errors) {
  const auto mesh = test::sphere<double>(0, 1);
  const auto vacuum = Medium<C>::electromagnetic(0, 3e8, 1);
  using Model = BemModel<double, 3>;
  const Model model({vacuum, Medium<C>::perfect_conductor(1)}, {{&mesh, 1, 0}});
  const ElectromagneticPlaneWave<double> wave(0, 0, {1, 0, 0}, {0, 1, 0}), inside(1, 1, {1, 0, 0}, {0, 1, 0});
  const auto message = [](const Model& m, std::vector<const ElectromagneticSource<double>*> sources,
                          MaxwellOptions o = {}) -> std::string {
    try {
      MaxwellFormulation<Model>(m, std::move(sources), o);
    } catch (const std::invalid_argument& e) {
      return e.what();
    }
    return "";
  };
  EXPECT_EQ(message(model, {&wave}), "");
  EXPECT_NE(message(model, {&wave, &wave}).find("two sources have the id 0"), std::string::npos);
  EXPECT_NE(message(model, {&inside}).find("no field"), std::string::npos);
  EXPECT_NE(message(model, {}, currents(-1)).find("order is -1"), std::string::npos);
  MaxwellOptions high = currents(1);
  high.loop_star = true;
  EXPECT_NE(message(model, {}, high).find("loop_star needs currents of order 0"), std::string::npos);
  const Model fluid({Medium<C>::acoustic(0, 1, 1, 1), Medium<C>::rigid(1)}, {{&mesh, 1, 0}});
  EXPECT_NE(message(fluid, {}).find("not electromagnetic"), std::string::npos);
  const auto upper = test::sphere<double>(1, 1, 1, 1), lower = test::sphere<double>(1, 1, 1, -1);
  EXPECT_NE(
      message(Model({vacuum, Medium<C>::perfect_conductor(1)}, {{&upper, 1, 0}, {&lower, 1, 0}}), {}).find("junction"),
      std::string::npos);
}

}  // namespace
}  // namespace fe
