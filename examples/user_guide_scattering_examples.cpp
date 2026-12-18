// Every example of tutorials 11 to 14 of the guide (docs/tutorials/boundary-elements/), compiled and run. Each
// problem is solved on a sequence of meshes and compared with an exact series, and the errors and the orders of
// convergence printed are those quoted in the guide. Each one is also checked, so that the ctest run fails if one
// changes. Built as the target fe_user_guide_scattering_examples (options FE_BUILD_EXAMPLES and FE_ENABLE_BEM) and run
// by ctest as UserGuideScatteringExamples. When a snippet of the guide changes, change it here too.
#include <fe/fe.hpp>

#include "bem_meshes.hpp"
#include "layered_acoustics.hpp"  // the exact series of the tests of module bem (modules/bem/tests)
#include "layered_sphere.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using std::cout;

namespace {

using T = double;
using C = std::complex<double>;
constexpr double pi = 3.14159265358979323846;
/// At most 8 threads: more seldom help, since most machines have two hardware threads per core.
const int max_threads = std::min(8, std::max(1, static_cast<int>(std::thread::hardware_concurrency())));

// ---------------------------------------------------------------------------------------------------------------------
// Helpers of the examples
// ---------------------------------------------------------------------------------------------------------------------

/// Throws if a result quoted in the guide is wrong, so that the ctest run fails.
void check(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error("user guide example failed: " + what);
}

std::string text(double value, const char* format) {
  char buffer[32];
  std::snprintf(buffer, sizeof buffer, format, value);
  return buffer;
}

/// The errors of one kind, one per mesh.
struct Errors {
  std::string name;
  std::vector<double> values;
};

/// Prints the errors on each mesh with the order of convergence between a mesh and the one before, log2 of the ratio
/// of the errors since h is halved, and returns the last order of each kind of error.
std::vector<double> report(const std::vector<int>& cells, const std::vector<Errors>& errors) {
  std::vector<double> orders(errors.size(), 0.0);
  for (std::size_t m = 0; m < cells.size(); ++m) {
    cout << "  " << cells[m] << " cells:";
    for (std::size_t e = 0; e < errors.size(); ++e) {
      cout << (e ? ", " : " ") << errors[e].name << " " << text(errors[e].values[m], "%.2e");
      if (m > 0) {
        orders[e] = std::log2(errors[e].values[m - 1] / errors[e].values[m]);
        cout << " (order " << text(orders[e], "%.2f") << ")";
      }
    }
    cout << "\n";
  }
  return orders;
}

/// `count` directions, evenly spaced in angle from the axis z to its opposite, in a half-plane that contains z.
fe::PointMatrix<T, 3> arc(int count) {
  fe::PointMatrix<T, 3> e(3, count);
  for (int j = 0; j < count; ++j) {
    const double angle = pi * j / (count - 1);
    e.col(j) << std::sin(angle) * 0.6, std::sin(angle) * 0.8, std::cos(angle);
  }
  return e;
}

// ---------------------------------------------------------------------------------------------------------------------
// Tutorial 11, docs/tutorials/boundary-elements/rigid-sphere.md: a rigid sphere in water
// ---------------------------------------------------------------------------------------------------------------------

void rigid_sphere() {
  cout << "\n--- 41.2 a rigid sphere in water ---\n";
  // k = pi: without the equations of Burton and Miller, the problem has no unique solution at this frequency.
  const fe::test::LayeredBody<3> series({1}, {{}, {pi, 1000}}, fe::test::Core::rigid, {0, 0, 1});
  const auto exact = [&](const fe::PointsIn<T, 3>& points, fe::MatrixOut<C> p) {
    for (fe::Index q = 0; q < points.cols(); ++q) p(0, q) = series.trace(0, points.col(q)).first;
  };
  const fe::PointMatrix<T, 3> directions = arc(37);
  for (const int order : {1, 2}) {
    Errors surface{"p", {}}, far_zone{"far field", {}};
    std::vector<int> cells;
    for (const int level : order == 1 ? std::vector<int>{1, 2, 3, 4} : std::vector<int>{1, 2, 3}) {
      const fe::Mesh<T, 2, 3> sphere = unit_sphere(level);  // 32, 128, 512 and 2048 curved triangles

      // Water at 750 Hz around the sphere, lit by a plane wave: k = pi.
      const fe::BemModel<T, 3> model({fe::Medium<C>::acoustic(0, 750, 1500, 1000), fe::Medium<C>::rigid(1)},
                                     {{&sphere, 1, 0}});
      const fe::AcousticPlaneWave<T, 3> wave(1, 0, {0, 0, 1});
      fe::AcousticOptions acoustic_options;
      acoustic_options.order = order;  // P1, then P2
      const fe::AcousticFormulation acoustics(model, {&wave}, acoustic_options);

      fe::MatrixOptions options;
      options.threads = max_threads;
      fe::DenseMatrix<C> A;
      fe::assemble(acoustics.op(), A, options);
      fe::Matrix<C> x;
      acoustics.right_sides(x);
      const fe::Decomposition<C> lu(std::move(A), fe::Factorization::lu, options);
      lu.solve(x, options.threads);

      // The pressure on the sphere, in the L2 norm, and the far field in 37 directions from z to -z.
      const fe::FunctionSpace<T, 2, 3>& space = *acoustics.op().trial(0).space;
      surface.values.push_back(
          fe::error_norm(space, x.col(0), fe::Operator::value, sphere, exact, 2 * order + 4));
      fe::Matrix<C> far(directions.cols(), 1);
      acoustics.far_field(x, directions, far);
      double largest = 0;
      for (fe::Index j = 0; j < directions.cols(); ++j)
        largest = std::max(largest, std::abs(far(j) - series.far_field(directions.col(j))));
      far_zone.values.push_back(largest);
      cells.push_back(static_cast<int>(sphere.num_cells()));
    }
    cout << "P" << order << ":\n";
    const std::vector<double> orders = report(cells, {surface, far_zone});
    check(std::abs(orders[0] - (order + 1)) < 0.4 && std::abs(orders[1] - (order + 2)) < 0.2, "orders, rigid sphere");
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// Tutorial 12, docs/tutorials/boundary-elements/coated-rod.md: a coated rod, in 2D
// ---------------------------------------------------------------------------------------------------------------------

void coated_rod() {
  cout << "\n--- 41.3 a coated rod, in 2D ---\n";
  // A grid of 31 x 31 points in the water, in the layer and in the rod.
  fe::PointMatrix<T, 2> points(2, 31 * 31);
  for (fe::Index j = 0; j < points.cols(); ++j) points.col(j) << 0.13 * double(j % 31) - 2, 0.13 * double(j / 31) - 2;
  Errors pressure{"p", {}}, derivative{"dp/dn", {}}, on_rod{"p on the rod", {}}, around{"p at the points", {}};
  std::vector<int> cells;
  for (const int n : {8, 16, 32, 64}) {
    // Water (0) around a rigid rod (2) of radius 0.5, with a layer (1) of a slower fluid up to the radius 1.
    const fe::Mesh<T, 1, 2> outer = circle(n), inner = circle(n, 0.5);  // curved lines of order 3
    const fe::BemModel<T, 2> model({fe::Medium<C>::acoustic(0, 500, 1500, 1000),
                                    fe::Medium<C>::acoustic(1, 500, 900, 1300), fe::Medium<C>::rigid(2)},
                                   {{&outer, 1, 0}, {&inner, 2, 1}});
    const fe::AcousticPlaneWave<T, 2> wave(1, 0, {1, 0});
    fe::AcousticOptions acoustic_options;
    acoustic_options.order = 2;
    const fe::AcousticFormulation acoustics(model, {&wave}, acoustic_options);

    // Three unknowns: p and dp/dn on the outer interface, and p on the rod. The block matrix has 3 x 3 blocks.
    fe::MatrixOptions options;
    options.threads = max_threads;
    fe::BlockMatrix<C> A;
    fe::assemble(acoustics.op(), A, {fe::Format::dense}, options);
    fe::Matrix<C> x;
    acoustics.right_sides(x);
    const fe::Decomposition<C> lu(std::move(A), fe::Factorization::lu, options);
    lu.solve(x, options.threads);

    const fe::test::LayeredBody<2> series(
        {0.5, 1}, {{}, {model.medium(1).wavenumber(), 1300}, {model.medium(0).wavenumber(), 1000}},
        fe::test::Core::rigid, {1, 0});
    // The error of an unknown, whose exact values are trace(point), on its interface.
    const auto error = [&](int unknown, const fe::Mesh<T, 1, 2>& mesh, auto&& trace) {
      const auto& op = acoustics.op();
      const auto exact = [&](const fe::PointsIn<T, 2>& y, fe::MatrixOut<C> values) {
        for (fe::Index q = 0; q < y.cols(); ++q) values(0, q) = trace(Eigen::Vector2d(y.col(q)));
      };
      return fe::error_norm(*op.trial(unknown).space,
                            x.col(0).segment(op.col_offset(unknown), op.col_size(unknown)), fe::Operator::value, mesh,
                            exact, 10);
    };
    pressure.values.push_back(error(0, outer, [&](const Eigen::Vector2d& y) { return series.trace(1, y).first; }));
    derivative.values.push_back(error(1, outer, [&](const Eigen::Vector2d& y) { return series.trace(1, y).second; }));
    on_rod.values.push_back(error(2, inner, [&](const Eigen::Vector2d& y) { return series.trace(0, y).first; }));

    // The pressure at the points, in the water and in the layer, and 0 in the rod.
    fe::Matrix<C> p(points.cols(), 1);
    fe::EvaluationOptions evaluation;
    evaluation.threads = max_threads;
    acoustics.pressure(x, points, p, evaluation);
    double largest = 0;
    for (fe::Index j = 0; j < points.cols(); ++j)
      largest = std::max(largest, std::abs(p(j) - series.pressure(points.col(j))));
    around.values.push_back(largest);
    cells.push_back(n);
  }
  const std::vector<double> orders = report(cells, {pressure, derivative, on_rod, around});
  check(std::abs(orders[0] - 3) < 0.1 && std::abs(orders[1] - 2) < 0.1 && std::abs(orders[2] - 3) < 0.1 &&
            orders[3] > 2.8,
        "orders, coated rod");
}

// ---------------------------------------------------------------------------------------------------------------------
// Tutorial 13, docs/tutorials/boundary-elements/glass-sphere.md: a sphere of glass
// ---------------------------------------------------------------------------------------------------------------------

constexpr double light = 299792458;  // m/s

void glass_sphere() {
  cout << "\n--- 41.4 a sphere of glass ---\n";
  const T k = 2;
  const C glass(2.25, 0.1);  // the relative permittivity
  const fe::test::LayeredSphere series({{1.0, glass}}, k);
  const fe::PointMatrix<T, 3> directions = arc(37);
  for (const int order : {0, 1}) {
    Errors electric{"eta J", {}}, magnetic{"M", {}}, far_zone{"far field", {}};
    std::vector<int> cells;
    for (const int level : order == 0 ? std::vector<int>{1, 2, 3} : std::vector<int>{0, 1, 2}) {
      const fe::Mesh<T, 2, 3> sphere = unit_sphere(level);
      const T frequency = k * light / (2 * pi);
      const fe::BemModel<T, 3> model(
          {fe::Medium<C>::electromagnetic(0, frequency, 1), fe::Medium<C>::electromagnetic(1, frequency, glass)},
          {{&sphere, 1, 0}});
      const fe::ElectromagneticPlaneWave<T> wave(1, 0, {0, 0, 1}, {1, 0, 0});
      fe::MaxwellOptions maxwell_options;
      maxwell_options.order = order;  // RT_0, then RT_1
      const fe::MaxwellFormulation maxwell(model, {&wave}, maxwell_options);

      fe::MatrixOptions options;
      options.threads = max_threads;
      fe::BlockMatrix<C> Z;
      fe::assemble(maxwell.op(), Z, {fe::Format::dense}, options);
      fe::Matrix<C> x;
      maxwell.right_sides(x);
      const fe::Decomposition<C> lu(std::move(Z), fe::Factorization::lu, options);
      lu.solve(x, options.threads);

      // The currents on the sphere: eta J, with the impedance eta of the vacuum, has the unit of M.
      const auto& op = maxwell.op();
      const fe::FunctionSpace<T, 2, 3>& space = *op.trial(0).space;  // both currents are in this space
      const fe::Vector<C> J = model.medium(0).impedance() * x.col(0).segment(op.col_offset(0), op.col_size(0));
      const auto exact_J = [&](const fe::PointsIn<T, 3>& y, fe::MatrixOut<C> values) {
        for (fe::Index q = 0; q < y.cols(); ++q) values.col(q) = series.currents(y.col(q)).first;
      };
      const auto exact_M = [&](const fe::PointsIn<T, 3>& y, fe::MatrixOut<C> values) {
        for (fe::Index q = 0; q < y.cols(); ++q) values.col(q) = series.currents(y.col(q)).second;
      };
      electric.values.push_back(fe::error_norm(space, J, fe::Operator::value, sphere, exact_J, 2 * order + 6));
      magnetic.values.push_back(fe::error_norm(space, x.col(0).segment(op.col_offset(1), op.col_size(1)),
                                               fe::Operator::value, sphere, exact_M, 2 * order + 6));

      // The far field, 3 rows per direction.
      fe::Matrix<C> far(3 * directions.cols(), 1);
      maxwell.far_field(x, directions, far);
      double largest = 0;
      for (fe::Index j = 0; j < directions.cols(); ++j)
        largest = std::max(largest, (far.col(0).segment<3>(3 * j) - series.far_field(directions.col(j))).norm());
      far_zone.values.push_back(largest);
      cells.push_back(static_cast<int>(sphere.num_cells()));
    }
    cout << "RT_" << order << ":\n";
    const std::vector<double> orders = report(cells, {electric, magnetic, far_zone});
    check(std::abs(orders[0] - (order + 1)) < 0.1 && std::abs(orders[1] - (order + 1)) < 0.1 && orders[2] > 3,
          "orders, sphere of glass");
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// Tutorial 14, docs/tutorials/boundary-elements/coated-conductor.md: a conductor with an absorbing coat
// ---------------------------------------------------------------------------------------------------------------------

void coated_conductor() {
  cout << "\n--- 41.5 a conductor with an absorbing coat ---\n";
  const T k = 3, radius = 0.8;
  const C epsilon(2, 1), mu(2, 1);  // relative to the vacuum
  // The radar cross-section 4 pi |E_far|^2 in the direction of the source, with the coat and without it.
  const auto cross_section = [](const Eigen::Vector3cd& far) { return 4 * pi * far.squaredNorm(); };
  const fe::test::LayeredSphere coated({{radius, 1}, {1, epsilon, mu}}, k, true), bare({{1, 1}}, k, true);
  const double exact = cross_section(coated.far_field({0, 0, -1}));
  cout << "exact cross-section " << text(exact, "%.5f") << ", without the coat "
       << text(cross_section(bare.far_field({0, 0, -1})), "%.5f") << "\n";
  Errors error{"cross-section", {}};
  std::vector<int> cells;
  for (const int level : {2, 3}) {
    const fe::Mesh<T, 2, 3> outer = unit_sphere(level), inner = unit_sphere(level, radius);
    const T frequency = k * light / (2 * pi);
    const fe::BemModel<T, 3> model({fe::Medium<C>::electromagnetic(0, frequency, 1),
                                    fe::Medium<C>::electromagnetic(1, frequency, epsilon, mu),
                                    fe::Medium<C>::perfect_conductor(2)},
                                   {{&outer, 1, 0}, {&inner, 2, 1}});

    // Waves from 8 directions, each with two polarizations: 16 sources, whose ids are 0 to 15.
    fe::PointMatrix<T, 3> back(3, 8);  // the directions towards the sources
    std::vector<fe::ElectromagneticPlaneWave<T>> waves;
    for (int j = 0; j < 8; ++j) {
      const Eigen::Vector3d d(std::sin(pi * j / 8), 0, std::cos(pi * j / 8)), y(0, 1, 0);
      back.col(j) = -d;
      waves.emplace_back(2 * j, 0, d, y.cast<C>());
      waves.emplace_back(2 * j + 1, 0, d, y.cross(d).cast<C>());
    }
    std::vector<const fe::ElectromagneticSource<T>*> sources;
    for (const auto& wave : waves) sources.push_back(&wave);
    const fe::MaxwellFormulation maxwell(model, sources);

    // J and M on the outer interface and J on the conductor: 3 x 3 blocks, each an H-matrix.
    fe::MatrixOptions options;
    options.threads = max_threads;
    options.hierarchical.tolerance = 1e-4;
    fe::BlockMatrix<C> Z;
    fe::assemble(maxwell.op(), Z, {fe::Format::hierarchical}, options);

    // GMRES on the 16 sources together, with an H-LU at 1e-2 as its preconditioner.
    fe::MatrixOptions coarse = options;
    coarse.hierarchical.tolerance = 1e-2;
    const fe::Decomposition<C> M(Z.copy(), fe::Factorization::lu, coarse);
    fe::Matrix<C> b, x;
    maxwell.right_sides(b);
    x.setZero(b.rows(), b.cols());
    fe::GmresOptions iterations;
    iterations.tolerance = 1e-6;
    iterations.threads = max_threads;
    const std::vector<fe::GmresResult> results = fe::gmres(Z, b, x, &M, iterations);

    // The far field of every source in every direction, and the cross-section of each source in its own direction.
    fe::Matrix<C> far(3 * back.cols(), x.cols());
    maxwell.far_field(x, back, far);
    double largest = 0;
    int most = 0;
    for (const auto& wave : waves) {
      const int column = maxwell.column(wave.id());
      const double sigma = cross_section(far.col(column).segment<3>(3 * (wave.id() / 2)));
      largest = std::max(largest, std::abs(sigma / exact - 1));
      const fe::GmresResult& result = results[static_cast<std::size_t>(column)];
      check(result.converged, "GMRES, coated conductor");
      most = std::max(most, result.iterations);
    }
    cout << "  " << x.rows() << " unknowns, at most " << most << " iterations\n";
    error.values.push_back(largest);
    cells.push_back(static_cast<int>(outer.num_cells() + inner.num_cells()));
  }
  const std::vector<double> orders = report(cells, {error});
  check(orders[0] > 3 && error.values[1] < 0.03, "cross-section, coated conductor");
}

}  // namespace

int main() {
  try {
    rigid_sphere();
    coated_rod();
    glass_sphere();
    coated_conductor();
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
  cout << "\nall scattering examples passed\n";
  return 0;
}
