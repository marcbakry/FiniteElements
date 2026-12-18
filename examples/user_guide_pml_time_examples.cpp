// Tutorial 10 of the guide (docs/tutorials/finite-elements/pml-time-domain.md), compiled and run: a pulse through a
// lens, with perfectly matched layers (PMLs) in the time domain, for the wave equation and then for Maxwell's
// equations. The printed values are those quoted in the guide, and they are also checked, so that the ctest run fails
// if one changes. Built as the target fe_user_guide_pml_time_examples (options FE_BUILD_EXAMPLES and
// FE_ENABLE_ASSEMBLY) and run by ctest as UserGuidePmlTimeExamples. The blocks of the page, put together, are this
// program without its checks, with the header lens_mesh.hpp: when one changes, change the other too.
#include <fe/fe.hpp>

#include <Eigen/SparseCholesky>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include "lens_mesh.hpp"

using Vector = fe::Vector<double>;
using Sparse = Eigen::SparseMatrix<double, Eigen::RowMajor>;  // stored by rows, for fast products with a vector
const double pi = 3.14159265358979323846;

/// The incident wave g(t - x): a few oscillations in a Gaussian envelope, which travel along x at the speed 1.
struct Pulse {
  double omega;         // the angular frequency, equal to the wavenumber since the speed is 1
  double width = 0.1;   // the width of the envelope
  double delay = 0.5;   // the time when the middle of the pulse is at x = 0

  double value(double t) const {
    const double s = t - delay, a = s / width;
    return std::exp(-a * a / 2) * std::cos(omega * s);
  }
  double second_derivative(double t) const {
    const double s = t - delay, a = s / width;
    return std::exp(-a * a / 2) * (((a * a - 1) / (width * width) - omega * omega) * std::cos(omega * s) +
                                   2 * a * omega / width * std::sin(omega * s));
  }
};

/// The absorption of the layers of the given width around the unit square.
struct Layers {
  double width;
  double sigma0;  // the absorption at the outer boundary

  /// sigma(x): 0 for 0 <= x <= 1, and a parabola in the layers.
  double sigma(double x) const {
    const double depth = std::max({0.0, -x, x - 1}) / width;  // from 0 to 1 across a layer
    return sigma0 * depth * depth;
  }
};

/// A coefficient of the layers for the forms: the number f(sigma_x, sigma_y) at each point.
template <class F>
auto number(const Layers& layers, F f) {
  return [layers, f](fe::PointsIn<double, 2> x, fe::MatrixOut<double> c) {
    for (fe::Index q = 0; q < x.cols(); ++q) c(0, q) = f(layers.sigma(x(0, q)), layers.sigma(x(1, q)));
  };
}

/// The same for the matrix diag(f(sigma_x, sigma_y), f(sigma_y, sigma_x)), column by column.
template <class F>
auto matrix(const Layers& layers, F f) {
  return fe::tensor([layers, f](fe::PointsIn<double, 2> x, fe::MatrixOut<double> c) {
    for (fe::Index q = 0; q < x.cols(); ++q) {
      const double sx = layers.sigma(x(0, q)), sy = layers.sigma(x(1, q));
      c(0, q) = f(sx, sy);
      c(3, q) = f(sy, sx);
    }
  });
}

/// The matrix of a bilinear form.
template <class Form>
Sparse assembled(const Form& form) {
  Sparse A;
  fe::assemble(form, A);
  return A;
}

/// 1 for each unknown, and 0 for those of the outer boundary, where the field is zero.
Vector free_unknowns(const fe::FunctionSpace<double, 2>& V) {
  Vector free = Vector::Ones(V.num_dofs());
  for (const fe::Index j : V.boundary_dofs()) free(j) = 0;
  return free;
}

/// The largest stable step of the scheme, 2 / omega_max, where omega_max^2 is the largest eigenvalue of the operator
/// `apply` (the inverse of the mass matrix times the stiffness matrix), found by power iterations.
template <class Operator>
double largest_step(const Operator& apply, const Vector& free) {
  Vector x = Vector::Random(free.size()).cwiseProduct(free).normalized();
  double eigenvalue = 0;
  for (int i = 0; i < 100; ++i) {
    x = apply(x);
    eigenvalue = x.norm();
    x /= eigenvalue;
  }
  return 2 / std::sqrt(eigenvalue);
}

/// What the program observes during a simulation, from the scattered field: the total field at the focus, its Fourier
/// transform at the frequency of the pulse, the size of the scattered field, and files for ParaView.
class Observer {
 public:
  /// Writes the files name_0.vtu, name_1.vtu, ... if the name is not empty.
  Observer(const fe::FunctionSpace<double, 2>& V, const Lens& lens, const Pulse& pulse, const std::string& name)
      : V_(&V), pulse_(pulse), focus_(lens.focus), name_(name) {
    // The last component of the field at the focus is the product of `probe_` with the unknowns: a linear form on the
    // vertices of the mesh, where a rule has one point of weight 1, with a datum that is zero at the other vertices
    const fe::DerivedMesh<double, 0, 2> vertices = fe::entities<0>(V.mesh());
    auto form = fe::linear_form<double>(V, 0);
    form.add(fe::Operator::value, vertices, [&lens](fe::PointsIn<double, 2> x, fe::MatrixOut<double> f) {
      for (fe::Index q = 0; q < x.cols(); ++q)
        f(f.rows() - 1, q) = (x.col(q) - Eigen::Vector2d(lens.focus, 0.5)).norm() < 1e-9 ? 1 : 0;
    });
    fe::assemble(form, probe_);
  }

  /// To be called after each step: u is the scattered field at the time t.
  void observe(const Vector& u, double t, double dt) {
    const double incident = pulse_.value(t - focus_), total = probe_.col(0).dot(u) + incident;
    if (std::abs(total) > peak) {
      peak = std::abs(total);
      peak_time = t;
    }
    const std::complex<double> wave = std::polar(dt, pulse_.omega * t);  // exp(i omega t) dt
    transform_ += total * wave;
    incident_transform_ += incident * wave;

    // Every 0.2, at the closest step
    if (t < frame_interval * static_cast<double>(remaining.size()) - dt / 2) return;
    fe::Matrix<double> field = fe::node_values(*V_, u);  // one column per node
    remaining.push_back(field.colwise().norm().maxCoeff());
    if (name_.empty()) return;
    const fe::PointMatrix<double, 2>& nodes = V_->mesh().nodes();
    for (fe::Index j = 0; j < nodes.cols(); ++j) field(field.rows() - 1, j) += pulse_.value(t - nodes(0, j));
    fe::write_mesh(V_->mesh(), name_ + "_" + std::to_string(remaining.size() - 1) + ".vtu", {{"total field", field}});
  }

  /// The amplitude at the focus for the frequency of the pulse, relative to the incident wave.
  double amplitude() const { return std::abs(transform_) / std::abs(incident_transform_); }

  static constexpr double frame_interval = 0.2;  // the time between two files
  double peak = 0, peak_time = 0;                // the largest total field at the focus, and its time
  std::vector<double> remaining;                 // the largest scattered field, every 0.2

 private:
  const fe::FunctionSpace<double, 2>* V_;
  Pulse pulse_;
  double focus_;
  std::string name_;
  fe::Matrix<double> probe_;
  std::complex<double> transform_ = 0, incident_transform_ = 0;
};

/// Part one: the wave equation, for the scattered field in Q_order, up to the time `duration`.
Observer solve_wave(const fe::Mesh<double, 2>& mesh, const Lens& lens, const Layers& layers, const Pulse& pulse,
                    int order, double duration, const std::string& name = "") {
  // u and v = du/dt are in V, with their unknowns at the Gauss-Lobatto points; phi is a vector field with its unknowns
  // at the Gauss points of the cells
  fe::SpaceOptions lobatto, gauss;
  lobatto.element.nodes = fe::NodeFamily::gauss_lobatto;
  gauss.element.nodes = fe::NodeFamily::gauss;
  const fe::FunctionSpace<double, 2> V(mesh, fe::Family::Lagrange, order, lobatto);
  const fe::FunctionSpace<double, 2> points(mesh, fe::Family::DG_points, order, gauss);
  const fe::ProductSpace<double, 2> U({{&V}}), Phi({{&points, 2}});

  // ---- The matrices of u that are diagonal: the integral of each basis function times a coefficient ----
  const double contrast = lens.index * lens.index - 1;  // nu^2 - 1
  auto lumped = fe::linear_form<double>(V, 2 * order + 2, 3);
  lumped.add(fe::Operator::value, mesh, 1.0)
      .add(fe::Operator::value, mesh, contrast, {glass})
      .add(fe::Operator::value, mesh, number(layers, [](double sx, double sy) { return sx + sy; }), {layer}, 1)
      .add(fe::Operator::value, mesh, number(layers, [](double sx, double sy) { return sx * sy; }), {layer}, 2);
  fe::Matrix<double> diagonals;
  fe::assemble(lumped, diagonals);
  const Vector mass = diagonals.col(0), sum = diagonals.col(1), product = diagonals.col(2);

  // ---- The other matrices ----
  // With the degree 2 order + 1, the rule of a cell is made of the Gauss points of phi, so the matrices between two
  // functions of Phi are diagonal
  const int degree = 2 * order + 1;
  auto stiffness = fe::bilinear_form<double>(V, V, degree);
  stiffness.add(fe::Operator::grad, fe::Operator::grad, mesh);
  auto coupling = fe::bilinear_form<double>(U, Phi, degree);  // phi . grad w
  coupling.add(0, fe::Operator::grad, 0, fe::Operator::value, mesh, 1.0, {layer});
  auto exchange = fe::bilinear_form<double>(Phi, U, degree);  // (Gamma grad u) . psi
  exchange.add(0, fe::Operator::value, 0, fe::Operator::grad, mesh,
               matrix(layers, [](double sx, double sy) { return sy - sx; }), {layer});
  auto phi_mass = fe::bilinear_form<double>(Phi, Phi, degree);
  phi_mass.add(0, fe::Operator::value, 0, fe::Operator::value, mesh);
  auto phi_decay = fe::bilinear_form<double>(Phi, Phi, degree);  // (Sigma phi) . psi
  phi_decay.add(0, fe::Operator::value, 0, fe::Operator::value, mesh,
                matrix(layers, [](double sx, double) { return sx; }), {layer});
  const Sparse K = assembled(stiffness), G = assembled(coupling), N = assembled(exchange);
  const Vector M_phi = assembled(phi_mass).diagonal(), S_phi = assembled(phi_decay).diagonal();

  // ---- The time step ----
  const Vector free = free_unknowns(V);
  const Vector inverse_mass = free.cwiseQuotient(mass);
  const double limit = largest_step([&](const Vector& x) { return Vector((K * x).cwiseProduct(inverse_mass)); }, free);
  const int steps = static_cast<int>(std::ceil(duration / (0.9 * limit)));
  const double dt = duration / steps;

  // ---- The source, at the time t ----
  double t = 0;
  auto source = fe::linear_form<double>(V, 2 * order + 2);
  source.add(fe::Operator::value, mesh, [&t, &pulse, contrast](fe::PointsIn<double, 2> x, fe::MatrixOut<double> f) {
    for (fe::Index q = 0; q < x.cols(); ++q) f(0, q) = -contrast * pulse.second_derivative(t - x(0, q));
  }, {glass});

  // ---- The scheme ----
  const Vector v_divisor = free.cwiseQuotient(mass + dt * sum);  // zero on the outer boundary, where v = 0
  const Vector phi_divisor = (M_phi + dt * S_phi).cwiseInverse();
  Vector u = Vector::Zero(V.num_dofs()), v = u, phi = Vector::Zero(Phi.num_dofs()), r;
  fe::Matrix<double> f;
  Observer observer(V, lens, pulse, name);
  for (int i = 0; i < steps; ++i) {
    t = i * dt;
    f.setZero();  // assemble adds to a matrix that is not empty
    fe::assemble(source, f);
    // v at the new time, from the forces at the old one
    r = f.col(0) - product.cwiseProduct(u);
    r.noalias() -= K * u;
    r.noalias() -= G * phi;
    v = (mass.cwiseProduct(v) + dt * r).cwiseProduct(v_divisor);
    // u at the new time, from the new v
    u += dt * v;
    // phi at the new time, from the new u
    r.noalias() = N * u;
    phi = (M_phi.cwiseProduct(phi) + dt * r).cwiseProduct(phi_divisor);
    observer.observe(u, t + dt, dt);
  }
  std::printf("%lld unknowns for u, %d steps of %.2e\n", static_cast<long long>(V.num_dofs()), steps, dt);
  return observer;
}

/// Part two: Maxwell's equations, for the scattered electric field in N1 of the given order, up to the time `duration`.
Observer solve_maxwell(const fe::Mesh<double, 2>& mesh, const Lens& lens, const Layers& layers, const Pulse& pulse,
                       int order, double duration, const std::string& name = "") {
  // E is in V, H in Q, and the auxiliary field F of the layers has its unknowns at Gauss points. With the map l2_piola,
  // Q contains the curls of V.
  fe::SpaceOptions gauss, piola;
  gauss.element.nodes = fe::NodeFamily::gauss;
  piola.element.nodes = fe::NodeFamily::gauss;
  piola.l2_piola = true;
  const fe::FunctionSpace<double, 2> V(mesh, fe::Family::N1, order);
  const fe::FunctionSpace<double, 2> Q(mesh, fe::Family::DG_points, order, piola);
  const fe::FunctionSpace<double, 2> points(mesh, fe::Family::DG_points, order + 1, gauss);
  const fe::ProductSpace<double, 2> E_space({{&V}}), F_space({{&points, 2}});

  // ---- The mass matrix of E, which is not diagonal: its decomposition serves at every step ----
  const double contrast = lens.index * lens.index - 1;  // nu^2 - 1
  auto mass = fe::bilinear_form<double>(V, V, 2 * order + 4);
  mass.add(fe::Operator::value, fe::Operator::value, mesh)
      .add(fe::Operator::value, fe::Operator::value, mesh, contrast, {glass});
  fe::AffineConstraints<double> conductor(V.num_dofs());  // E x n = 0 on the outer boundary
  fe::constrain_trace(conductor, V);
  conductor.close();
  Eigen::SparseMatrix<double> M;
  fe::assemble(mass, conductor, fe::ConstraintMethod::elimination, M);
  const Eigen::SimplicialLLT<Eigen::SparseMatrix<double>> llt(M);

  // ---- The matrices of H: diagonal, except that of the curl ----
  auto curl = fe::bilinear_form<double>(Q, V, 2 * order + 1);
  curl.add(fe::Operator::value, fe::Operator::curl, mesh);
  auto h_mass = fe::bilinear_form<double>(Q, Q, 2 * order + 1);
  h_mass.add(fe::Operator::value, fe::Operator::value, mesh);
  auto h_sum = fe::bilinear_form<double>(Q, Q, 2 * order + 1);
  h_sum.add(fe::Operator::value, fe::Operator::value, mesh,
            number(layers, [](double sx, double sy) { return sx + sy; }), {layer});
  auto h_product = fe::bilinear_form<double>(Q, Q, 2 * order + 1);
  h_product.add(fe::Operator::value, fe::Operator::value, mesh,
                number(layers, [](double sx, double sy) { return sx * sy; }), {layer});
  const Sparse R = assembled(curl), R_transpose = R.transpose();
  const Vector M_h = assembled(h_mass).diagonal(), sum = assembled(h_sum).diagonal();
  const Vector product = assembled(h_product).diagonal();

  // ---- The matrices of F ----
  const int degree = 2 * order + 3;
  auto coupling = fe::bilinear_form<double>(E_space, F_space, degree);  // (Gamma F) . V
  coupling.add(0, fe::Operator::value, 0, fe::Operator::value, mesh,
               matrix(layers, [](double sx, double sy) { return sy - sx; }), {layer});
  auto values = fe::bilinear_form<double>(F_space, E_space, degree);  // E . W
  values.add(0, fe::Operator::value, 0, fe::Operator::value, mesh, 1.0, {layer});
  auto f_mass = fe::bilinear_form<double>(F_space, F_space, degree);
  f_mass.add(0, fe::Operator::value, 0, fe::Operator::value, mesh);
  auto f_decay = fe::bilinear_form<double>(F_space, F_space, degree);  // (Sigma F) . W
  f_decay.add(0, fe::Operator::value, 0, fe::Operator::value, mesh,
              matrix(layers, [](double sx, double) { return sx; }), {layer});
  const Sparse G = assembled(coupling), N = assembled(values);
  const Vector M_f = assembled(f_mass).diagonal(), S_f = assembled(f_decay).diagonal();

  // ---- The time step ----
  const Vector free = free_unknowns(V);
  const auto curl_curl = [&](const Vector& x) {
    const Vector h = (R * x).cwiseQuotient(M_h);
    return Vector(llt.solve((R_transpose * h).cwiseProduct(free)));
  };
  const int steps = static_cast<int>(std::ceil(duration / (0.9 * largest_step(curl_curl, free))));
  const double dt = duration / steps;

  // ---- The source: its mean between the times t and t + dt ----
  double t = 0;
  auto source = fe::linear_form<double>(V, 2 * order + 4);
  source.add(fe::Operator::value, mesh, [&t, &pulse, contrast, dt](fe::PointsIn<double, 2> x, fe::MatrixOut<double> f) {
    for (fe::Index q = 0; q < x.cols(); ++q)
      f(1, q) = -contrast * (pulse.value(t + dt - x(0, q)) - pulse.value(t - x(0, q))) / dt;  // along e_y
  }, {glass});

  // ---- The scheme ----
  const Vector h_divisor = (M_h + dt * sum).cwiseInverse(), f_divisor = (M_f + dt * S_f).cwiseInverse();
  Vector E = Vector::Zero(V.num_dofs()), H = Vector::Zero(Q.num_dofs()), P = H, F = Vector::Zero(F_space.num_dofs());
  Vector r, change;
  fe::Matrix<double> f;
  Observer observer(V, lens, pulse, name);
  for (int i = 0; i < steps; ++i) {
    t = i * dt;
    f.setZero();  // assemble adds to a matrix that is not empty
    fe::assemble(source, f);
    // E at the new time, from the old H and F
    r = f.col(0);
    r.noalias() += R_transpose * H;
    r.noalias() -= G * F;
    change = dt * llt.solve(r.cwiseProduct(free));
    E += change;
    // F at the new time, from the change of E
    r.noalias() = N * change;
    F = (M_f.cwiseProduct(F) + r).cwiseProduct(f_divisor);
    // H at the new time, from the new E, and P, the integral of H in time
    r.noalias() = R * E;
    r += product.cwiseProduct(P);
    H = (M_h.cwiseProduct(H) - dt * r).cwiseProduct(h_divisor);
    P += dt * H;
    observer.observe(E, t + dt, dt);
  }
  std::printf("%lld unknowns for E, %d steps of %.2e\n", static_cast<long long>(V.num_dofs()), steps, dt);
  return observer;
}

void print(const Observer& result) {
  std::printf("  at the focus: amplitude %.3f at the frequency of the pulse, peak %.3f at t = %.2f\n",
              result.amplitude(), result.peak, result.peak_time);
  std::printf("  largest scattered field at t = 1, 2, 3 and 4: %.1e, %.1e, %.1e, %.1e\n", result.remaining[5],
              result.remaining[10], result.remaining[15], result.remaining[20]);
}

/// Stops the program if a result quoted in the guide is wrong, so that the ctest run fails.
void check(bool ok, const std::string& what) {
  if (ok) return;
  std::cerr << "user guide example failed: " << what << "\n";
  std::exit(1);
}

int main() {
  const double wavelength = 0.1, duration = 4;
  const Pulse pulse{2 * pi / wavelength};
  const Lens lens;
  const int n = 20;  // 20 x 20 cells in the square

  // `rows` rows of cells in the layers, with the absorption that gives the reflection R at normal incidence
  const auto make_layers = [&](int rows, double R) {
    const double width = double(rows) / n;
    return Layers{width, -3 * std::log(R) / (2 * width)};
  };
  const fe::Mesh<double, 2> mesh = lens_mesh(lens, n, 2, 4, 0.35);  // layers of one wavelength, cells of order 4

  std::printf("Wave equation, order 5\n");
  const Observer wave = solve_wave(mesh, lens, make_layers(2, 1e-4), pulse, 5, duration, "guide_pulse_wave");
  print(wave);
  std::printf("The same with layers of 4 rows of cells\n");
  const fe::Mesh<double, 2> wide = lens_mesh(lens, n, 4, 4, 0.35);
  const Observer wide_layers = solve_wave(wide, lens, make_layers(4, 1e-4), pulse, 5, duration);
  print(wide_layers);
  std::printf("The same without absorption\n");
  const Observer mirror = solve_wave(mesh, lens, make_layers(2, 1), pulse, 5, duration);
  print(mirror);
  std::printf("Maxwell's equations, order 4\n");
  const Observer maxwell = solve_maxwell(mesh, lens, make_layers(2, 1e-4), pulse, 4, duration, "guide_pulse_maxwell");
  print(maxwell);

  // Tutorial 9 gives 2.839 and 2.694 at this frequency
  check(std::abs(wave.amplitude() - 2.839) < 0.03 && std::abs(maxwell.amplitude() - 2.694) < 0.01, "the amplitudes");
  check(std::abs(wide_layers.amplitude() - wave.amplitude()) < 0.002, "the width of the layers");
  check(wave.remaining[20] < 0.05 && maxwell.remaining[20] < 0.01 && mirror.remaining[20] > 0.5, "the layers");
  return 0;
}
