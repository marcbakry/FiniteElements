// Every snippet of the sections of docs/user_guide.md on module bem (section 40), compiled and run; the printed values are
// those quoted in the guide, and each result is also checked, so that the ctest run fails if one changes. Built as the
// target fe_user_guide_bem_examples (options FE_BUILD_EXAMPLES and FE_ENABLE_BEM) and run by ctest as
// UserGuideBemExamples. When a snippet of the guide changes, change it here too.
#include <fe/fe.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using std::cout;

namespace {

using T = double;
using C = std::complex<double>;
constexpr double pi = 3.14159265358979323846;

/// Throws if a result quoted in the guide is wrong, so that the ctest run fails.
void check(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error("user guide example failed: " + what);
}

std::string text(double value, const char* format = "%.6g") {
  char buffer[48];
  std::snprintf(buffer, sizeof buffer, format, value);
  return buffer;
}

/// The sphere of radius `radius`: the octahedron refined `levels` times, curved triangles of order 2 with their nodes on
/// the sphere, oriented outwards (the helper of the guide's examples; any mesh of a sphere would do, such as one read
/// from a file).
fe::Mesh<T, 2, 3> unit_sphere(int levels, double radius = 1) {
  std::vector<std::array<Eigen::Vector3d, 3>> flat;
  for (int sx = 0; sx < 2; ++sx)
    for (int sy = 0; sy < 2; ++sy)
      for (int sz = 0; sz < 2; ++sz) {
        Eigen::Vector3d a = Eigen::Vector3d::Zero(), b = a, c = a;
        a(0) = sx ? -1 : 1, b(1) = sy ? -1 : 1, c(2) = sz ? -1 : 1;
        if ((sx + sy + sz) % 2 == 1) std::swap(b, c);
        flat.push_back({a, b, c});
      }
  for (int level = 0; level < levels; ++level) {
    std::vector<std::array<Eigen::Vector3d, 3>> finer;
    for (const auto& t : flat) {
      const Eigen::Vector3d ab = (t[0] + t[1]).normalized(), bc = (t[1] + t[2]).normalized(),
                            ca = (t[2] + t[0]).normalized();
      finer.push_back({t[0], ab, ca});
      finer.push_back({ab, t[1], bc});
      finer.push_back({ca, bc, t[2]});
      finer.push_back({ab, bc, ca});
    }
    flat = finer;
  }
  const fe::ElementKey key{fe::Family::Lagrange, fe::Shape::triangle, 2, {}};
  const fe::PointMatrix<T, 2> ref = fe::ScalarElement<T, 2>(key).dof_points();
  std::map<std::array<long long, 3>, fe::Index> index;
  std::vector<Eigen::Vector3d> nodes;
  fe::IndexMatrix cells(ref.cols(), static_cast<fe::Index>(flat.size()));
  for (std::size_t c = 0; c < flat.size(); ++c)
    for (fe::Index k = 0; k < ref.cols(); ++k) {
      const Eigen::Vector3d x =
          (flat[c][0] + ref(0, k) * (flat[c][1] - flat[c][0]) + ref(1, k) * (flat[c][2] - flat[c][0])).normalized();
      const std::array<long long, 3> id{std::llround(x(0) * 1e9), std::llround(x(1) * 1e9), std::llround(x(2) * 1e9)};
      const auto it = index.emplace(id, static_cast<fe::Index>(nodes.size()));
      if (it.second) nodes.push_back(x);
      cells(k, static_cast<fe::Index>(c)) = it.first->second;
    }
  fe::PointMatrix<T, 3> coordinates(3, static_cast<fe::Index>(nodes.size()));
  for (std::size_t k = 0; k < nodes.size(); ++k) coordinates.col(static_cast<fe::Index>(k)) = radius * nodes[k];
  fe::Mesh<T, 2, 3> mesh(std::move(coordinates));
  mesh.add_cells(key, cells);
  return mesh;
}

/// <A u, u> / <M u, u>.
template <class S>
S quotient(const fe::Matrix<S>& A, const fe::Matrix<T>& M, const fe::Vector<T>& u) {
  return u.cast<S>().dot(A * u.cast<S>()) / u.dot(M * u);
}

// ---------------------------------------------------------------------------------------------------------------------
// Section 40.2: media and models
// ---------------------------------------------------------------------------------------------------------------------

void media(const fe::Mesh<T, 2, 3>& sphere) {
  cout << "--- 40.2 media and models\n";
  const fe::Medium<C> water = fe::Medium<C>::acoustic(0, 1500, 1500, 1000);  // id, Hz, m/s, kg/m^3
  const fe::Medium<C> glass = fe::Medium<C>::electromagnetic(2, 3e8, 2.25);   // id, Hz, relative permittivity
  cout << "water: k = " << text(water.wavenumber().real()) << ", impedance " << text(water.impedance().real())
       << "; glass at 300 MHz: k = " << text(glass.wavenumber().real()) << ", impedance "
       << text(glass.impedance().real()) << "\n";
  const double c0 = 1 / std::sqrt(fe::constants::vacuum_permittivity * fe::constants::vacuum_permeability);
  check(std::abs(water.wavenumber() - C(2 * pi)) < 1e-12 &&
            std::abs(glass.wavenumber().real() - 1.5 * 2 * pi * 3e8 / c0) < 1e-12,
        "media");

  // A rigid sphere in water: the normals of the mesh point out of the ball, into the water, the outside medium.
  const fe::BemModel<T, 3> model({water, fe::Medium<C>::rigid(1)}, {{&sphere, 1, 0}});
  cout << "interfaces " << model.num_interfaces() << ", outside medium " << model.interface(0).outside
       << ", the ball has a field: " << model.medium(1).has_field() << "\n";
  check(model.find(sphere) == 0 && !model.medium(1).has_field(), "model");
}

// ---------------------------------------------------------------------------------------------------------------------
// Section 40.3: kernels
// ---------------------------------------------------------------------------------------------------------------------

/// A kernel of the user: the Helmholtz kernel above a sound-soft plane z = 0, G(x, y) - G(x, y*) with y* the image of y.
class SoftHalfSpace {
 public:
  using Scalar = C;
  explicit SoftHalfSpace(C k) : k_(k) {}
  int rows() const { return 1; }
  int cols() const { return 1; }
  fe::KernelInfo<T> info() const { return {fe::Singularity::weak, std::max(0.0, k_.imag()), true}; }
  void operator()(const fe::KernelPoints<T, 3>& p, fe::MatrixOut<C> values) const {
    // x - y* = (x1 - y1, x2 - y2, x3 + y3): its first rows from d, its last one a sum of two heights of the same sign.
    Eigen::Matrix3Xd e = p.d;
    e.row(2) = p.x.row(2) + p.y.row(2);
    const Eigen::ArrayXd r = p.d.colwise().norm().transpose().array();  // |x - y|, without cancellation
    const Eigen::ArrayXd s = e.colwise().norm().transpose().array();     // |x - y*|, without cancellation either
    const C ik = C(0, 1) * k_;
    values.row(0) = ((ik * r.cast<C>()).exp() / (4 * pi * r) - (ik * s.cast<C>()).exp() / (4 * pi * s)).matrix().transpose();
  }

 private:
  C k_;
};

void kernels() {
  cout << "--- 40.3 kernels\n";
  // One pair of points at distance 1, with normals: the parts of the Helmholtz kernel of k = 2.
  const Eigen::Vector3d x(0, 0, 1), y(0, 0, 0), nx(0, 0, 1), ny(0, 0, 1), d = x - y;
  const fe::KernelPoints<T, 3> p{x, y, nx, ny, d};
  fe::Matrix<C> g(1, 1), dny(1, 1), grad(3, 1);
  fe::Helmholtz<T, 3>{2.0}(p, g);
  fe::Helmholtz<T, 3>{2.0, fe::KernelPart::normal_y}(p, dny);
  fe::Helmholtz<T, 3>{2.0, fe::KernelPart::gradient_x}(p, grad);
  cout << "G = " << text(g(0, 0).real()) << " + " << text(g(0, 0).imag()) << " i, dG/dn_y = "
       << text(dny(0, 0).real()) << " + " << text(dny(0, 0).imag()) << " i\n";
  const C exact = std::exp(C(0, 2)) / (4 * pi);
  check(std::abs(g(0, 0) - exact) < 1e-15 && std::abs(grad(2, 0) + dny(0, 0)) < 1e-15, "kernels");

  SoftHalfSpace soft(2.0);
  fe::Matrix<C> v(1, 1);
  soft(p, v);  // y lies on the plane: the kernel vanishes there
  cout << "the soft half-space kernel at a source on the plane: " << text(std::abs(v(0, 0))) << "\n";
  check(std::abs(v(0, 0)) < 1e-15, "kernel of the user");
}

// ---------------------------------------------------------------------------------------------------------------------
// Section 40.4: boundary operators and their assembly
// ---------------------------------------------------------------------------------------------------------------------

void operators(const fe::Mesh<T, 2, 3>& sphere) {
  cout << "--- 40.4 boundary operators\n";
  // Water at 500 Hz: k = 2 pi / 3.
  const fe::BemModel<T, 3> model({fe::Medium<C>::acoustic(0, 500, 1500, 1000), fe::Medium<C>::rigid(1)},
                                 {{&sphere, 1, 0}});
  const fe::FunctionSpace<T, 2, 3> p1(sphere, fe::Family::Lagrange, 1);
  const fe::Vector<T> one = fe::Vector<T>::Ones(p1.num_dofs());

  // The single layer of the water (Laplace), the identity, and the operator (1/2 I + K) of the rigid sphere, where K
  // is the double layer with the normal out of the water.
  auto V = fe::boundary_operator<T>(model, {{&p1}});
  V.add(0, fe::Operator::value, 0, fe::Operator::value, fe::Side::outside, fe::laplace());
  auto M = fe::boundary_operator<T>(model, {{&p1}});
  M.add_local(0, fe::Operator::value, 0, fe::Operator::value);
  auto A = fe::boundary_operator<T>(model, {{&p1}});
  A.add_local(0, fe::Operator::value, 0, fe::Operator::value, 0.5)
      .add(0, fe::Operator::value, 0, fe::Operator::value, fe::Side::outside, fe::laplace(fe::KernelPart::normal_y));
  fe::MatrixOptions options;
  options.threads = 0;  // every hardware thread; the same bits on one
  fe::Matrix<T> v, m, a;
  fe::assemble(V, v, options);
  fe::assemble(M, m, options);
  fe::assemble(A, a, options);
  cout << "<V 1, 1> / <1, 1> = " << text(quotient(v, m, one)) << " (1 on the unit sphere), <(1/2 I + K) 1, 1> / <1, 1> = "
       << text(quotient(a, m, one)) << " (1, Gauss)\n";
  check(std::abs(quotient(v, m, one) - 1) < 5e-3 && std::abs(quotient(a, m, one) - 1) < 5e-3, "V and K");

  // The hypersingular operator of Helmholtz in Maue's form, with a coefficient taken from the medium of the term:
  // <W p, q> = integral of G curlS p . curlS q - k^2 integral of (n_x . n_y) G p q.
  auto W = fe::boundary_operator<C>(model, {{&p1}});
  W.add(0, fe::Operator::curlS, 0, fe::Operator::curlS, fe::Side::outside, fe::helmholtz())
      .add(0, fe::Operator::value, 0, fe::Operator::value, fe::Side::outside, fe::helmholtz(fe::KernelPart::normals),
           [](const fe::Medium<C>& water) { return -water.wavenumber() * water.wavenumber(); });
  fe::DenseMatrix<C> w;  // empty: in RAM or on disk as the budget decides
  fe::assemble(W, w, options);
  // On the unit sphere, W Y_l = -i k^3 j_l'(k) h_l'(k) Y_l: for l = 0, -i k^3 j_0'(k) h_0'(k).
  const double k = 2 * pi / 3;
  const C j0p = (std::cos(k) / k - std::sin(k) / (k * k));                                 // j_0'(k)
  const C h0p = C(0, 1) * std::exp(C(0, 1) * k) * (C(1) / (k * k) - C(0, 1) / k);         // h_0^(1)'(k)
  const C eigenvalue = C(0, -1) * k * k * k * j0p * h0p;
  const C w1 = quotient(fe::Matrix<C>(w.matrix()), m, one);
  cout << "<W 1, 1> / <1, 1> = " << text(w1.real()) << " + " << text(w1.imag()) << " i, exact "
       << text(eigenvalue.real()) << " + " << text(eigenvalue.imag()) << " i\n";
  check(std::abs(w1 - eigenvalue) < 2e-2 * std::abs(eigenvalue), "W");
}

// ---------------------------------------------------------------------------------------------------------------------
// Section 40.5: more kernels, and kernels that decay
// ---------------------------------------------------------------------------------------------------------------------

void more_kernels() {
  cout << "--- 40.5 kernels\n";
  // One pair of points at distance 1 along z, with the normal n_y = z at y.
  const Eigen::Vector3d x(0, 0, 1), y(0, 0, 0), n(0, 0, 1), d = x - y;
  const fe::KernelPoints<T, 3> p{x, y, n, n, d};
  fe::Matrix<T> g(1, 1), u(9, 1), t(9, 1), s(9, 1);
  fe::ModifiedHelmholtz<T, 3>{2.0}(p, g);                       // exp(-2) / (4 pi)
  fe::Lame<T, 3>{121e9, 81e9}(p, u);                            // Kelvin's solution in steel, 3 x 3, column-major
  fe::Lame<T, 3>{121e9, 81e9, fe::KernelPart::normal_y}(p, t);  // its traction at y on n_y
  fe::Stokes<T, 3>{1e-3, fe::KernelPart::normal_y}(p, s);       // the stresslet: 3 / (4 pi) d^ d^T here
  cout << "modified Helmholtz " << text(g(0, 0)) << ", Kelvin U_zz " << text(u(8, 0)) << " and U_xx " << text(u(0, 0))
       << ", traction T_zz " << text(t(8, 0)) << ", stresslet T_zz " << text(s(8, 0)) << "\n";
  check(std::abs(g(0, 0) - std::exp(-2.0) / (4 * pi)) < 1e-16 && std::abs(s(8, 0) - 3 / (4 * pi)) < 1e-15, "kernels");

  // Navier tends to Lame at low frequency; Maxwell's dyadic function has a curl, the cross product with grad G.
  fe::Matrix<C> navier(9, 1), curl(9, 1), grad(3, 1);
  fe::Navier<T, 3>{121e9, 81e9, 7850, 1e-3}(p, navier);  // 1 mHz
  fe::Maxwell<T>{2.0, fe::KernelPart::gradient_x}(p, curl);
  fe::Helmholtz<T, 3>{2.0, fe::KernelPart::gradient_x}(p, grad);
  cout << "Navier at 1 mHz against Lame: " << text((navier - u.cast<C>()).cwiseAbs().maxCoeff() / u.cwiseAbs().maxCoeff(), "%.1e")
       << ", curl of Maxwell (x, y) " << text(curl(3, 0).real()) << " = -dG/dz " << text(-grad(2, 0).real()) << "\n";
  // The difference is of the order of k_s r, 2e-6 for the shear waves of steel at 1 mHz.
  check((navier - u.cast<C>()).cwiseAbs().maxCoeff() < 1e-5 * u.cwiseAbs().maxCoeff() &&
            std::abs(curl(3, 0) + grad(2, 0)) < 1e-15,
        "Navier and Maxwell");
}

void elasticity(const fe::Mesh<T, 2, 3>& sphere) {
  // A ball of steel, statics: the model has real media, so the operators are real.
  using RealModel = fe::BemModel<T, 3, fe::Medium<T>>;
  const RealModel solid({fe::Medium<T>::elastic(0, 0, 121e9, 81e9, 7850), fe::Medium<T>::other(1)}, {{&sphere, 0, 1}});
  const fe::FunctionSpace<T, 2, 3> p1(sphere, fe::Family::Lagrange, 1);
  // The displacement: 3 copies of P1, numbered copy after copy. (1/2 I + K) with Kelvin's traction, from inside the ball.
  auto A = fe::boundary_operator<T>(solid, {{&p1, 3}});
  A.add_local(0, fe::Operator::value, 0, fe::Operator::value, 0.5)
      .add(0, fe::Operator::value, 0, fe::Operator::value, fe::Side::inside, fe::lame(fe::KernelPart::normal_y));
  auto M = fe::boundary_operator<T>(solid, {{&p1, 3}});
  M.add_local(0, fe::Operator::value, 0, fe::Operator::value, 0.5);
  fe::MatrixOptions options;
  options.threads = 0;
  fe::Matrix<T> a, m;
  fe::assemble(A, a, options);
  fe::assemble(M, m);
  // A translation moves the ball without straining it: no traction, so (1/2 I + K) u = 0.
  fe::Vector<T> translation = fe::Vector<T>::Zero(3 * p1.num_dofs());
  translation.segment(0, p1.num_dofs()).setOnes();  // u = (1, 0, 0)
  const double residual = (a * translation).norm() / (m * translation).norm();
  cout << "rigid translation of the steel ball: |(1/2 I + K) u| / |u / 2| = " << text(residual, "%.1e") << "\n";
  check(residual < 1e-3, "rigid translation");

  // Maxwell's dyadic function is hypersingular: the operators refuse it.
  const fe::BemModel<T, 3> air({fe::Medium<C>::electromagnetic(0, 1e8, 1.0), fe::Medium<C>::perfect_conductor(1)},
                               {{&sphere, 1, 0}});
  auto E = fe::boundary_operator<C>(air, {{&p1, 3}});
  try {
    E.add(0, fe::Operator::value, 0, fe::Operator::value, fe::Side::outside, fe::maxwell());
    check(false, "Maxwell refused");
  } catch (const std::invalid_argument& e) {
    cout << std::string(e.what()).substr(0, 77) << "...\n";
  }
}

void decaying(const fe::Mesh<T, 2, 3>& sphere) {
  // A screened medium with kappa = 40 around cells of about 0.45: the kernel decays 18 times over a cell.
  using RealModel = fe::BemModel<T, 3, fe::Medium<T>>;
  const RealModel screened({fe::Medium<T>::screened(0, 40), fe::Medium<T>::other(1)}, {{&sphere, 0, 1}});
  const fe::FunctionSpace<T, 2, 3> p1(sphere, fe::Family::Lagrange, 1);
  auto V = fe::boundary_operator<T>(screened, {{&p1}});
  V.add(0, fe::Operator::value, 0, fe::Operator::value, fe::Side::inside, fe::modified_helmholtz());
  auto M = fe::boundary_operator<T>(screened, {{&p1}});
  M.add_local(0, fe::Operator::value, 0, fe::Operator::value);
  fe::MatrixOptions options;
  options.threads = 0;
  fe::Matrix<T> v, m;
  fe::assemble(V, v, options);
  fe::assemble(M, m);
  const fe::Vector<T> one = fe::Vector<T>::Ones(p1.num_dofs());
  const double exact = (1 - std::exp(-80.0)) / 80;  // V 1 = (1 - exp(-2 kappa)) / (2 kappa) on the unit sphere
  const double error = quotient(v, m, one) / exact - 1;
  cout << "modified Helmholtz, kappa = 40: <V 1, 1> / <1, 1> = " << text(quotient(v, m, one)) << ", error "
       << text(error, "%.1e") << "\n";
  check(std::abs(error) < 6e-5, "decaying kernel");
}

// ---------------------------------------------------------------------------------------------------------------------
// Section 40.6: several interfaces, and the formulations of the medium level
// ---------------------------------------------------------------------------------------------------------------------

void coated_sphere() {
  cout << "--- 40.6 several interfaces\n";
  // A core of radius 0.6 in a lossy shell of radius 1, in vacuum, where the wavenumber is 1.
  const fe::Mesh<T, 2, 3> outer = unit_sphere(2), inner = unit_sphere(2, 0.6);
  const T frequency = 299792458 / (2 * pi);
  const fe::BemModel<T, 3> optics({fe::Medium<C>::electromagnetic(0, frequency, 1),
                                   fe::Medium<C>::electromagnetic(1, frequency, C(2, 0.1)),
                                   fe::Medium<C>::electromagnetic(2, frequency, 4)},
                                  {{&outer, 1, 0}, {&inner, 2, 1}});
  // On each interface, J = n x H and M = E x n in the same RT_0 space. They change sign with the normal: oriented.
  const fe::FunctionSpace<T, 2, 3> rt_outer(outer, fe::Family::RT, 0), rt_inner(inner, fe::Family::RT, 0);
  std::vector<fe::BoundaryField<T, 3>> currents;
  for (const auto* rt : {&rt_outer, &rt_inner}) {
    currents.push_back({rt, 1, nullptr, true});  // J
    currents.push_back({rt, 1, nullptr, true});  // M
  }
  auto pmchwt = fe::boundary_operator<C>(optics, currents);

  constexpr auto val = fe::Operator::value, div = fe::Operator::div;
  const auto ik = [](const fe::Medium<C>& m) { return C(0, 1) * m.wavenumber(); };
  const auto eta = [](const fe::Medium<C>& m) { return m.impedance(); };
  const auto grad = fe::helmholtz(fe::KernelPart::gradient_x);
  // The blocks [eta T, -K; K, T / eta] of every pair of interfaces, summed over the media that they share.
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 2; ++j) {
      const int J = 2 * i, M = 2 * i + 1, Jt = 2 * j, Mt = 2 * j + 1;  // test fields J, M; trial fields Jt, Mt
      pmchwt.add(J, val, Jt, val, fe::Side::both, fe::helmholtz(), [&](const auto& m) { return eta(m) * ik(m); })
          .add(J, div, Jt, div, fe::Side::both, fe::helmholtz(), [&](const auto& m) { return eta(m) / ik(m); })
          .add(M, val, Mt, val, fe::Side::both, fe::helmholtz(), [&](const auto& m) { return ik(m) / eta(m); })
          .add(M, div, Mt, div, fe::Side::both, fe::helmholtz(), [&](const auto& m) { return C(1) / (ik(m) * eta(m)); })
          .add(J, val, Mt, val, fe::Side::both, grad, C(-1), fe::Product::cross)
          .add(M, val, Jt, val, fe::Side::both, grad, C(1), fe::Product::cross);
    }
  fe::MatrixOptions options;
  options.threads = 0;
  fe::BlockMatrix<C> Z;  // 4 x 4 blocks
  fe::assemble(pmchwt, Z, {fe::Format::dense}, options);
  cout << Z.block_rows() << " x " << Z.block_cols() << " blocks, " << Z.rows() << " unknowns\n";

  // The incident wave E = e_x exp(i z), H = e_y exp(i z) / eta_0: the linear forms <E, v> and <H, v> of module 5.
  const T eta0 = optics.medium(0).impedance().real();
  const auto wave = [](int axis, T amplitude) {
    return [=](const fe::PointsIn<T, 3>& x, fe::MatrixOut<C> values) {
      values.setZero();
      values.row(axis) = (C(0, 1) * x.row(2).cast<C>()).array().exp().matrix() * amplitude;
    };
  };
  auto traces = fe::linear_form<C>(rt_outer, 8, 2);
  traces.add(val, outer, wave(0, 1), {}, 0).add(val, outer, wave(1, 1 / eta0), {}, 1);
  fe::Matrix<C> incident;
  fe::assemble(traces, incident);
  // The wave is in medium 0, outside the outer sphere: the sign -1 of its oriented test fields. No source elsewhere.
  fe::Matrix<C> x = fe::Matrix<C>::Zero(pmchwt.rows(), 1);
  x.middleRows(pmchwt.row_offset(0), pmchwt.row_size(0)) = -incident.col(0);
  x.middleRows(pmchwt.row_offset(1), pmchwt.row_size(1)) = -incident.col(1);
  const fe::Decomposition<C> lu(std::move(Z), fe::Factorization::lu, options);
  lu.solve(x, options.threads);

  // The extinction cross-section: eta_0 Re of the integral of E . conj(J) + conj(H) . M on the outer sphere.
  const auto J = x.col(0).segment(pmchwt.row_offset(0), pmchwt.row_size(0));
  const auto M = x.col(0).segment(pmchwt.row_offset(1), pmchwt.row_size(1));
  const double extinction = eta0 * (J.dot(incident.col(0)) + incident.col(1).dot(M)).real();
  const double mie = 1.1248935610;  // the Mie series of a coated sphere
  cout << "extinction " << text(extinction) << ", exact " << text(mie) << "\n";
  check(std::abs(extinction / mie - 1) < 1.5e-2, "PMCHWT of a coated sphere");
}

void screen() {
  // A rigid screen: the segment [-1, 1] of the plane, an open interface in a single medium.
  const fe::Index n = 64;
  fe::PointMatrix<T, 2> nodes(2, n + 1);
  fe::IndexMatrix lines(2, n);
  for (fe::Index k = 0; k <= n; ++k) nodes.col(k) << 2 * T(k) / n - 1, 0;
  for (fe::Index k = 0; k < n; ++k) lines.col(k) << k, k + 1;
  fe::Mesh<T, 1, 2> segment(std::move(nodes));
  segment.add_cells({fe::Family::Lagrange, fe::Shape::line, 1, {}}, lines);
  const fe::BemModel<T, 2, fe::Medium<T>> plane({fe::Medium<T>::other(0)}, {{&segment, 0, 0}});
  // The jump p of the potential vanishes at the ends: P1 in the basis of the functions that are not on the edge.
  const fe::FunctionSpace<T, 1, 2> p1(segment, fe::Family::Lagrange, 1);
  const std::vector<fe::Index> edge = p1.boundary_dofs();  // sorted
  std::vector<Eigen::Triplet<T>> entries;
  for (fe::Index dof = 0; dof < p1.num_dofs(); ++dof)
    if (!std::binary_search(edge.begin(), edge.end(), dof)) entries.emplace_back(int(dof), int(entries.size()), 1);
  Eigen::SparseMatrix<T> inside(p1.num_dofs(), static_cast<fe::Index>(entries.size()));
  inside.setFromTriplets(entries.begin(), entries.end());

  auto W = fe::boundary_operator<T>(plane, {{&p1, 1, &inside}});  // 63 x 63
  W.add(0, fe::Operator::curlS, 0, fe::Operator::curlS, fe::Side::inside, fe::laplace());
  fe::Matrix<T> w, load;
  fe::assemble(W, w);
  auto l = fe::linear_form<T>(p1, 1);
  l.add(fe::Operator::value, segment, 1.0);
  fe::assemble(l, load);
  const fe::Vector<T> g = inside.transpose() * load.col(0);  // the right side in the basis
  const fe::Vector<T> p = w.ldlt().solve(g);                 // inside * p: the values at the nodes
  // A flow of unit speed across the screen: p = 2 sqrt(1 - x^2), whose integral is pi.
  cout << w.rows() << " unknowns, integral of the jump " << text(g.dot(p)) << ", exact " << text(pi) << "\n";
  check(std::abs(g.dot(p) / pi - 1) < 1e-2, "screen");
}

/// A torus of radii 1 and 0.4, as a closed grid of n x m flat quadrangles; normals outwards.
fe::Mesh<T, 2, 3> torus(int n, int m) {
  fe::PointMatrix<T, 3> nodes(3, n * m);
  fe::IndexMatrix cells(4, n * m);
  const auto node = [n, m](int i, int j) { return (i % n) * m + j % m; };
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < m; ++j) {
      const T u = 2 * pi * i / n, v = 2 * pi * j / m, r = 1 + 0.4 * std::cos(v);
      nodes.col(node(i, j)) << r * std::cos(u), r * std::sin(u), 0.4 * std::sin(v);
      cells.col(node(i, j)) << node(i, j), node(i + 1, j), node(i + 1, j + 1), node(i, j + 1);
    }
  fe::Mesh<T, 2, 3> mesh(std::move(nodes));
  mesh.add_cells({fe::Family::Lagrange, fe::Shape::quadrangle, 1, {}}, cells);
  return mesh;
}

void low_frequency(const fe::Mesh<T, 2, 3>& sphere) {
  cout << "--- 40.7 loop-star\n";
  const fe::FunctionSpace<T, 2, 3> rt(sphere, fe::Family::RT, 0);
  const fe::LoopStar<T> ls = fe::loop_star(rt);
  cout << rt.num_dofs() << " functions: " << ls.loops.cols() << " loops, " << ls.stars.cols() << " stars, "
       << ls.globals.cols() << " global loops\n";
  check(ls.loops.cols() == 65 && ls.stars.cols() == 127 && ls.globals.cols() == 0, "loop-star of a sphere");

  const fe::Mesh<T, 2, 3> ring = torus(12, 6);
  const fe::FunctionSpace<T, 2, 3> rt_ring(ring, fe::Family::RT, 0);
  const fe::LoopStar<T> on_ring = fe::loop_star(rt_ring);
  cout << rt_ring.num_dofs() << " functions: " << on_ring.loops.cols() << " loops, " << on_ring.stars.cols()
       << " stars, " << on_ring.globals.cols() << " global loops\n";
  check(on_ring.loops.cols() == 71 && on_ring.stars.cols() == 71 && on_ring.globals.cols() == 2, "loop-star of a torus");

  // A perfectly conducting sphere of radius 1 m at 1 MHz: k = 0.021.
  const fe::BemModel<T, 3> radio({fe::Medium<C>::electromagnetic(0, 1e6, 1), fe::Medium<C>::perfect_conductor(1)},
                                 {{&sphere, 1, 0}});
  auto efie = fe::boundary_operator<C>(radio, {{&rt, 1, &ls.loops, true}, {&rt, 1, &ls.stars, true}});
  const T k = radio.medium(0).wavenumber().real(), eta = radio.medium(0).impedance().real();
  const T scale[2] = {1 / std::sqrt(k), std::sqrt(k)};  // of the loops, of the stars
  constexpr auto val = fe::Operator::value, div = fe::Operator::div;
  for (const int a : {0, 1})
    for (const int b : {0, 1})
      efie.add(a, val, b, val, fe::Side::outside, fe::helmholtz(), C(0, 1) * k * eta * scale[a] * scale[b]);
  // The loops have no divergence: only the block of the stars has this term.
  efie.add(1, div, 1, div, fe::Side::outside, fe::helmholtz(), eta / (C(0, 1) * k) * scale[1] * scale[1]);
  fe::MatrixOptions options;
  options.threads = 0;
  fe::BlockMatrix<C> Z;
  fe::assemble(efie, Z, {fe::Format::dense}, options);

  // The incident wave E = e_x exp(i k z) in the RT_0 functions, then in the loops and the stars.
  auto wave = fe::linear_form<C>(rt, 8);
  wave.add(val, sphere, [k](const fe::PointsIn<T, 3>& x, fe::MatrixOut<C> values) {
    values.setZero();
    values.row(0) = (C(0, k) * x.row(2).cast<C>()).array().exp().matrix();
  });
  fe::Matrix<C> incident;
  fe::assemble(wave, incident);
  fe::Matrix<C> x(efie.rows(), 1);
  x.middleRows(efie.row_offset(0), efie.row_size(0)) = -scale[0] * (ls.loops.transpose() * incident);
  x.middleRows(efie.row_offset(1), efie.row_size(1)) = -scale[1] * (ls.stars.transpose() * incident);
  const fe::Decomposition<C> lu(std::move(Z), fe::Factorization::lu, options);
  lu.solve(x, options.threads);
  // The current J = n x H, back in the RT_0 functions.
  const fe::Matrix<C> J = scale[0] * (ls.loops * x.middleRows(efie.row_offset(0), efie.row_size(0))) +
                          scale[1] * (ls.stars * x.middleRows(efie.row_offset(1), efie.row_size(1)));

  // Its magnetic dipole, the integral of x ^ J / 2 along y, against the static one, -2 pi H.
  auto moment = fe::linear_form<C>(rt, 4);
  moment.add(val, sphere, [](const fe::PointsIn<T, 3>& p, fe::MatrixOut<C> values) {
    values.setZero();
    values.row(0) = p.row(2).cast<C>() / 2.0;  // e_y ^ x / 2
    values.row(2) = -p.row(0).cast<C>() / 2.0;
  });
  fe::Matrix<C> half;
  fe::assemble(moment, half);
  const double dipole = eta * (half.transpose() * J)(0, 0).real();
  cout << "k = " << text(k) << ", magnetic dipole " << text(dipole) << ", static " << text(-2 * pi) << "\n";
  check(std::abs(dipole / (-2 * pi) - 1) < 5e-3, "EFIE of a sphere at low frequency");
}

/// Two monopoles out of phase: an acoustic dipole along z at x0, of spacing d.
class AcousticDipole final : public fe::AcousticSource<T, 3> {
 public:
  AcousticDipole(int id, int medium, const Eigen::Vector3d& x0, double d)
      : fe::AcousticSource<T, 3>(id, medium), x0_(x0), d_(d) {}
  void incident(C k, fe::PointsIn<T, 3> x, fe::MatrixOut<C> values) const override {
    values.setZero();
    for (const double sign : {1.0, -1.0}) {
      const Eigen::Vector3d s = x0_ + sign * d_ / 2 * Eigen::Vector3d::UnitZ();
      for (Eigen::Index j = 0; j < x.cols(); ++j) {
        const Eigen::Vector3d r = x.col(j) - s;
        const double n = r.norm();
        const C g = std::exp(C(0, 1) * k * n) / (4 * pi * n);
        values(0, j) += sign * g;                                                       // p
        values.col(j).tail<3>() += sign * g * (C(0, 1) * k - 1 / n) / n * r.cast<C>();  // grad p
      }
    }
  }

 private:
  Eigen::Vector3d x0_;
  double d_;
};

void ready_made_acoustics(const fe::Mesh<T, 2, 3>& sphere) {
  cout << "--- 40.8 acoustics\n";
  // A rigid sphere in water at 500 Hz, lit by a plane wave, by a monopole and by the dipole of the user.
  const fe::BemModel<T, 3> model({fe::Medium<C>::acoustic(0, 500, 1500, 1000), fe::Medium<C>::rigid(1)}, {{&sphere, 1, 0}});
  const fe::AcousticPlaneWave<T, 3> wave(1, 0, {0, 0, 1});          // id, medium, direction, amplitude = 1
  const fe::AcousticPointSource<T, 3> monopole(2, 0, {0, 0, 3});    // id, medium, position, amplitude = 1
  const AcousticDipole dipole(3, 0, {0, 0, 3}, 0.05);               // the class of the user above
  fe::AcousticOptions acoustic_options;
  acoustic_options.order = 2;  // P2 for p, DG of order 1 for dp/dn
  const fe::AcousticFormulation acoustics(model, {&wave, &monopole, &dipole}, acoustic_options);

  fe::MatrixOptions options;
  options.threads = 0;
  fe::DenseMatrix<C> A;
  fe::assemble(acoustics.op(), A, options);
  fe::Matrix<C> x;
  acoustics.right_sides(x);  // one column per source
  const fe::Decomposition<C> lu(std::move(A), fe::Factorization::lu, options);
  lu.solve(x, options.threads);
  // The only unknown is the total pressure on the sphere, in the space of op().trial(0).
  const auto& p2 = *acoustics.op().trial(0).space;
  const fe::PointMatrix<T, 3> points = p2.dof_points();
  fe::Index facing = 0;
  points.row(2).minCoeff(&facing);  // the point that the wave meets first
  const double p = std::abs(x(facing, acoustics.column(1)));
  cout << x.rows() << " unknowns, |p| = " << text(p) << " where the wave meets the sphere, exact 1.68624\n";
  check(std::abs(p / 1.6862449393 - 1) < 5e-3, "rigid sphere");
}

void ready_made_maxwell(const fe::Mesh<T, 2, 3>& sphere) {
  cout << "--- 40.8 electromagnetism\n";
  // A sphere of lossy glass, of radius 1, in the vacuum where k = 1, lit by a plane wave.
  const T frequency = 299792458 / (2 * pi);
  const fe::BemModel<T, 3> model({fe::Medium<C>::electromagnetic(0, frequency, 1),
                                  fe::Medium<C>::electromagnetic(1, frequency, C(2.25, 0.3))},
                                 {{&sphere, 1, 0}});
  const fe::ElectromagneticPlaneWave<T> wave(1, 0, {0, 0, 1}, {1, 0, 0});  // id, medium, direction, polarization of E
  fe::MatrixOptions options;
  options.threads = 0;
  const auto solve = [&](const auto& maxwell) {
    fe::BlockMatrix<C> Z;
    fe::assemble(maxwell.op(), Z, {fe::Format::dense}, options);
    fe::Matrix<C> b;
    maxwell.right_sides(b);
    fe::Matrix<C> x = b;
    const fe::Decomposition<C> lu(std::move(Z), fe::Factorization::lu, options);
    lu.solve(x, options.threads);
    const T eta0 = model.medium(0).impedance().real();
    return std::make_pair(x, -eta0 * x.col(0).dot(b.col(0)).real());  // the solution, the extinction cross-section
  };
  // PMCHWT with the classical currents: J and M in RT_0.
  const fe::MaxwellFormulation classical(model, {&wave});
  const auto [x, extinction] = solve(classical);
  cout << classical.op().num_trials() << " unknowns of " << classical.op().col_size(0) << " functions, extinction "
       << text(extinction) << ", exact 1.52206\n";
  // The same with the loop-star decomposition, for low frequencies.
  fe::MaxwellOptions with_loops;
  with_loops.loop_star = true;
  const fe::MaxwellFormulation split(model, {&wave}, with_loops);
  const auto [y, same] = solve(split);
  cout << split.op().num_trials() << " unknowns: " << split.op().col_size(0) << " loops and " << split.op().col_size(1)
       << " stars of J, then of M, extinction " << text(same) << "\n";
  // The currents in the RT_0 functions: the parts of J are the first half of the unknowns of an interface.
  fe::Vector<C> J = fe::Vector<C>::Zero(classical.op().col_size(0));
  for (int j = 0; j < split.op().num_trials() / 2; ++j)
    J += *split.op().trial(j).basis * y.col(0).segment(split.op().col_offset(j), split.op().col_size(j));
  const double difference = (J - x.col(0).head(J.size())).norm() / J.norm();
  cout << "difference between the two J: " << text(difference, "%.1e") << "\n";
  check(std::abs(extinction / 1.5220607464 - 1) < 1e-2 && std::abs(same / extinction - 1) < 1e-4 && difference < 1e-4,
        "PMCHWT with and without loop-star");
}

void fields_around(const fe::Mesh<T, 2, 3>& sphere) {
  cout << "--- 40.9 fields\n";
  // The rigid sphere of section 40.8 in a plane wave: 0 is the water, 1 the rigid ball.
  const fe::BemModel<T, 3> model({fe::Medium<C>::acoustic(0, 500, 1500, 1000), fe::Medium<C>::rigid(1)}, {{&sphere, 1, 0}});
  const fe::AcousticPlaneWave<T, 3> wave(1, 0, {0, 0, 1});
  fe::AcousticOptions acoustic_options;
  acoustic_options.order = 2;
  const fe::AcousticFormulation acoustics(model, {&wave}, acoustic_options);
  fe::MatrixOptions options;
  options.threads = 0;
  fe::DenseMatrix<C> A;
  fe::assemble(acoustics.op(), A, options);
  fe::Matrix<C> x;
  acoustics.right_sides(x);
  const fe::Decomposition<C> lu(std::move(A), fe::Factorization::lu, options);
  lu.solve(x, options.threads);

  // In front of the ball, behind it, inside it, and on its surface.
  fe::PointMatrix<T, 3> points(3, 4);
  points.col(0) << 0, 0, -1.5;
  points.col(1) << 0, 0, 3;
  points.col(2) << 0, 0, 0.5;
  points.col(3) << 0, 0, -1;
  fe::EvaluationOptions evaluation;
  evaluation.threads = 0;
  fe::Matrix<C> p(points.cols(), 1);  // one row per point, one column per source
  acoustics.pressure(x, points, p, evaluation);
  cout << "|p| = " << text(std::abs(p(0))) << " in front, exact 1.12571; " << text(std::abs(p(1)))
       << " behind, exact 1.11137; " << text(std::abs(p(2))) << " inside; " << text(std::abs(p(3)))
       << " on the surface, exact 1.68624\n";
  check(std::abs(std::abs(p(0)) / 1.1257137 - 1) < 2e-3 && std::abs(std::abs(p(1)) / 1.1113736 - 1) < 2e-3 &&
            p(2) == C(0) && std::abs(std::abs(p(3)) / 1.6862449 - 1) < 5e-3,
        "pressure around a rigid sphere");
  fe::PointMatrix<T, 3> directions(3, 2);
  directions << 0, 0, 0, 0, -1, 1;
  fe::Matrix<C> far(2, 1);
  acoustics.far_field(x, directions, far, evaluation);
  cout << "|p_far| = " << text(std::abs(far(0))) << " backwards, exact 0.428816; " << text(std::abs(far(1)))
       << " forwards, exact 0.585977\n";
  check(std::abs(std::abs(far(0)) / 0.42881590 - 1) < 1e-2 && std::abs(std::abs(far(1)) / 0.58597726 - 1) < 1e-2,
        "far field of a rigid sphere");

  const std::vector<int> media = fe::locate_media(model, points);
  cout << "media " << media[0] << " " << media[1] << " " << media[2] << " " << media[3] << "\n";
  check(media == std::vector<int>({0, 0, 1, -1}), "media around a sphere");

  // The same by hand: p = p_inc - K p, with the potential of the double layer in the water.
  const auto& p2 = *acoustics.op().trial(0).space;
  auto scattered = fe::potential<C>(model, {{&p2}}, 1);
  scattered.add(0, fe::Operator::value, fe::Side::outside, fe::helmholtz(fe::KernelPart::normal_y), C(-1));
  fe::Matrix<C> values = (C(0, 1) * model.medium(0).wavenumber() * points.row(2).cast<C>()).array().exp().matrix().transpose();
  fe::evaluate(scattered, points, x, values, evaluation);  // added to the incident wave
  cout << "|p| = " << text(std::abs(values(0))) << ", " << text(std::abs(values(1))) << " by hand, "
       << text(std::abs(values(2)), "%.0e") << " inside\n";
  check((values - p).topRows(2).norm() < 1e-12 && std::abs(values(2)) < 1e-3, "representation formula by hand");

  // The same system in an H-matrix, solved by GMRES (section 40.11).
  cout << "--- 40.11 H-matrices\n";
  options.hierarchical.tolerance = 1e-5;
  options.clusters.leaf_size = 32;
  fe::HMatrix<C> H;  // empty: the operator builds its cluster tree
  fe::assemble(acoustics.op(), H, options);
  fe::Matrix<C> b, y;
  acoustics.right_sides(b);
  y.setZero(b.rows(), b.cols());
  fe::GmresOptions iterations;
  iterations.tolerance = 1e-6;
  iterations.threads = 0;
  const auto results = fe::gmres(H, b, y, nullptr, iterations);
  cout << "GMRES converged: " << results[0].converged << ", difference with the dense LU below 1e-4: "
       << ((y - x).norm() < 1e-4 * x.norm()) << "\n";
  check(results[0].converged && (y - x).norm() < 1e-4 * x.norm(), "H-matrix of the rigid sphere");
  // A coarse H-LU as a preconditioner.
  fe::MatrixOptions coarse = options;
  coarse.hierarchical.tolerance = 1e-2;
  const fe::Decomposition<C> M(H.copy(), fe::Factorization::lu, coarse);
  y.setZero();
  const auto preconditioned = fe::gmres(H, b, y, &M, iterations);
  cout << "GMRES: " << results[0].iterations << " iterations alone, " << preconditioned[0].iterations
       << " with an H-LU at 1e-2\n";
  check(preconditioned[0].converged && (y - x).norm() < 1e-4 * x.norm(), "H-LU of the rigid sphere");
  // One block per field, each in its format, and a block kept as a generator.
  fe::BlockMatrix<C> blocks;
  fe::assemble(acoustics.op(), blocks, {fe::Format::hierarchical}, options);
  fe::BlockMatrix<C> kept({blocks.rows()}, {blocks.cols()});
  kept.put(0, 0, fe::block_generator(acoustics.op(), 0, 0));
  fe::Matrix<C> r1(b.rows(), 1), r2(b.rows(), 1);
  blocks.multiply(1, x, 0, r1);
  kept.multiply(1, x, 0, r2);
  cout << "hierarchical block: " << (blocks.format(0, 0) == fe::Format::hierarchical)
       << ", the products agree to 1e-5: " << ((r1 - r2).norm() < 1e-5 * r2.norm()) << "\n";
  check((r1 - r2).norm() < 1e-5 * r2.norm() && (r2 - b).norm() < 1e-10 * b.norm(), "hierarchical block");

  cout << "--- 40.10 fast evaluation\n";
  // A cut of 201 x 201 points through the ball and the water around it.
  fe::PointMatrix<T, 3> cut(3, 201 * 201);
  for (fe::Index j = 0; j < cut.cols(); ++j) cut.col(j) << 0.02 * double(j % 201) - 2, 0, 0.02 * double(j / 201) - 2;
  fe::Matrix<C> dense(cut.cols(), 1), fast(cut.cols(), 1);
  acoustics.pressure(x, cut, dense, evaluation);
  evaluation.method = fe::Evaluation::ffm;  // to a tolerance of 1e-4
  try {
    acoustics.pressure(x, cut, fast, evaluation);
  } catch (const std::invalid_argument& e) {  // the FFM is an option of the framework
    cout << e.what() << "\n";
    check(std::string(e.what()).find("FE_USE_FFM") != std::string::npos, "framework without the FFM");
    return;
  }
  const double error = (fast - dense).cwiseAbs().maxCoeff() / dense.cwiseAbs().maxCoeff();
  cout << "difference between the dense and the fast pressure: " << text(error, "%.0e") << "\n";
  check(error < 1e-4, "fast evaluation");
}

void fields_in_glass(const fe::Mesh<T, 2, 3>& sphere) {
  // The sphere of lossy glass of section 40.8 in a plane wave of amplitude 1.
  const T frequency = 299792458 / (2 * pi);
  const fe::BemModel<T, 3> model({fe::Medium<C>::electromagnetic(0, frequency, 1),
                                  fe::Medium<C>::electromagnetic(1, frequency, C(2.25, 0.3))},
                                 {{&sphere, 1, 0}});
  const fe::ElectromagneticPlaneWave<T> wave(1, 0, {0, 0, 1}, {1, 0, 0});
  const fe::MaxwellFormulation maxwell(model, {&wave});
  fe::MatrixOptions options;
  options.threads = 0;
  fe::DenseMatrix<C> Z;
  fe::assemble(maxwell.op(), Z, options);
  fe::Matrix<C> x;
  maxwell.right_sides(x);
  const fe::Decomposition<C> lu(std::move(Z), fe::Factorization::lu, options);
  lu.solve(x, options.threads);
  const fe::PointMatrix<T, 3> centre = Eigen::Vector3d(0, 0, 0);
  fe::Matrix<C> E(3, 1), H(3, 1);  // 3 rows per point, one column per source
  maxwell.fields(x, centre, E, H);
  // The optical theorem: the extinction from the far field in the direction of the wave.
  fe::Matrix<C> far(3, 1);
  maxwell.far_field(x, fe::PointMatrix<T, 3>(Eigen::Vector3d(0, 0, 1)), far);
  const double extinction = 4 * pi * far(0).imag();  // times |E|^2 / k = 1
  cout << "|E| = " << text(E.norm()) << " at the centre, exact 0.897587; extinction " << text(extinction)
       << ", exact 1.52206\n";
  check(std::abs(E.norm() / 0.89758662 - 1) < 1e-2 && std::abs(extinction / 1.5220607 - 1) < 1e-2, "fields in glass");
}

// ---------------------------------------------------------------------------------------------------------------------
// Section 40.12: coupling with finite elements
// ---------------------------------------------------------------------------------------------------------------------

/// The cube of side 1 around the origin, cut into n x n x n hexahedra of order 1.
fe::Mesh<T, 3> cube(int n) {
  const fe::ElementKey key{fe::Family::Lagrange, fe::Shape::hexahedron, 1, {}};
  const fe::PointMatrix<T, 3> corners = fe::ScalarElement<T, 3>(key).dof_points();
  const int m = n + 1;
  fe::PointMatrix<T, 3> nodes(3, m * m * m);
  for (int i = 0; i < m * m * m; ++i) nodes.col(i) << i % m, (i / m) % m, i / (m * m);
  fe::IndexMatrix cells(8, n * n * n);
  for (int c = 0; c < n * n * n; ++c)
    for (int k = 0; k < 8; ++k) {
      const Eigen::Vector3i x = corners.col(k).array().round().cast<int>() + Eigen::Array3i(c % n, (c / n) % n, c / (n * n));
      cells(k, c) = x(0) + m * (x(1) + m * x(2));
    }
  fe::Mesh<T, 3> mesh(fe::PointMatrix<T, 3>(nodes.array() / n - 0.5));
  mesh.add_cells(key, cells);
  return mesh;
}

/// The wave exp(i k z) through the cube, whose index of refraction squared is 1 + contrast (1 - 2 |x|_inf).
void refraction(double contrast) {
  const double k = 3.5;
  const fe::Mesh<T, 3> body = cube(6);
  const fe::DerivedMesh<T, 2, 3> surface = fe::boundary(body);
  const fe::FunctionSpace<T, 3> U(body, fe::Family::Lagrange, 2);
  const fe::FunctionSpace<T, 2, 3> W(surface.mesh, fe::Family::Lagrange, 2);
  const fe::FunctionSpace<T, 2, 3> L(surface.mesh, fe::Family::DG, 1);
  fe::System<T, 3> system;
  system.add(U), system.add(W), system.add(L);

  // The finite elements, and what couples the spaces on the surface.
  const auto value = fe::Operator::value, grad = fe::Operator::grad;
  auto a = fe::bilinear_form<C>(U, U, 6);
  a.add(grad, grad, body).add(value, value, body, [=](fe::PointsIn<T, 3> x, fe::MatrixOut<C> out) {
    for (fe::Index q = 0; q < x.cols(); ++q)
      out(0, q) = -k * k * (1 + contrast * (1 - 2 * x.col(q).cwiseAbs().maxCoeff()));
  });
  auto c = fe::bilinear_form<C>(U, L, 6);
  c.add(value, value, surface, C(-1));
  auto t = fe::bilinear_form<C>(W, U, 6);
  t.add(value, value, surface, C(-1));
  auto m = fe::bilinear_form<C>(W, W, 6);
  m.add(value, value, surface.mesh);
  auto incident = fe::linear_form<C>(L, 6);
  incident.add(value, surface.mesh, [k](fe::PointsIn<T, 3> x, fe::MatrixOut<C> out) {
    for (fe::Index q = 0; q < x.cols(); ++q) out(0, q) = std::polar(1.0, k * x(2, q));
  });
  std::vector<Eigen::SparseMatrix<C>> sparse;
  fe::Matrix<C> b;
  fe::assemble(system, {a, c, t, m}, {incident}, sparse, b);

  // The boundary elements.
  const fe::BemModel<T, 3> model({fe::Medium<C>::acoustic(0, 1, 2 * pi / k, 1), fe::Medium<C>::acoustic(1, 1, 2 * pi / k, 1)},
                                 {{&surface.mesh, 1, 0}});
  auto K = fe::boundary_operator<C>(model, {{&L}}, {{&W}}), V = fe::boundary_operator<C>(model, {{&L}});
  K.add_local(0, value, 0, value, 0.5)
      .add(0, value, 0, value, fe::Side::outside, fe::helmholtz(fe::KernelPart::normal_y));
  V.add(0, value, 0, value, fe::Side::outside, fe::helmholtz());
  fe::MatrixOptions options;
  options.threads = 0;
  fe::HMatrix<C> HK, HV;
  fe::assemble(K, HK, options);
  fe::assemble(V, HV, options);

  // One block matrix: six blocks are not zero, four of them sparse.
  const std::vector<fe::Index> sizes = {U.num_dofs(), W.num_dofs(), L.num_dofs()};
  fe::BlockMatrix<C> A(sizes, sizes);
  A.put(0, 0, std::move(sparse[0]));
  A.put(0, 2, std::move(sparse[2]));
  A.put(1, 0, std::move(sparse[3]));
  A.put(1, 1, std::move(sparse[4]));
  A.put(2, 1, std::move(HK));
  A.put(2, 2, std::move(HV));
  A.set_clusters(0, std::make_shared<const fe::ClusterTree<T>>(U.dof_points(), options.clusters));

  fe::MatrixOptions coarse = options;
  coarse.hierarchical.tolerance = 1e-2;
  const fe::Decomposition<C> M(A.copy(), fe::Factorization::lu, coarse);
  fe::GmresOptions iterations;
  iterations.threads = 0;
  fe::Matrix<C> x = fe::Matrix<C>::Zero(A.rows(), 1);
  const auto result = fe::gmres(A, b, x, &M, iterations);
  const fe::PointMatrix<T, 3> points = U.dof_points();
  fe::Vector<C> wave(points.cols());
  for (fe::Index i = 0; i < points.cols(); ++i) wave(i) = std::polar(1.0, k * points(2, i));
  const double change = (x.col(0).head(points.cols()) - wave).norm() / wave.norm();
  cout << "contrast " << contrast << ": " << sizes[0] << " + " << sizes[1] << " + " << sizes[2] << " unknowns, "
       << result[0].iterations << " iterations; the wave changes by " << text(change, "%.2g") << " in the cube\n";
  check(result[0].converged && (contrast == 0 ? change < 1e-2 : change > 0.1), "coupling with finite elements");
}

}  // namespace

int main() {
  cout << std::boolalpha;
  try {
    const fe::Mesh<T, 2, 3> sphere = unit_sphere(2);
    media(sphere);
    kernels();
    operators(sphere);
    more_kernels();
    elasticity(sphere);
    decaying(sphere);
    coated_sphere();
    screen();
    low_frequency(sphere);
    ready_made_acoustics(sphere);
    ready_made_maxwell(sphere);
    fields_around(sphere);
    fields_in_glass(sphere);
    refraction(0);
    refraction(1);
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
  return 0;
}
