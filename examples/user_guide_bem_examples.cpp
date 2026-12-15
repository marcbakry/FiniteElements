// Every snippet of the sections of docs/user_guide.md on module bem (section 40), compiled and run; the printed values are
// those quoted in the guide, and each result is also checked, so that the ctest run fails if one changes. Built as the
// target fe_user_guide_bem_examples (options FE_BUILD_EXAMPLES and FE_ENABLE_BEM) and run by ctest as
// UserGuideBemExamples. When a snippet of the guide changes, change it here too.
#include <fe/fe.hpp>

#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <iostream>
#include <map>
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

/// The unit sphere: the octahedron refined `levels` times, curved triangles of order 2 with their nodes on the sphere,
/// oriented outwards (the helper of the guide's examples; any mesh of a sphere would do, such as one read from a file).
fe::Mesh<T, 2, 3> unit_sphere(int levels) {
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
  for (std::size_t k = 0; k < nodes.size(); ++k) coordinates.col(static_cast<fe::Index>(k)) = nodes[k];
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

}  // namespace

int main() {
  cout << std::boolalpha;
  try {
    const fe::Mesh<T, 2, 3> sphere = unit_sphere(2);
    media(sphere);
    kernels();
    operators(sphere);
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
  return 0;
}
