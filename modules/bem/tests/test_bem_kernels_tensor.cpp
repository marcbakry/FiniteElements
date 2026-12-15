// Tests of the tensor kernels: Lame (Kelvin's solution of elastostatics), Stokes (the Stokeslet and the stresslet),
// Navier (time-harmonic elastodynamics) and the dyadic function of Maxwell. Their values against closed forms; their
// tractions against the traction of finite differences of their values; the equations they solve, by finite
// differences away from the source; Navier against Lame at low frequency and across the bound of its series; Maxwell
// against the Helmholtz kernel; their families and their errors.

#include <gtest/gtest.h>

#include <complex>
#include <random>

#include "bem_test_helpers.hpp"

namespace fe {
namespace {

using C = std::complex<double>;

/// Random pairs of points (at distances between about 0.2 and 2) and unit normals.
template <int SpaceDim>
struct Pairs {
  PointMatrix<double, SpaceDim> x, y, nx, ny, d;
  explicit Pairs(int n, double scale = 1) {
    std::mt19937 random(11);
    std::uniform_real_distribution<double> u(-1, 1);
    const auto fill = [&](PointMatrix<double, SpaceDim>& m) {
      m.resize(SpaceDim, n);
      for (Index j = 0; j < n; ++j)
        for (int a = 0; a < SpaceDim; ++a) m(a, j) = u(random);
    };
    fill(x), fill(y), fill(nx), fill(ny);
    nx.colwise().normalize();
    ny.colwise().normalize();
    y = x + scale * (y - x);
    d = x - y;
  }
  KernelPoints<double, SpaceDim> points() const { return {x, y, nx, ny, d}; }
};

/// The matrix of a tensor kernel at one pair, SpaceDim x SpaceDim.
template <class K, int SpaceDim>
Eigen::Matrix<typename K::Scalar, SpaceDim, SpaceDim> tensor_at(const K& k, const Eigen::Matrix<double, SpaceDim, 1>& x,
                                                                const Eigen::Matrix<double, SpaceDim, 1>& y) {
  using V = Eigen::Matrix<double, SpaceDim, 1>;
  const V n = V::Unit(0), d = x - y;
  Matrix<typename K::Scalar> v(SpaceDim * SpaceDim, 1);
  k(KernelPoints<double, SpaceDim>{x, y, n, n, d}, v);
  return Eigen::Map<const Eigen::Matrix<typename K::Scalar, SpaceDim, SpaceDim>>(v.data());
}

/// The tractions of a tensor kernel (normal_y and normal_x) against those of centred differences of its value: for the
/// field w(y) = U(x - y) e_i at y and v(x) = U(x - y) e_j at x, the traction is lambda (div) n + mu (grad + grad^T) n,
/// or -p n + mu (grad + grad^T) n with the pressure of Stokes flow. `pressure(d)` gives the pressure vector P(d), whose
/// component i is the pressure at x of a unit force e_i at y (empty for a solid).
template <int SpaceDim, class Make, class S, class Pressure>
void check_tractions(Make&& make, S lambda, S mu, Pressure&& pressure, double tolerance) {
  using V = Eigen::Matrix<double, SpaceDim, 1>;
  using M = Eigen::Matrix<S, SpaceDim, SpaceDim>;
  const Pairs<SpaceDim> p(12);
  const auto value = make(KernelPart::value);
  Matrix<S> ty(SpaceDim * SpaceDim, 12), tx(SpaceDim * SpaceDim, 12);
  make(KernelPart::normal_y)(p.points(), ty);
  make(KernelPart::normal_x)(p.points(), tx);
  const double h = 1e-5;
  for (Index q = 0; q < 12; ++q) {
    const V x = p.x.col(q), y = p.y.col(q), ny = p.ny.col(q), nx = p.nx.col(q);
    // dU[k](i, j) = d U_ij / d d_k, d = x - y, by moving x.
    M dU[SpaceDim];
    for (int k = 0; k < SpaceDim; ++k)
      dU[k] = (tensor_at<decltype(value), SpaceDim>(value, V(x + h * V::Unit(k)), y) -
               tensor_at<decltype(value), SpaceDim>(value, V(x - h * V::Unit(k)), y)) /
              S(2 * h);
    const Eigen::Matrix<S, Eigen::Dynamic, 1> P = pressure(V(x - y));
    M expected_y, expected_x;
    for (int i = 0; i < SpaceDim; ++i)
      for (int j = 0; j < SpaceDim; ++j) {
        S div_i = 0, div_j = 0, sym_y = 0, sym_x = 0;
        for (int m = 0; m < SpaceDim; ++m) div_i += dU[m](i, m), div_j += dU[m](m, j);
        for (int k = 0; k < SpaceDim; ++k) {
          sym_y += (dU[k](i, j) + dU[j](i, k)) * S(ny(k));
          sym_x += (dU[k](i, j) + dU[i](k, j)) * S(nx(k));
        }
        // lambda div becomes -p for Stokes flow: lambda d_m U_im -> -P_i.
        const S volume_y = P.size() > 0 ? -P(i) : lambda * div_i, volume_x = P.size() > 0 ? -P(j) : lambda * div_j;
        expected_y(i, j) = -(volume_y * S(ny(j)) + mu * sym_y);
        expected_x(i, j) = volume_x * S(nx(i)) + mu * sym_x;
      }
    const Eigen::Map<const M> got_y(ty.col(q).data()), got_x(tx.col(q).data());
    const double scale = expected_y.cwiseAbs().maxCoeff() + expected_x.cwiseAbs().maxCoeff();
    EXPECT_LE((got_y - expected_y).cwiseAbs().maxCoeff(), tolerance * scale) << "pair " << q;
    EXPECT_LE((got_x - expected_x).cwiseAbs().maxCoeff(), tolerance * scale) << "pair " << q;
  }
}

/// The residual of an equation of the columns u of U(x - y), at x away from y, by centred differences of step h:
/// mu lap u + (lambda + mu) grad div u + rho omega^2 u (Navier; Lame with omega = 0), relative to mu |lap u|.
template <int SpaceDim, class K, class S>
double navier_residual(const K& k, const Eigen::Matrix<double, SpaceDim, 1>& x, const Eigen::Matrix<double, SpaceDim, 1>& y,
                       S lambda, S mu, S rho_omega2, double h) {
  using V = Eigen::Matrix<double, SpaceDim, 1>;
  using M = Eigen::Matrix<S, SpaceDim, SpaceDim>;
  const auto U = [&](const V& at) { return tensor_at<K, SpaceDim>(k, at, y); };
  const M u = U(x);
  M lap = M::Zero(), grad_div = M::Zero();
  for (int a = 0; a < SpaceDim; ++a) {
    const V ea = h * V::Unit(a);
    lap += (U(V(x + ea)) - S(2) * u + U(V(x - ea))) / S(h * h);
    // Row a of grad div: d_a of sum_i d_i U_ij.
    for (int i = 0; i < SpaceDim; ++i) {
      const V ei = h * V::Unit(i);
      const M second = a == i ? M((U(V(x + ea)) - S(2) * u + U(V(x - ea))) / S(h * h))
                              : M((U(V(x + ea + ei)) - U(V(x + ea - ei)) - U(V(x - ea + ei)) + U(V(x - ea - ei))) /
                                  S(4 * h * h));
      grad_div.row(a) += second.row(i);
    }
  }
  const M residual = mu * lap + (lambda + mu) * grad_div + rho_omega2 * u;
  return residual.cwiseAbs().maxCoeff() / (std::abs(mu) * lap.cwiseAbs().maxCoeff());
}

TEST(BemKernelsTensor, LameAndStokesClosedForms) {
  const double lambda = 2.0, mu = 0.7, nu = lambda / (2 * (lambda + mu));
  const Pairs<3> p3(4);
  const Pairs<2> p2(4);
  Matrix<double> v3(9, 4), s3(9, 4), v2(4, 4), s2(4, 4);
  Lame<double, 3>{lambda, mu}(p3.points(), v3);
  Stokes<double, 3>{mu}(p3.points(), s3);
  Lame<double, 2>{lambda, mu}(p2.points(), v2);
  Stokes<double, 2>{mu}(p2.points(), s2);
  for (Index q = 0; q < 4; ++q) {
    const Eigen::Vector3d d3 = p3.d.col(q);
    const double r3 = d3.norm();
    const Eigen::Matrix3d kelvin = ((3 - 4 * nu) * Eigen::Matrix3d::Identity() + d3 * d3.transpose() / (r3 * r3)) /
                                   (16 * test::pi * mu * (1 - nu) * r3);
    const Eigen::Matrix3d stokeslet = (Eigen::Matrix3d::Identity() + d3 * d3.transpose() / (r3 * r3)) / (8 * test::pi * mu * r3);
    EXPECT_LE((Eigen::Map<const Eigen::Matrix3d>(v3.col(q).data()) - kelvin).cwiseAbs().maxCoeff(), 1e-15);
    EXPECT_LE((Eigen::Map<const Eigen::Matrix3d>(s3.col(q).data()) - stokeslet).cwiseAbs().maxCoeff(), 1e-15);
    const Eigen::Vector2d d2 = p2.d.col(q);
    const double r2 = d2.norm();
    const Eigen::Matrix2d kelvin2 = (-(3 - 4 * nu) * std::log(r2) * Eigen::Matrix2d::Identity() + d2 * d2.transpose() / (r2 * r2)) /
                                    (8 * test::pi * mu * (1 - nu));
    const Eigen::Matrix2d stokeslet2 = (-std::log(r2) * Eigen::Matrix2d::Identity() + d2 * d2.transpose() / (r2 * r2)) /
                                       (4 * test::pi * mu);
    EXPECT_LE((Eigen::Map<const Eigen::Matrix2d>(v2.col(q).data()) - kelvin2).cwiseAbs().maxCoeff(), 1e-15);
    EXPECT_LE((Eigen::Map<const Eigen::Matrix2d>(s2.col(q).data()) - stokeslet2).cwiseAbs().maxCoeff(), 1e-15);
  }
  // The stresslet: 3 (d^ . n_y) d^ d^T / (4 pi r^2) in 3D.
  Stokes<double, 3>{mu, KernelPart::normal_y}(p3.points(), s3);
  const Eigen::Vector3d d = p3.d.col(0), n = p3.ny.col(0);
  const double r = d.norm();
  const Eigen::Matrix3d stresslet = 3 * (d.dot(n) / r) * d * d.transpose() / (r * r) / (4 * test::pi * r * r);
  EXPECT_LE((Eigen::Map<const Eigen::Matrix3d>(s3.col(0).data()) - stresslet).cwiseAbs().maxCoeff(), 1e-15);
}

TEST(BemKernelsTensor, Tractions) {
  const double lambda = 2.0, mu = 0.7;
  // An empty pressure means a solid: the Lame coefficients give the volume term.
  const auto lame2 = [&](KernelPart part) { return Lame<double, 2>(lambda, mu, part); };
  const auto lame3 = [&](KernelPart part) { return Lame<double, 3>(lambda, mu, part); };
  check_tractions<2>(lame2, lambda, mu, [](const Eigen::Vector2d&) { return Eigen::Matrix<double, Eigen::Dynamic, 1>(); }, 1e-8);
  check_tractions<3>(lame3, lambda, mu, [](const Eigen::Vector3d&) { return Eigen::Matrix<double, Eigen::Dynamic, 1>(); }, 1e-8);
  // Stokes: the pressure of a unit force e_i at y, seen at x, is d_i / (4 pi r^3) in 3D and d_i / (2 pi r^2) in 2D.
  check_tractions<2>([&](KernelPart part) { return Stokes<double, 2>(mu, part); }, 0.0, mu,
                     [](const Eigen::Vector2d& d) { return Eigen::Matrix<double, Eigen::Dynamic, 1>(d / (2 * test::pi * d.squaredNorm())); },
                     1e-8);
  check_tractions<3>([&](KernelPart part) { return Stokes<double, 3>(mu, part); }, 0.0, mu,
                     [](const Eigen::Vector3d& d) {
                       return Eigen::Matrix<double, Eigen::Dynamic, 1>(d / (4 * test::pi * std::pow(d.norm(), 3)));
                     },
                     1e-8);
  // Navier, with complex (damped) coefficients, below and above the bound of its series (|k_s r| = 1 in 3D, 2 in 2D).
  const C cl(2.0, -0.1), cm(0.7, -0.05), rho(1.3, 0);
  for (const double frequency : {0.05, 0.6}) {
    check_tractions<2>([&](KernelPart part) { return Navier<double, 2>(cl, cm, rho, frequency, part); }, cl, cm,
                       [](const Eigen::Vector2d&) { return Eigen::Matrix<C, Eigen::Dynamic, 1>(); }, 1e-7);
    check_tractions<3>([&](KernelPart part) { return Navier<double, 3>(cl, cm, rho, frequency, part); }, cl, cm,
                       [](const Eigen::Vector3d&) { return Eigen::Matrix<C, Eigen::Dynamic, 1>(); }, 1e-7);
  }
}

TEST(BemKernelsTensor, Equations) {
  const double lambda = 2.0, mu = 0.7, rho = 1.3, frequency = 0.4;
  const double omega2 = std::pow(2 * test::pi * frequency, 2);
  const Eigen::Vector3d y3(0.1, -0.2, 0.3);
  const Eigen::Vector2d y2(0.1, -0.2);
  for (const double distance : {0.3, 1.0, 2.5}) {
    const Eigen::Vector3d x3 = y3 + distance * Eigen::Vector3d(0.6, 0.48, 0.64);
    const Eigen::Vector2d x2 = y2 + distance * Eigen::Vector2d(0.6, 0.8);
    // Centred differences of step h err by about (h / r)^2 = 4e-8; a wrong term of the tensor would leave O(1).
    const double h = 2e-4 * distance, tolerance = 2e-6;
    EXPECT_LE(navier_residual<3>(Lame<double, 3>(lambda, mu), x3, y3, lambda, mu, 0.0, h), tolerance) << distance;
    EXPECT_LE(navier_residual<2>(Lame<double, 2>(lambda, mu), x2, y2, lambda, mu, 0.0, h), tolerance) << distance;
    EXPECT_LE(navier_residual<3>(Navier<double, 3>(lambda, mu, rho, frequency), x3, y3, C(lambda), C(mu), C(rho * omega2), h),
              tolerance)
        << distance;
    EXPECT_LE(navier_residual<2>(Navier<double, 2>(lambda, mu, rho, frequency), x2, y2, C(lambda), C(mu), C(rho * omega2), h),
              tolerance)
        << distance;
    // Stokes flow: the Stokeslet is divergence free.
    const Stokes<double, 3> stokes(mu);
    Eigen::Vector3d divergence = Eigen::Vector3d::Zero();
    for (int a = 0; a < 3; ++a) {
      const Eigen::Vector3d e = h * Eigen::Vector3d::Unit(a);
      divergence += ((tensor_at<Stokes<double, 3>, 3>(stokes, x3 + e, y3) - tensor_at<Stokes<double, 3>, 3>(stokes, x3 - e, y3)) /
                     (2 * h))
                        .row(a)
                        .transpose();
    }
    const double size = tensor_at<Stokes<double, 3>, 3>(stokes, x3, y3).norm() / distance;
    EXPECT_LE(divergence.norm(), 1e-6 * size) << distance;
  }
}

TEST(BemKernelsTensor, NavierLimits) {
  const double lambda = 2.0, mu = 0.7, rho = 1.3;
  // At low frequency, Navier tends to Lame, for every part: at k_s r about 1e-7 the difference is about k_s r.
  const Pairs<3> p3(6);
  const Pairs<2> p2(6);
  for (const KernelPart part : {KernelPart::value, KernelPart::normal_y, KernelPart::normal_x}) {
    Matrix<C> n3(9, 6), n2(4, 6);
    Matrix<double> l3(9, 6), l2(4, 6);
    Navier<double, 3>{lambda, mu, rho, 1e-8, part}(p3.points(), n3);
    Lame<double, 3>{lambda, mu, part}(p3.points(), l3);
    Navier<double, 2>{lambda, mu, rho, 1e-8, part}(p2.points(), n2);
    Lame<double, 2>{lambda, mu, part}(p2.points(), l2);
    EXPECT_LE((n3 - l3.cast<C>()).cwiseAbs().maxCoeff(), 1e-6 * l3.cwiseAbs().maxCoeff());
    // In 2D the logarithm of the value differs by a constant, log(k), which the tractions do not see.
    if (part != KernelPart::value) EXPECT_LE((n2 - l2.cast<C>()).cwiseAbs().maxCoeff(), 1e-6 * l2.cwiseAbs().maxCoeff());
  }
  // No jump at the bound of the series: two distances 1e-12 apart in relative terms on each side.
  for (const int dim : {2, 3}) {
    const Navier<double, 3> n3(lambda, mu, rho, 0.3);
    const double bound = (dim == 3 ? 1.0 : 2.0) / std::abs(n3.shear_wavenumber());
    for (const KernelPart part : {KernelPart::value, KernelPart::normal_y}) {
      const auto at = [&](double r) {
        Matrix<C> v(dim * dim, 1);
        if (dim == 3) {
          const Eigen::Vector3d x(r * 0.6, r * 0.8, 0), y = Eigen::Vector3d::Zero(), n(0.6, 0, 0.8), d = x - y;
          Navier<double, 3>{lambda, mu, rho, 0.3, part}(KernelPoints<double, 3>{x, y, n, n, d}, v);
        } else {
          const Eigen::Vector2d x(r * 0.6, r * 0.8), y = Eigen::Vector2d::Zero(), n(0.8, -0.6), d = x - y;
          Navier<double, 2>{lambda, mu, rho, 0.3, part}(KernelPoints<double, 2>{x, y, n, n, d}, v);
        }
        return v;
      };
      const Matrix<C> below = at(bound * (1 - 1e-12)), above = at(bound * (1 + 1e-12));
      EXPECT_LE((below - above).cwiseAbs().maxCoeff(), 1e-11 * below.cwiseAbs().maxCoeff()) << dim;
    }
  }
}

TEST(BemKernelsTensor, Maxwell) {
  const C k(2, 0.3);
  const Pairs<3> p(6);
  Matrix<C> dyadic(9, 6), curl(9, 6), grad(3, 6), g(1, 6);
  Maxwell<double>{k}(p.points(), dyadic);
  Maxwell<double>{k, KernelPart::gradient_x}(p.points(), curl);
  Helmholtz<double, 3>{k, KernelPart::gradient_x}(p.points(), grad);
  Helmholtz<double, 3>{k}(p.points(), g);
  const double h = 1e-4;
  for (Index q = 0; q < 6; ++q) {
    // The curl: the matrix of the cross product with grad_x G.
    const Eigen::Vector3cd gq = grad.col(q);
    Eigen::Matrix3cd cross;
    cross << 0, -gq(2), gq(1), gq(2), 0, -gq(0), -gq(1), gq(0), 0;
    EXPECT_LE((Eigen::Map<const Eigen::Matrix3cd>(curl.col(q).data()) - cross).cwiseAbs().maxCoeff(), 1e-15);
    // The dyadic function: G I + grad grad G / k^2, by centred differences of the Helmholtz kernel.
    const auto G = [&](const Eigen::Vector3d& x) {
      const Eigen::Vector3d y = p.y.col(q), n = p.nx.col(q), d = x - y;
      Matrix<C> v(1, 1);
      Helmholtz<double, 3>{k}(KernelPoints<double, 3>{x, y, n, n, d}, v);
      return v(0, 0);
    };
    const Eigen::Vector3d x = p.x.col(q);
    Eigen::Matrix3cd expected = g(0, q) * Eigen::Matrix3cd::Identity();
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) {
        const Eigen::Vector3d ea = h * Eigen::Vector3d::Unit(a), eb = h * Eigen::Vector3d::Unit(b);
        expected(a, b) += (G(x + ea + eb) - G(x + ea - eb) - G(x - ea + eb) + G(x - ea - eb)) / (4 * h * h) / (k * k);
      }
    EXPECT_LE((Eigen::Map<const Eigen::Matrix3cd>(dyadic.col(q).data()) - expected).cwiseAbs().maxCoeff(),
              1e-6 * expected.cwiseAbs().maxCoeff());
  }
  EXPECT_EQ(Maxwell<double>(k).info().singularity, Singularity::hyper);
  EXPECT_EQ(Maxwell<double>(k, KernelPart::gradient_x).info().singularity, Singularity::strong);
  EXPECT_EQ(Maxwell<double>(k).info().decay, 0.3);
  EXPECT_THROW((Maxwell<double>(C(0))), std::invalid_argument);
  EXPECT_THROW((Maxwell<double>(k, KernelPart::normal_y)), std::invalid_argument);
}

TEST(BemKernelsTensor, FamiliesAndErrors) {
  using C3 = Medium<C>;
  const C3 steel = C3::elastic(0, 1000, C(121e9), C(81e9), C(7850));
  const Lame<double, 3> lame3 = lame(KernelPart::normal_y).kernel<double, 3>(steel);
  EXPECT_EQ(lame3.lambda(), 121e9);
  EXPECT_EQ(lame3.mu(), 81e9);
  EXPECT_EQ(lame3.part(), KernelPart::normal_y);
  const Navier<double, 3> navier3 = navier().kernel<double, 3>(steel);
  EXPECT_LE(std::abs(navier3.shear_wavenumber() - steel.shear_wavenumber()), 1e-14 * std::abs(steel.shear_wavenumber()));
  EXPECT_LE(std::abs(navier3.pressure_wavenumber() - steel.pressure_wavenumber()),
            1e-14 * std::abs(steel.pressure_wavenumber()));
  EXPECT_EQ((stokes().kernel<double, 2>(Medium<double>::viscous(0, 1e-3)).viscosity()), 1e-3);
  const Maxwell<double> maxwell3 = maxwell(KernelPart::gradient_x).kernel<double, 3>(C3::electromagnetic(0, 1e9, C(4)));
  EXPECT_LE(std::abs(maxwell3.wavenumber() - C3::electromagnetic(0, 1e9, C(4)).wavenumber()), 1e-6);
  // A damped solid is complex: Lame, which is real, refuses it; Navier decays at the smaller rate of its two waves.
  const C3 damped = C3::elastic(0, 1000, C(121e9, -1e9), C(81e9, -2e9), C(7850));
  EXPECT_THROW((lame().kernel<double, 3>(damped)), std::invalid_argument);
  const Navier<double, 3> lossy = navier().kernel<double, 3>(damped);
  EXPECT_GT(lossy.info().decay, 0);
  EXPECT_EQ(lossy.info().decay, std::min(lossy.shear_wavenumber().imag(), lossy.pressure_wavenumber().imag()));
  // Information.
  EXPECT_EQ((Lame<double, 3>(1, 1).info().singularity), Singularity::weak);
  EXPECT_TRUE((Lame<double, 3>(1, 1).info().symmetric));
  EXPECT_EQ((Stokes<double, 2>(1, KernelPart::normal_x).info().singularity), Singularity::strong);
  EXPECT_EQ((Lame<double, 2>(1, 1).rows()), 2);
  EXPECT_EQ((Navier<double, 3>(1, 1, 1, 1).cols()), 3);
  // Errors.
  EXPECT_THROW((Lame<double, 3>(1, 0)), std::invalid_argument);
  EXPECT_THROW((Lame<double, 3>(-1, 1)), std::invalid_argument);  // bulk modulus -1 + 2/3 < 0
  EXPECT_NO_THROW((Lame<double, 2>(-0.5, 1)));                    // plane strain: lambda + mu > 0
  EXPECT_THROW((Lame<double, 3>(1, 1, KernelPart::gradient_x)), std::invalid_argument);
  EXPECT_THROW((Stokes<double, 3>(0)), std::invalid_argument);
  EXPECT_THROW((Stokes<double, 3>(1, KernelPart::normals)), std::invalid_argument);
  EXPECT_THROW((Navier<double, 3>(1, 1, 1, 0)), std::invalid_argument);
  EXPECT_THROW((Navier<double, 3>(1, 0, 1, 1)), std::invalid_argument);
  // Symmetry of the values: U(x, y) = U(y, x)^T.
  const Pairs<3> p(3);
  Matrix<C> a(9, 3), b(9, 3);
  const Navier<double, 3> n(2, 0.7, 1.3, 0.4);
  n(p.points(), a);
  const PointMatrix<double, 3> minus = -p.d;
  n(KernelPoints<double, 3>{p.y, p.x, p.ny, p.nx, minus}, b);
  for (Index q = 0; q < 3; ++q)
    EXPECT_LE((Eigen::Map<const Eigen::Matrix3cd>(a.col(q).data()) - Eigen::Map<const Eigen::Matrix3cd>(b.col(q).data()).transpose())
                  .cwiseAbs()
                  .maxCoeff(),
              1e-15);
  // In float: Lame within single precision.
  const PointMatrix<float, 3> xf = p.x.cast<float>(), yf = p.y.cast<float>(), nf = p.nx.cast<float>(), df = p.d.cast<float>();
  Matrix<float> lf(9, 3);
  Matrix<double> ld(9, 3);
  Lame<float, 3>{2, 0.7f, KernelPart::normal_x}(KernelPoints<float, 3>{xf, yf, nf, nf, df}, lf);
  Lame<double, 3>{2, 0.7, KernelPart::normal_x}(KernelPoints<double, 3>{p.x, p.y, p.nx, p.nx, p.d}, ld);
  EXPECT_LE((lf.cast<double>() - ld).cwiseAbs().maxCoeff(), 1e-5 * ld.cwiseAbs().maxCoeff());
}

}  // namespace
}  // namespace fe
