// Tests of the sources: each one against the equations of its fields, by centred differences, for complex wavenumbers
// and polarizations; their amplitudes against closed forms; float against double; and the errors.

#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <memory>
#include <vector>

#include "fe/bem/medium.hpp"
#include "fe/bem/sources.hpp"
#include "layered_acoustics.hpp"

namespace fe {
namespace {

using C = std::complex<double>;

template <int SpaceDim>
Matrix<C> pressure(const AcousticSource<double, SpaceDim>& s, C k, const PointMatrix<double, SpaceDim>& x) {
  Matrix<C> v = Matrix<C>::Constant(1 + SpaceDim, x.cols(), C(7, 7));  // what the caller had there must not matter
  s.incident(k, x, v);
  return v;
}

/// The derivatives along each axis of the `rows` values of f at x, by centred differences.
template <int SpaceDim, class F>
Matrix<C> differences(const Eigen::Matrix<double, SpaceDim, 1>& x, F&& f) {
  const double h = 1e-4;
  PointMatrix<double, SpaceDim> around(SpaceDim, 2 * SpaceDim);
  for (int a = 0; a < SpaceDim; ++a) {
    around.col(2 * a) = x + h * Eigen::Matrix<double, SpaceDim, 1>::Unit(a);
    around.col(2 * a + 1) = x - h * Eigen::Matrix<double, SpaceDim, 1>::Unit(a);
  }
  const Matrix<C> v = f(around);
  Matrix<C> d(v.rows(), SpaceDim);
  for (int a = 0; a < SpaceDim; ++a) d.col(a) = (v.col(2 * a) - v.col(2 * a + 1)) / (2 * h);
  return d;
}

template <int SpaceDim>
void check_acoustic(const AcousticSource<double, SpaceDim>& s, C k) {
  for (int point = 0; point < 3; ++point) {
    const Eigen::Matrix<double, SpaceDim, 1> x =
        Eigen::Vector3d(0.7 + point, -0.4, 0.3 * point).template head<SpaceDim>();
    const Matrix<C> v = pressure<SpaceDim>(s, k, x);
    const Matrix<C> d = differences<SpaceDim>(x, [&](const auto& y) { return pressure<SpaceDim>(s, k, y); });
    const double scale = v.cwiseAbs().maxCoeff();
    for (int a = 0; a < SpaceDim; ++a) EXPECT_LT(std::abs(d(0, a) - v(1 + a, 0)), 1e-6 * scale) << "gradient";
    C laplacian = 0;
    for (int a = 0; a < SpaceDim; ++a) laplacian += d(1 + a, a);
    EXPECT_LT(std::abs(laplacian + k * k * v(0, 0)), 1e-6 * scale) << "Helmholtz equation";
  }
}

TEST(BemSources, AcousticEquations) {
  for (const C k : {C(1.3), C(2, 0.4)}) {
    check_acoustic<2>(AcousticPlaneWave<double, 2>(1, 0, {3, -4}, C(0.5, 2)), k);
    check_acoustic<3>(AcousticPlaneWave<double, 3>(1, 0, {1, 2, -2}), k);
    check_acoustic<2>(AcousticPointSource<double, 2>(1, 0, {-0.5, 0.2}, C(0, 3)), k);
    check_acoustic<3>(AcousticPointSource<double, 3>(1, 0, {-0.5, 0.2, 0.4}), k);
  }
  check_acoustic<3>(AcousticPointSource<double, 3>(1, 0, {-0.5, 0.2, 0.4}), 0);
}

TEST(BemSources, ElectromagneticEquations) {
  const auto check = [](const ElectromagneticSource<double>& s, C k, C eta) {
    const auto fields = [&](const PointMatrix<double, 3>& x) {
      Matrix<C> v = Matrix<C>::Constant(6, x.cols(), C(7, 7));
      s.incident(k, eta, x, v);
      return v;
    };
    const auto curl = [](const Matrix<C>& d, int row) {
      return Eigen::Vector3cd(d(row + 2, 1) - d(row + 1, 2), d(row, 2) - d(row + 2, 0), d(row + 1, 0) - d(row, 1));
    };
    for (int point = 0; point < 3; ++point) {
      const Eigen::Vector3d x(0.7 + point, -0.4, 0.3 * point);
      const Matrix<C> v = fields(x), d = differences<3>(x, fields);
      const Eigen::Vector3cd E = v.col(0).head<3>(), H = v.col(0).tail<3>();
      const double scale = E.norm() + std::abs(eta) * H.norm();
      EXPECT_GT(H.norm(), 1e-3 * scale / std::abs(eta));
      EXPECT_LT((curl(d, 0) - C(0, 1) * k * eta * H).norm(), 1e-6 * scale) << "Faraday";
      EXPECT_LT((eta * curl(d, 3) + C(0, 1) * k * E).norm(), 1e-6 * scale) << "Ampere";
    }
  };
  for (const C k : {C(1.3), C(2, 0.4)}) {
    const C eta(1.7, -0.3);
    check(ElectromagneticPlaneWave<double>(1, 0, {1, 2, 2}, {2, 1, -2}), k, eta);
    // A circular polarization: e_1 + i e_2, both orthogonal to the direction.
    check(ElectromagneticPlaneWave<double>(1, 0, {0, 0, 2}, {1, C(0, 1), 0}), k, eta);
    check(ElectricDipole<double>(1, 0, {-0.5, 0.2, 0.4}, {1, C(0.3, 0.2), -2}), k, eta);
  }
}

TEST(BemSources, Amplitudes) {
  const C i(0, 1);
  const double k = 1.3;
  const Eigen::Vector3d x(0.3, -1, 2), y(1, 1, 0);
  EXPECT_LT(std::abs(pressure<3>(AcousticPlaneWave<double, 3>(1, 0, {0, 0, 5}, 2.0), k, x)(0, 0) -
                     2.0 * std::exp(i * k * 2.0)),
            1e-14);
  const double r = (x - y).norm();
  EXPECT_LT(std::abs(pressure<3>(AcousticPointSource<double, 3>(1, 0, y, i), k, x)(0, 0) -
                     i * std::exp(i * k * r) / (4 * constants::pi * r)),
            1e-15);
  const double r2 = (x - y).head<2>().norm();
  const test::CylindricalBessel b(k * r2, 1);
  EXPECT_LT(std::abs(pressure<2>(AcousticPointSource<double, 2>(1, 0, y.head<2>()), k, x.head<2>())(0, 0) -
                     0.25 * i * C(b.J[0], b.Y[0])),
            1e-14);
  // The wave carries E, and H = d ^ E / eta: along z with E along x, H is along y.
  Matrix<C> v(6, 1);
  ElectromagneticPlaneWave<double>(1, 0, {0, 0, 1}, {3, 0, 0}).incident(k, 2, x, v);
  Eigen::VectorXcd expected = Eigen::VectorXcd::Zero(6);
  expected(0) = 3.0 * std::exp(i * k * 2.0), expected(4) = expected(0) / 2.0;
  EXPECT_LT((v.col(0) - expected).norm(), 1e-14);
  // Close to a dipole of moment m, H is the field of Biot and Savart: m ^ r / (4 pi r^3).
  const Eigen::Vector3d m(1, -2, 0.5), d(1e-3, 2e-3, -1e-3);
  ElectricDipole<double>(1, 0, y, m.cast<C>()).incident(k, 2, Eigen::Vector3d(y + d), v);
  const Eigen::Vector3d biot = m.cross(d) / (4 * constants::pi * std::pow(d.norm(), 3));
  EXPECT_LT((v.col(0).tail<3>() - biot.cast<C>()).norm(), 1e-5 * biot.norm());
}

TEST(BemSources, Float) {
  const PointMatrix<float, 3> x = Eigen::Vector3f(0.3f, -1, 2);
  Matrix<std::complex<float>> v(6, 1), p(4, 1);
  Matrix<C> vd(6, 1), pd(4, 1);
  ElectricDipole<float>(1, 0, {1, 1, 0}, {1, 2, 3}).incident({1.3f, 0.1f}, 2, x, v);
  ElectricDipole<double>(1, 0, {1, 1, 0}, {1, 2, 3}).incident({1.3, 0.1}, 2, x.cast<double>(), vd);
  EXPECT_LT((v.cast<C>() - vd).norm(), 1e-5 * vd.norm());
  AcousticPlaneWave<float, 3>(1, 0, {1, 1, 0}).incident({1.3f, 0.1f}, x, p);
  AcousticPlaneWave<double, 3>(1, 0, {1, 1, 0}).incident({1.3, 0.1}, x.cast<double>(), pd);
  EXPECT_LT((p.cast<C>() - pd).norm(), 1e-5 * pd.norm());
}

TEST(BemSources, Errors) {
  EXPECT_THROW((AcousticPlaneWave<double, 3>(1, 0, {0, 0, 0})), std::invalid_argument);
  EXPECT_THROW((ElectromagneticPlaneWave<double>(1, 0, {0, 0, 0}, {1, 0, 0})), std::invalid_argument);
  EXPECT_THROW((ElectromagneticPlaneWave<double>(1, 0, {0, 0, 1}, {1, 0, 0.1})), std::invalid_argument);
  const AcousticPlaneWave<double, 2> wave(5, 3, {1, 0});
  EXPECT_EQ(wave.id(), 5);
  EXPECT_EQ(wave.medium(), 3);
}

}  // namespace
}  // namespace fe
