// Tests of the kernels: the Hankel functions against tabulated values of J, Y and K, across the bounds of their three
// methods and through their derivatives; the Laplace, Helmholtz and modified Helmholtz kernels against their closed
// forms, their parts against finite differences, Helmholtz at k = 0 against Laplace, modified Helmholtz against
// Helmholtz at k = i kappa, and their information.

#include <gtest/gtest.h>

#include <string>

#include <complex>
#include <random>

#include "bem_test_helpers.hpp"

namespace fe {
namespace {

using C = std::complex<double>;

C h0(C z) {
  C a, b;
  detail::hankel1(z, a, b);
  return a;
}
C h1(C z) {
  C a, b;
  detail::hankel1(z, a, b);
  return b;
}

TEST(BemKernels, HankelTabulated) {
  // H = J + i Y on the real axis (Abramowitz and Stegun, table 9.1).
  EXPECT_NEAR(std::abs(h0(1.0) - C(0.7651976865579666, 0.08825696421567696)), 0, 1e-15);
  EXPECT_NEAR(std::abs(h1(1.0) - C(0.44005058574493355, -0.7812128213002887)), 0, 1e-15);
  EXPECT_NEAR(std::abs(h0(10.0) - C(-0.2459357644513483, 0.05567116728359939)), 0, 1e-14);
  EXPECT_NEAR(std::abs(h1(10.0) - C(0.04347274616886144, 0.24901542420695388)), 0, 1e-14);
  // On the imaginary axis: H_0(i x) = -2 i K_0(x) / pi and H_1(i x) = -2 K_1(x) / pi (table 9.8).
  const struct {
    double x, k0, k1;
  } k[] = {{1, 0.42102443824070834, 0.6019072301972346},
           {5, 0.0036910983340425942, 0.004044613445452164},
           {10, 1.778006231616918e-05, 1.864877345382558e-05}};
  for (const auto& e : k) {
    EXPECT_NEAR(std::abs(h0(C(0, e.x)) - C(0, -2 * e.k0 / test::pi)), 0, 1e-15 * e.k0 + 1e-17) << e.x;
    EXPECT_NEAR(std::abs(h1(C(0, e.x)) - C(-2 * e.k1 / test::pi, 0)), 0, 1e-15 * e.k1 + 1e-17) << e.x;
  }
  EXPECT_THROW(h0(0.0), std::invalid_argument);
}

TEST(BemKernels, HankelDerivativesAndBounds) {
  // H_0' = -H_1 and H_1' = H_0 - H_1 / z, by centred differences, in the three regions and across their bounds.
  for (const C z : {C(0.3, 0.1), C(2, 1), C(3.9, 0.5), C(4.1, 0.5), C(7, 3), C(15, 0), C(19.9, 1), C(20.1, 1),
                    C(35, 5), C(60, 0.5)}) {
    const double step = 1e-5;
    const C d0 = (h0(z + step) - h0(z - step)) / (2 * step);
    const C d1 = (h1(z + step) - h1(z - step)) / (2 * step);
    const double scale = std::abs(h0(z)) + std::abs(h1(z));
    EXPECT_NEAR(std::abs(d0 + h1(z)), 0, 1e-8 * scale) << z;
    EXPECT_NEAR(std::abs(d1 - (h0(z) - h1(z) / z)), 0, 1e-8 * scale) << z;
  }
  // No jump at the bounds |z| = 4 and |z| = 20 between the methods: points 1e-14 apart in relative terms, where the
  // functions themselves change by about 1e-13.
  for (const double r : {4.0, 20.0})
    for (const double angle : {0.0, 0.7, 1.5}) {
      const C below = std::polar(r * (1 - 5e-15), angle), above = std::polar(r * (1 + 5e-15), angle);
      EXPECT_NEAR(std::abs(h0(below) - h0(above)), 0, 2e-12 * std::abs(h0(below))) << r << " " << angle;
      EXPECT_NEAR(std::abs(h1(below) - h1(above)), 0, 2e-12 * std::abs(h1(below))) << r << " " << angle;
    }
}

/// Random pairs of points and unit normals.
template <int SpaceDim>
struct Pairs {
  PointMatrix<double, SpaceDim> x, y, nx, ny, d;
  explicit Pairs(int n) {
    std::mt19937 random(7);
    std::uniform_real_distribution<double> u(-1, 1);
    const auto fill = [&](PointMatrix<double, SpaceDim>& m) {
      m.resize(SpaceDim, n);
      for (Index j = 0; j < n; ++j)
        for (int a = 0; a < SpaceDim; ++a) m(a, j) = u(random);
    };
    fill(x), fill(y), fill(nx), fill(ny);
    nx.colwise().normalize();
    ny.colwise().normalize();
    d = x - y;
  }
  KernelPoints<double, SpaceDim> points() const { return {x, y, nx, ny, d}; }
};

/// The value of a scalar kernel at one pair.
template <class K, int SpaceDim>
typename K::Scalar value_at(const K& k, const Eigen::Matrix<double, SpaceDim, 1>& x,
                            const Eigen::Matrix<double, SpaceDim, 1>& y, const Eigen::Matrix<double, SpaceDim, 1>& nx,
                            const Eigen::Matrix<double, SpaceDim, 1>& ny) {
  const Eigen::Matrix<double, SpaceDim, 1> d = x - y;
  Matrix<typename K::Scalar> v(1, 1);
  k(KernelPoints<double, SpaceDim>{x, y, nx, ny, d}, v);
  return v(0, 0);
}

/// Every part of a family of kernels against finite differences of its value part.
template <int SpaceDim, class Make>
void check_parts(Make&& make) {
  const Pairs<SpaceDim> p(20);
  const auto value = make(KernelPart::value);
  using S = typename decltype(value)::Scalar;
  Matrix<S> g(1, 20), dy(1, 20), dx(1, 20), grad(SpaceDim, 20), nn(1, 20);
  value(p.points(), g);
  make(KernelPart::normal_y)(p.points(), dy);
  make(KernelPart::normal_x)(p.points(), dx);
  make(KernelPart::gradient_x)(p.points(), grad);
  make(KernelPart::normals)(p.points(), nn);
  const double h = 1e-6;
  for (Index j = 0; j < 20; ++j) {
    using V = Eigen::Matrix<double, SpaceDim, 1>;
    const V x = p.x.col(j), y = p.y.col(j), nx = p.nx.col(j), ny = p.ny.col(j);
    const S along_y = (value_at(value, x, V(y + h * ny), nx, ny) - value_at(value, x, V(y - h * ny), nx, ny)) / (2 * h);
    const S along_x = (value_at(value, V(x + h * nx), y, nx, ny) - value_at(value, V(x - h * nx), y, nx, ny)) / (2 * h);
    const double scale = 1e-6 * (1 + std::abs(along_y) + std::abs(along_x));
    EXPECT_NEAR(std::abs(dy(0, j) - along_y), 0, scale);
    EXPECT_NEAR(std::abs(dx(0, j) - along_x), 0, scale);
    for (int a = 0; a < SpaceDim; ++a) {
      const V e = V::Unit(a);
      const S partial = (value_at(value, V(x + h * e), y, nx, ny) - value_at(value, V(x - h * e), y, nx, ny)) / (2 * h);
      EXPECT_NEAR(std::abs(grad(a, j) - partial), 0, 1e-6 * (1 + std::abs(partial)));
    }
    EXPECT_NEAR(std::abs(nn(0, j) - S(nx.dot(ny)) * g(0, j)), 0, 1e-14 * (1 + std::abs(g(0, j))));
  }
}

TEST(BemKernels, LaplaceClosedForms) {
  const Pairs<3> p3(5);
  Matrix<double> v(1, 5);
  Laplace<double, 3>{}(p3.points(), v);
  for (Index j = 0; j < 5; ++j) EXPECT_NEAR(v(0, j), 1 / (4 * test::pi * p3.d.col(j).norm()), 1e-15);
  const Pairs<2> p2(5);
  Laplace<double, 2>{}(p2.points(), v);
  for (Index j = 0; j < 5; ++j) EXPECT_NEAR(v(0, j), -std::log(p2.d.col(j).norm()) / (2 * test::pi), 1e-15);
  check_parts<2>([](KernelPart part) { return Laplace<double, 2>(part); });
  check_parts<3>([](KernelPart part) { return Laplace<double, 3>(part); });
}

TEST(BemKernels, HelmholtzClosedForms) {
  const C k(2, 0.3);
  const Pairs<3> p3(5);
  Matrix<C> v(1, 5);
  Helmholtz<double, 3>{k}(p3.points(), v);
  for (Index j = 0; j < 5; ++j) {
    const double r = p3.d.col(j).norm();
    EXPECT_NEAR(std::abs(v(0, j) - std::exp(C(0, 1) * k * r) / (4 * test::pi * r)), 0, 1e-15);
  }
  const Pairs<2> p2(5);
  Helmholtz<double, 2>{k}(p2.points(), v);
  for (Index j = 0; j < 5; ++j)
    EXPECT_NEAR(std::abs(v(0, j) - C(0, 0.25) * h0(k * p2.d.col(j).norm())), 0, 1e-15);
  check_parts<2>([k](KernelPart part) { return Helmholtz<double, 2>(k, part); });
  check_parts<3>([k](KernelPart part) { return Helmholtz<double, 3>(k, part); });
  // k = 0 in 3D is the Laplace kernel; in 2D it throws.
  for (const KernelPart part : {KernelPart::value, KernelPart::normal_y, KernelPart::gradient_x}) {
    Matrix<C> a(3, 5);
    Matrix<double> b(3, 5);
    a.setZero(), b.setZero();
    Helmholtz<double, 3>{0, part}(p3.points(), a.topRows(part == KernelPart::gradient_x ? 3 : 1));
    Laplace<double, 3>{part}(p3.points(), b.topRows(part == KernelPart::gradient_x ? 3 : 1));
    EXPECT_NEAR((a - b.cast<C>()).cwiseAbs().maxCoeff(), 0, 1e-14);
  }
  EXPECT_THROW((Helmholtz<double, 2>(C(0))), std::invalid_argument);
}

TEST(BemKernels, ModifiedHelmholtz) {
  const double kappa = 1.7;
  const Pairs<3> p3(5);
  Matrix<double> v(1, 5);
  ModifiedHelmholtz<double, 3>{kappa}(p3.points(), v);
  for (Index j = 0; j < 5; ++j) {
    const double r = p3.d.col(j).norm();
    EXPECT_NEAR(v(0, j), std::exp(-kappa * r) / (4 * test::pi * r), 1e-15);
  }
  // K_0(1) / (2 pi) at kappa r = 1 (Abramowitz and Stegun, table 9.8).
  const Eigen::Vector2d x(0.3, 0.2), y(0.3, 0.2 - 1 / kappa), n(0, 1);
  EXPECT_NEAR(value_at(ModifiedHelmholtz<double, 2>{kappa}, x, y, n, n), 0.42102443824070834 / (2 * test::pi), 1e-16);
  check_parts<2>([kappa](KernelPart part) { return ModifiedHelmholtz<double, 2>(kappa, part); });
  check_parts<3>([kappa](KernelPart part) { return ModifiedHelmholtz<double, 3>(kappa, part); });
  // Every part is that of Helmholtz at k = i kappa, and kappa = 0 in 3D is Laplace.
  const Pairs<2> p2(5);
  for (const KernelPart part : {KernelPart::value, KernelPart::normal_y, KernelPart::normal_x, KernelPart::gradient_x,
                                KernelPart::normals}) {
    const int rows = part == KernelPart::gradient_x ? 3 : 1;
    Matrix<double> m3(rows, 5), m2(rows, 5), l3(rows, 5);
    Matrix<C> h3(rows, 5), h2(rows, 5);
    ModifiedHelmholtz<double, 3>{kappa, part}(p3.points(), m3);
    Helmholtz<double, 3>{C(0, kappa), part}(p3.points(), h3);
    EXPECT_LE((m3.cast<C>() - h3).cwiseAbs().maxCoeff(), 1e-14 * h3.cwiseAbs().maxCoeff());
    ModifiedHelmholtz<double, 2>{kappa, part}(p2.points(), m2.topRows(part == KernelPart::gradient_x ? 2 : 1));
    Helmholtz<double, 2>{C(0, kappa), part}(p2.points(), h2.topRows(part == KernelPart::gradient_x ? 2 : 1));
    const Index r2 = part == KernelPart::gradient_x ? 2 : 1;
    EXPECT_LE((m2.topRows(r2).cast<C>() - h2.topRows(r2)).cwiseAbs().maxCoeff(), 1e-14 * h2.topRows(r2).cwiseAbs().maxCoeff());
    ModifiedHelmholtz<double, 3>{0, part}(p3.points(), m3);
    Laplace<double, 3>{part}(p3.points(), l3);
    EXPECT_LE((m3 - l3).cwiseAbs().maxCoeff(), 1e-14 * l3.cwiseAbs().maxCoeff());
  }
  EXPECT_EQ((ModifiedHelmholtz<double, 3>(kappa).info().decay), kappa);
  EXPECT_THROW((ModifiedHelmholtz<double, 3>(-1)), std::invalid_argument);
  EXPECT_THROW((ModifiedHelmholtz<double, 2>(0)), std::invalid_argument);
  // The family reads the screening of the medium, which must be real for this real kernel.
  EXPECT_EQ((modified_helmholtz().kernel<double, 3>(Medium<double>::screened(0, 2.5)).screening()), 2.5);
  EXPECT_EQ((modified_helmholtz().kernel<double, 3>(Medium<C>::screened(0, C(2.5, 0))).screening()), 2.5);
  EXPECT_THROW((modified_helmholtz().kernel<double, 3>(Medium<C>::screened(0, C(2.5, 1)))), std::invalid_argument);
}

/// A kernel on a batch against the same pairs one by one, with the points and the values inside larger matrices.
template <int D, class Kernel>
void check_batches(const Kernel& kernel, const std::string& name) {
  using S = typename Kernel::Scalar;
  for (const Index n : {1, 63, 64, 65, 200}) {
    const Pairs<D> p(static_cast<int>(n));
    const Index rows = Index(kernel.rows()) * kernel.cols();
    Matrix<S> batch = Matrix<S>::Constant(rows + 2, n + 1, S(7)), alone(rows, n);
    const bool difference = kernel.info().difference_only;
    const PointMatrix<double, D> none(D, 0);
    if (difference)  // such a kernel must not read the others
      kernel(KernelPoints<double, D>{none, none, none, none, p.d}, batch.block(1, 1, rows, n));
    else
      kernel(p.points(), batch.block(1, 1, rows, n));
    for (Index j = 0; j < n; ++j) {
      Matrix<S> one(rows, 1);
      kernel(KernelPoints<double, D>{p.x.middleCols(j, 1), p.y.middleCols(j, 1), p.nx.middleCols(j, 1),
                                     p.ny.middleCols(j, 1), p.d.middleCols(j, 1)},
             one);
      alone.col(j) = one;
    }
    EXPECT_LE((batch.block(1, 1, rows, n) - alone).norm(), 1e-14 * alone.norm()) << name << ", " << n << " pairs";
    batch.block(1, 1, rows, n).setConstant(S(7));
    EXPECT_EQ((batch.array() - S(7)).matrix().norm(), 0) << name << " writes beside its values";
  }
}

TEST(BemKernels, BatchesOfAnySize) {
  for (const KernelPart part : {KernelPart::value, KernelPart::normal_y, KernelPart::normal_x, KernelPart::gradient_x,
                                KernelPart::normals}) {
    const std::string name = "part " + std::to_string(int(part));
    check_batches<2>(Laplace<double, 2>(part), "Laplace 2D, " + name);
    check_batches<3>(Laplace<double, 3>(part), "Laplace 3D, " + name);
    check_batches<2>(Helmholtz<double, 2>(C(3, 1), part), "Helmholtz 2D, " + name);
    check_batches<3>(Helmholtz<double, 3>(C(3), part), "Helmholtz 3D, " + name);
    check_batches<3>(Helmholtz<double, 3>(C(3, 1), part), "lossy Helmholtz 3D, " + name);
    check_batches<3>(ModifiedHelmholtz<double, 3>(2, part), "modified Helmholtz 3D, " + name);
    if (int(part) > 2) continue;
    check_batches<2>(Lame<double, 2>(2, 1, part), "Lame 2D, " + name);
    check_batches<3>(Lame<double, 3>(2, 1, part), "Lame 3D, " + name);
    check_batches<3>(Stokes<double, 3>(2, part), "Stokes 3D, " + name);
    check_batches<3>(Navier<double, 3>(C(2), C(1), C(1), 1, part), "Navier 3D, " + name);
  }
  check_batches<3>(Maxwell<double>(C(3, 1)), "Maxwell, value");
  check_batches<3>(Maxwell<double>(C(3, 1), KernelPart::gradient_x), "Maxwell, curl");
}

TEST(BemKernels, WavesAtEveryDistance) {
  // The sine and the cosine against those of the standard library, whose argument has a rounding error of its own.
  const auto check = [](auto type, double epsilon) {
    using T = decltype(type);
    const Index n = 4000;
    PointMatrix<T, 3> d = PointMatrix<T, 3>::Zero(3, n);
    for (Index j = 0; j < n; ++j) d(0, j) = T(std::pow(10.0, -6 + 10 * double(j) / n));  // k r from 1e-6 to 1e4
    const PointMatrix<T, 3> none(3, 0);
    Matrix<std::complex<T>> v(1, n);
    Helmholtz<T, 3>{std::complex<T>(1)}(KernelPoints<T, 3>{none, none, none, none, d}, v);
    double worst = 0;
    for (Index j = 0; j < n; ++j) {
      const double r = double(d(0, j));
      const C exact = std::polar(1.0, r), value = C(v(0, j)) * (4 * test::pi * r);
      worst = std::max(worst, std::abs(value - exact) / (epsilon * (1 + r)));
    }
    std::printf("exp(i k r): at most %.1f epsilon (1 + k r)\n", worst);
    EXPECT_LT(worst, 8);
  };
  check(double(0), std::numeric_limits<double>::epsilon());
  check(float(0), std::numeric_limits<float>::epsilon());
}

TEST(BemKernels, Information) {
  using L2 = Laplace<double, 2>;
  using L3 = Laplace<double, 3>;
  using H3 = Helmholtz<double, 3>;
  EXPECT_EQ(L3().info().singularity, Singularity::weak);
  EXPECT_TRUE(L3().info().symmetric);
  EXPECT_EQ(L3(KernelPart::normal_y).info().singularity, Singularity::strong);
  EXPECT_FALSE(L3(KernelPart::normal_y).info().symmetric);
  EXPECT_EQ(L2(KernelPart::gradient_x).rows(), 2);
  EXPECT_EQ(H3(C(1, 0.5)).info().decay, 0.5);
  EXPECT_EQ(H3(C(1, 0)).info().decay, 0);
  // What the kernel reads.
  for (const KernelPart part : {KernelPart::value, KernelPart::gradient_x}) EXPECT_TRUE(L3(part).info().difference_only);
  for (const KernelPart part : {KernelPart::normal_y, KernelPart::normal_x, KernelPart::normals})
    EXPECT_FALSE(L3(part).info().difference_only);
  EXPECT_FALSE(KernelInfo<double>().difference_only);  // a kernel of the user that says nothing
  // The families read the wavenumber of the medium.
  const Medium<C> water = Medium<C>::acoustic(0, 1500, 1500, 1000);
  const Helmholtz<double, 3> h = helmholtz(KernelPart::normal_x).kernel<double, 3>(water);
  EXPECT_NEAR(std::abs(h.wavenumber() - C(2 * test::pi)), 0, 1e-14);
  EXPECT_EQ(h.part(), KernelPart::normal_x);
  // In float: the same values within single precision.
  const Pairs<3> p(5);
  const PointMatrix<float, 3> x = p.x.cast<float>(), y = p.y.cast<float>(), nx = p.nx.cast<float>(),
                              ny = p.ny.cast<float>(), d = p.d.cast<float>();
  Matrix<std::complex<float>> vf(1, 5);
  Matrix<C> vd(1, 5);
  Helmholtz<float, 3>{std::complex<float>(2, 0.3f)}(KernelPoints<float, 3>{x, y, nx, ny, d}, vf);
  Helmholtz<double, 3>{C(2, 0.3)}(p.points(), vd);
  EXPECT_LE((vf.cast<C>() - vd).cwiseAbs().maxCoeff() / vd.cwiseAbs().maxCoeff(), 1e-5);
}

}  // namespace
}  // namespace fe
