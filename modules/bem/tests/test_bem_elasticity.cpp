// Tests of the operators of the tensor kernels and of modified Helmholtz on curved meshes, by identities of their
// representation formulas: the rigid motions, which the double layer of elastostatics and of Stokes flow reproduces
// (1/2 I + K) u = 0, and the field of a source outside the domain, whose traces satisfy (1/2 I + K) u = V t inside
// (Lame, Stokes, Navier and modified Helmholtz, in 3D on the sphere and in 2D on the circle). The residuals of the
// interpolated fields converge like the interpolation error, h^2.

#include <gtest/gtest.h>

#include <complex>
#include <cstdio>

#include "bem_test_helpers.hpp"

namespace fe {
namespace {

using C = std::complex<double>;
template <int SpaceDim>
using RealModel = BemModel<double, SpaceDim, Medium<double>>;
template <int SpaceDim>
using ComplexModel = BemModel<double, SpaceDim, Medium<C>>;

/// The mesh of the unit sphere (3D, `level` refinements of the octahedron) or of the unit circle (2D, 8 2^level lines),
/// curved of order 2, with normals out of the ball.
template <int SpaceDim>
Mesh<double, SpaceDim - 1, SpaceDim> ball_boundary(int level) {
  if constexpr (SpaceDim == 3)
    return test::sphere<double>(level, 2);
  else
    return test::circle<double>(8 << level, 2);
}

/// The values of a field at the DOF points of a Lagrange space with `copies` copies, copy-major: f(x, n) writes the
/// copies at the point x of the unit sphere or circle, whose normal is n = x.
template <class S, int SpaceDim, class F>
Vector<S> interpolate_copies(const FunctionSpace<double, SpaceDim - 1, SpaceDim>& space, int copies, F&& f) {
  const PointMatrix<double, SpaceDim> x = space.dof_points();
  const Index n = x.cols();
  Vector<S> u(copies * n);
  for (Index k = 0; k < n; ++k) {
    const Eigen::Matrix<double, SpaceDim, 1> point = x.col(k), normal = point.normalized();
    const Eigen::Matrix<S, Eigen::Dynamic, 1> v = f(point, normal);
    for (int c = 0; c < copies; ++c) u(c * n + k) = v(c);
  }
  return u;
}

/// The field of a kernel K at x from a source at z outside the ball, in the direction e (a vector for a tensor kernel,
/// the scalar 1 otherwise): the value part gives the field u, the normal_x part its traction (or normal derivative) t.
template <class K, int SpaceDim>
Eigen::Matrix<typename K::Scalar, Eigen::Dynamic, 1> source_field(const K& kernel, const Eigen::Matrix<double, SpaceDim, 1>& x,
                                                                  const Eigen::Matrix<double, SpaceDim, 1>& n,
                                                                  const Eigen::Matrix<double, SpaceDim, 1>& z,
                                                                  const Eigen::VectorXd& e) {
  const Eigen::Matrix<double, SpaceDim, 1> d = x - z;
  const int rows = kernel.rows(), cols = kernel.cols();
  Matrix<typename K::Scalar> v(rows * cols, 1);
  kernel(KernelPoints<double, SpaceDim>{x, z, n, n, d}, v);
  return Eigen::Map<const Matrix<typename K::Scalar>>(v.data(), rows, cols) * e.cast<typename K::Scalar>();
}

/// The relative residual |(1/2 M + K) u - V t| / |V t| for the field of a source outside the ball, with the family
/// `family` in the medium inside the ball; `copies` = SpaceDim for the tensor kernels, 1 for the scalar ones.
template <class S, int SpaceDim, class Model, class Family, class Make>
double representation_residual(const Model& model, const FunctionSpace<double, SpaceDim - 1, SpaceDim>& p1, int copies,
                               Family&& family, Make&& make) {
  auto V = boundary_operator<S>(model, {{&p1, copies}});
  V.add(0, Operator::value, 0, Operator::value, Side::inside, family(KernelPart::value));
  auto K = boundary_operator<S>(model, {{&p1, copies}});
  K.add(0, Operator::value, 0, Operator::value, Side::inside, family(KernelPart::normal_y));
  K.add_local(0, Operator::value, 0, Operator::value, S(0.5));
  MatrixOptions options;
  options.threads = 0;
  Matrix<S> v, k;
  assemble(V, v, options);
  assemble(K, k, options);
  Eigen::Matrix<double, SpaceDim, 1> z;
  // The source at about 3 from the centre: the residuals measure the operators more than the interpolation of the
  // fields (Laplace gives 5e-2 then 9e-3 on the sphere).
  if constexpr (SpaceDim == 3)
    z << 2.4, -1.5, 1.2;
  else
    z << 2.4, -1.5;
  const Eigen::VectorXd e = copies == 1 ? Eigen::VectorXd(Eigen::VectorXd::Ones(1))
                                        : Eigen::VectorXd(Eigen::VectorXd::LinSpaced(copies, 1.0, 0.3));
  const auto value = make(KernelPart::value), traction = make(KernelPart::normal_x);
  const Vector<S> u = interpolate_copies<S, SpaceDim>(p1, copies, [&](const auto& x, const auto& n) {
    return source_field<decltype(value), SpaceDim>(value, x, n, z, e);
  });
  const Vector<S> t = interpolate_copies<S, SpaceDim>(p1, copies, [&](const auto& x, const auto& n) {
    return source_field<decltype(traction), SpaceDim>(traction, x, n, z, e);
  });
  return (k * u - v * t).norm() / (v * t).norm();
}

/// The residuals on two meshes, the second refined once: printed, below `bound` on the finer one, and divided by at least
/// `factor` (about 4 for h^2).
template <int SpaceDim, class F>
void expect_converges(const char* name, F&& residual, double bound, double factor = 3) {
  const double coarse = residual(1), fine = residual(2);
  std::printf("%s: %.2e, then %.2e\n", name, coarse, fine);
  EXPECT_LT(fine, bound) << name;
  EXPECT_LT(fine, coarse / factor) << name;
}

TEST(BemElasticity, RigidMotions) {
  // The rigid motions of the ball are fields without traction, so (1/2 I + K) u = 0, for Lame and for Stokes flow. The
  // translations are constant and converge like (1/2 I + K) 1 of Laplace (2.6e-3, then 4e-4); the rotations are linear
  // in x, which P1 interpolates on the curved cells with an error of h^2, and converge more slowly.
  const auto residual = [](int level, auto&& family, auto&& medium, bool rotations) {
    const Mesh<double, 2, 3> mesh = ball_boundary<3>(level);
    const RealModel<3> model({medium, Medium<double>::other(1)}, {{&mesh, 0, 1}});
    const FunctionSpace<double, 2, 3> p1(mesh, Family::Lagrange, 1);
    auto K = boundary_operator<double>(model, {{&p1, 3}});
    K.add(0, Operator::value, 0, Operator::value, Side::inside, family(KernelPart::normal_y));
    K.add_local(0, Operator::value, 0, Operator::value, 0.5);
    auto M = boundary_operator<double>(model, {{&p1, 3}});
    M.add_local(0, Operator::value, 0, Operator::value, 0.5);
    MatrixOptions options;
    options.threads = 0;
    Matrix<double> k, m;
    assemble(K, k, options);
    assemble(M, m);
    double worst = 0;
    for (int a = 0; a < 3; ++a) {
      const Vector<double> u = interpolate_copies<double, 3>(p1, 3, [&](const Eigen::Vector3d& x, const Eigen::Vector3d&) {
        const Eigen::Vector3d e = Eigen::Vector3d::Unit(a);
        return Eigen::VectorXd(rotations ? Eigen::Vector3d(e.cross(x)) : e);
      });
      worst = std::max(worst, (k * u).norm() / (m * u).norm());
    }
    return worst;
  };
  const Medium<double> steel = Medium<double>::elastic(0, 0, 2.0, 0.7, 1.0), fluid = Medium<double>::viscous(0, 0.7);
  expect_converges<3>("translations, Lame", [&](int level) { return residual(level, lame, steel, false); }, 1e-3, 4);
  expect_converges<3>("rotations, Lame", [&](int level) { return residual(level, lame, steel, true); }, 6e-3, 2);
  expect_converges<3>("translations, Stokes", [&](int level) { return residual(level, stokes, fluid, false); }, 1e-3, 4);
  expect_converges<3>("rotations, Stokes", [&](int level) { return residual(level, stokes, fluid, true); }, 6e-3, 2);
}

// Measured on the sphere of 32 then 128 cells, on the circle of 16 then 32 lines: Lame 3D 9.6e-2 then 1.8e-2, 2D 2.4e-4
// then 1.8e-5; Stokes 1.2e-1 then 2.2e-2; Navier (k_s about 2.3) 3D 1.1e-1 then 2.8e-2, 2D 2.5e-2 then 6.5e-3, whose
// waves add (k h)^2 to the interpolation; modified Helmholtz 3D 5.7e-2 then 9.1e-3, 2D 7.1e-4 then 5.1e-5.
TEST(BemElasticity, Representation) {
  // Lame and Stokes flow, real.
  expect_converges<3>("Lame 3D", [](int level) {
    const Mesh<double, 2, 3> mesh = ball_boundary<3>(level);
    const RealModel<3> model({Medium<double>::elastic(0, 0, 2.0, 0.7, 1.0), Medium<double>::other(1)}, {{&mesh, 0, 1}});
    const FunctionSpace<double, 2, 3> p1(mesh, Family::Lagrange, 1);
    return representation_residual<double, 3>(model, p1, 3, lame,
                                              [](KernelPart part) { return Lame<double, 3>(2.0, 0.7, part); });
  }, 3e-2);
  expect_converges<2>("Lame 2D", [](int level) {
    const Mesh<double, 1, 2> mesh = ball_boundary<2>(level);
    const RealModel<2> model({Medium<double>::elastic(0, 0, 2.0, 0.7, 1.0), Medium<double>::other(1)}, {{&mesh, 0, 1}});
    const FunctionSpace<double, 1, 2> p1(mesh, Family::Lagrange, 1);
    return representation_residual<double, 2>(model, p1, 2, lame,
                                              [](KernelPart part) { return Lame<double, 2>(2.0, 0.7, part); });
  }, 5e-5);
  expect_converges<3>("Stokes 3D", [](int level) {
    const Mesh<double, 2, 3> mesh = ball_boundary<3>(level);
    const RealModel<3> model({Medium<double>::viscous(0, 0.7), Medium<double>::other(1)}, {{&mesh, 0, 1}});
    const FunctionSpace<double, 2, 3> p1(mesh, Family::Lagrange, 1);
    return representation_residual<double, 3>(model, p1, 3, stokes,
                                              [](KernelPart part) { return Stokes<double, 3>(0.7, part); });
  }, 4e-2);
  // Navier, with a damped solid, complex.
  const C lambda(2.0, -0.05), mu(0.7, -0.02), rho(1.0);
  expect_converges<3>("Navier 3D", [&](int level) {
    const Mesh<double, 2, 3> mesh = ball_boundary<3>(level);
    const ComplexModel<3> model({Medium<C>::elastic(0, 0.3, lambda, mu, rho), Medium<C>::other(1)}, {{&mesh, 0, 1}});
    const FunctionSpace<double, 2, 3> p1(mesh, Family::Lagrange, 1);
    return representation_residual<C, 3>(model, p1, 3, navier,
                                         [&](KernelPart part) { return Navier<double, 3>(lambda, mu, rho, 0.3, part); });
  }, 5e-2);
  expect_converges<2>("Navier 2D", [&](int level) {
    const Mesh<double, 1, 2> mesh = ball_boundary<2>(level);
    const ComplexModel<2> model({Medium<C>::elastic(0, 0.3, lambda, mu, rho), Medium<C>::other(1)}, {{&mesh, 0, 1}});
    const FunctionSpace<double, 1, 2> p1(mesh, Family::Lagrange, 1);
    return representation_residual<C, 2>(model, p1, 2, navier,
                                         [&](KernelPart part) { return Navier<double, 2>(lambda, mu, rho, 0.3, part); });
  }, 1.2e-2);
  // Modified Helmholtz, scalar.
  expect_converges<3>("modified Helmholtz 3D", [](int level) {
    const Mesh<double, 2, 3> mesh = ball_boundary<3>(level);
    const RealModel<3> model({Medium<double>::screened(0, 1.5), Medium<double>::other(1)}, {{&mesh, 0, 1}});
    const FunctionSpace<double, 2, 3> p1(mesh, Family::Lagrange, 1);
    return representation_residual<double, 3>(model, p1, 1, modified_helmholtz,
                                              [](KernelPart part) { return ModifiedHelmholtz<double, 3>(1.5, part); });
  }, 2e-2);
  expect_converges<2>("modified Helmholtz 2D", [](int level) {
    const Mesh<double, 1, 2> mesh = ball_boundary<2>(level);
    const RealModel<2> model({Medium<double>::screened(0, 1.5), Medium<double>::other(1)}, {{&mesh, 0, 1}});
    const FunctionSpace<double, 1, 2> p1(mesh, Family::Lagrange, 1);
    return representation_residual<double, 2>(model, p1, 1, modified_helmholtz,
                                              [](KernelPart part) { return ModifiedHelmholtz<double, 2>(1.5, part); });
  }, 1.2e-4);
}

TEST(BemElasticity, HypersingularRefused) {
  // The dyadic function of Maxwell has no Galerkin integral on an interface; its curl has one.
  const Mesh<double, 2, 3> mesh = ball_boundary<3>(0);
  const ComplexModel<3> model({Medium<C>::electromagnetic(0, 1e8, C(1)), Medium<C>::other(1)}, {{&mesh, 0, 1}});
  const FunctionSpace<double, 2, 3> p1(mesh, Family::Lagrange, 1);
  auto E = boundary_operator<C>(model, {{&p1, 3}});
  EXPECT_THROW(E.add(0, Operator::value, 0, Operator::value, Side::inside, maxwell()), std::invalid_argument);
  EXPECT_NO_THROW(E.add(0, Operator::value, 0, Operator::value, Side::inside, maxwell(KernelPart::gradient_x)));
}

}  // namespace
}  // namespace fe
