// Tests of the boundary operators of Laplace and Helmholtz against their eigenvalues on the sphere (spherical harmonics)
// and on the circle (Fourier modes): the single layer V, the double layer K on both sides, the hypersingular operator W
// in Maue's form, the identity term, and a Calderon identity; their convergence on curved meshes; and the rules of the
// sides, the normals, the copies, the bases and the kernels and families of the user.

#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <cstdio>

#include "bem_test_helpers.hpp"

namespace fe {
namespace {

using C = std::complex<double>;
using Model3 = BemModel<double, 3>;
using Model2 = BemModel<double, 2>;

/// <A u, u> for the coefficients u of a function of the space.
template <class S>
S form(const Matrix<S>& A, const Vector<double>& u) {
  return u.cast<S>().dot(A * u.cast<S>());
}

/// The Rayleigh quotient <A u, u> / <u, u>: for an interpolated eigenfunction, it converges to the eigenvalue
/// quadratically in the interpolation error.
template <class S>
S quotient(const Matrix<S>& A, const Matrix<double>& mass, const Vector<double>& u) {
  return form(A, u) / form(mass, u);
}

/// The unit sphere and its mass matrix, with a Lagrange space of order `order` on curved triangles of order 2.
struct UnitSphere {
  Mesh<double, 2, 3> mesh;
  Model3 model;
  FunctionSpace<double, 2, 3> p1;
  Vector<double> one, z;
  Matrix<double> mass;
  explicit UnitSphere(int levels, int order = 1)
      : mesh(test::sphere<double>(levels, 2)),
        model({Medium<C>::acoustic(0, 100, 1500, 1000), Medium<C>::acoustic(1, 100, 1500, 1000)}, {{&mesh, 1, 0}}),
        p1(mesh, Family::Lagrange, order) {
    one = Vector<double>::Ones(p1.num_dofs());
    z = test::interpolate(p1, [](const Eigen::Vector3d& x) { return x(2); });
    auto m = boundary_operator<double>(model, {{&p1}});
    m.add_local(0, Operator::value, 0, Operator::value);
    assemble(m, mass);
  }
};

// On the unit sphere, with the normal out of the ball (Side::inside, whose medium is the ball): V Y_l = Y_l / (2l + 1),
// K Y_l = -Y_l / (2 (2l + 1)), W Y_l = l (l + 1) / (2l + 1) Y_l: 1, -1/2 and 0 for l = 0, 1/3, -1/6 and 2/3 for l = 1
// (z = Y_1). The Rayleigh quotients of the interpolants converge to them as the mesh is refined.
TEST(BemOperators, LaplaceSphere) {
  double previous = 1;
  for (const int levels : {1, 2}) {
    const UnitSphere s(levels, 2);
    auto V = boundary_operator<double>(s.model, {{&s.p1}});
    V.add(0, Operator::value, 0, Operator::value, Side::inside, laplace());
    auto K = boundary_operator<double>(s.model, {{&s.p1}});
    K.add(0, Operator::value, 0, Operator::value, Side::inside, laplace(KernelPart::normal_y));
    auto W = boundary_operator<double>(s.model, {{&s.p1}});
    W.add(0, Operator::curlS, 0, Operator::curlS, Side::inside, laplace());
    MatrixOptions options;
    options.threads = 0;
    Matrix<double> v, k, w;
    assemble(V, v, options);
    assemble(K, k, options);
    assemble(W, w, options);
    const double errors[] = {std::abs(quotient(v, s.mass, s.one) - 1),     std::abs(quotient(v, s.mass, s.z) - 1.0 / 3),
                             std::abs(quotient(k, s.mass, s.one) + 0.5),   std::abs(quotient(k, s.mass, s.z) + 1.0 / 6),
                             std::abs(quotient(w, s.mass, s.one)),         std::abs(quotient(w, s.mass, s.z) - 2.0 / 3)};
    double worst = 0;
    for (const double e : errors) worst = std::max(worst, e);
    std::printf("Laplace on the sphere, %d levels: V %.1e %.1e, K %.1e %.1e, W %.1e %.1e\n", levels, errors[0],
                errors[1], errors[2], errors[3], errors[4], errors[5]);
    // Measured: 4.3e-3 and 3.3e-4, a factor 13 per level, about h^4 (the curved geometry of order 2).
    EXPECT_LT(worst, levels == 1 ? 6e-3 : 5e-4);
    EXPECT_LT(worst, previous / 8);
    previous = worst;
    // The matrices of V and W are symmetric; K is not.
    EXPECT_LT((v - v.transpose()).cwiseAbs().maxCoeff(), 1e-12 * v.cwiseAbs().maxCoeff());
    EXPECT_LT((w - w.transpose()).cwiseAbs().maxCoeff(), 1e-12 * w.cwiseAbs().maxCoeff());
    // Calderon: V W = 1/4 - K^2, on z: (1/3)(2/3) = 1/4 - 1/36.
    EXPECT_NEAR(quotient(v, s.mass, s.z) * quotient(w, s.mass, s.z),
                0.25 - quotient(k, s.mass, s.z) * quotient(k, s.mass, s.z), levels == 1 ? 6e-3 : 5e-4);
  }
}

// The double layer seen from the other side: its normal points into the ball, and it changes sign.
TEST(BemOperators, SidesAndNormals) {
  const UnitSphere s(1);
  auto inside = boundary_operator<double>(s.model, {{&s.p1}});
  inside.add(0, Operator::value, 0, Operator::value, Side::inside, laplace(KernelPart::normal_y));
  auto outside = boundary_operator<double>(s.model, {{&s.p1}});
  outside.add(0, Operator::value, 0, Operator::value, Side::outside, laplace(KernelPart::normal_y));
  auto both = boundary_operator<double>(s.model, {{&s.p1}});
  both.add(0, Operator::value, 0, Operator::value, Side::both, laplace(KernelPart::normal_y));
  Matrix<double> a, b, c;
  assemble(inside, a);
  assemble(outside, b);
  assemble(both, c);
  EXPECT_LT((a + b).cwiseAbs().maxCoeff(), 1e-14 * a.cwiseAbs().maxCoeff());
  EXPECT_LT(c.cwiseAbs().maxCoeff(), 1e-14 * a.cwiseAbs().maxCoeff());
  // The single layer is the same from both sides, and Side::both adds them; a coefficient of the medium scales it.
  auto v_in = boundary_operator<double>(s.model, {{&s.p1}});
  v_in.add(0, Operator::value, 0, Operator::value, Side::inside, laplace());
  auto v_both = boundary_operator<double>(s.model, {{&s.p1}});
  v_both.add(0, Operator::value, 0, Operator::value, Side::both, laplace(),
             [](const Medium<C>& m) { return m.id() == 0 ? 2.0 : 1.0; });
  Matrix<double> vi, vb;
  assemble(v_in, vi);
  assemble(v_both, vb);
  EXPECT_LT((vb - 3 * vi).cwiseAbs().maxCoeff(), 1e-14 * vi.cwiseAbs().maxCoeff());
  // The surface curl uses the normal of the term: a term with one surface curl changes sign with the side, on the
  // test function as on the trial one.
  const FunctionSpace<double, 2, 3> rt(s.mesh, Family::RT, 0);
  for (const bool on_test : {true, false}) {
    auto in = on_test ? boundary_operator<double>(s.model, {{&s.p1}}, {{&rt}})
                      : boundary_operator<double>(s.model, {{&rt}}, {{&s.p1}});
    auto out = on_test ? boundary_operator<double>(s.model, {{&s.p1}}, {{&rt}})
                       : boundary_operator<double>(s.model, {{&rt}}, {{&s.p1}});
    const Operator op_t = on_test ? Operator::curlS : Operator::value;
    const Operator op_s = on_test ? Operator::value : Operator::curlS;
    in.add(0, op_t, 0, op_s, Side::inside, laplace());
    out.add(0, op_t, 0, op_s, Side::outside, laplace());
    Matrix<double> mi, mo;
    assemble(in, mi);
    assemble(out, mo);
    EXPECT_GT(mi.cwiseAbs().maxCoeff(), 1e-3);
    EXPECT_LT((mi + mo).cwiseAbs().maxCoeff(), 1e-14 * mi.cwiseAbs().maxCoeff()) << on_test;
  }
  // A side without field: explicit, it throws; with Side::both, it adds nothing.
  const Model3 rigid({Medium<C>::acoustic(0, 100, 1500, 1000), Medium<C>::rigid(1)}, {{&s.mesh, 1, 0}});
  auto r = boundary_operator<double>(rigid, {{&s.p1}});
  EXPECT_THROW(r.add(0, Operator::value, 0, Operator::value, Side::inside, laplace()), std::invalid_argument);
  r.add(0, Operator::value, 0, Operator::value, Side::both, laplace());
  EXPECT_EQ(r.terms().size(), 1u);
}

// The identity term: <1, 1> = the area of the curved mesh, and the second-kind operator (1/2 I + K) of the rigid sphere
// maps 1 to 1 (Gauss's lemma, with the normal out of the water).
TEST(BemOperators, LocalTermsAndGauss) {
  const UnitSphere s(2);
  const Matrix<double>& m = s.mass;
  EXPECT_NEAR(form(m, s.one) / (4 * test::pi), 1, 1e-3);  // the area of the curved mesh
  auto second = boundary_operator<double>(s.model, {{&s.p1}});
  second.add_local(0, Operator::value, 0, Operator::value, 0.5)
      .add(0, Operator::value, 0, Operator::value, Side::outside, laplace(KernelPart::normal_y));
  Matrix<double> a;
  assemble(second, a);
  // (1/2 I + K_outside) 1 = 1/2 + 1/2 = 1, tested against every function: A 1 = M 1.
  EXPECT_LT((a * s.one - m * s.one).cwiseAbs().maxCoeff(), 3e-3 * (m * s.one).cwiseAbs().maxCoeff());
  // Errors: fields on different meshes, and operators that do not fit.
  const Mesh<double, 2, 3> other = test::sphere<double>(0, 1, 2.0);
  const Model3 two({Medium<C>::other(0), Medium<C>::other(1)}, {{&s.mesh, 1, 0}, {&other, 0, 1}});
  const FunctionSpace<double, 2, 3> q1(other, Family::Lagrange, 1);
  auto bad = boundary_operator<double>(two, {{&s.p1}}, {{&q1}});
  EXPECT_THROW(bad.add_local(0, Operator::value, 0, Operator::value), std::invalid_argument);
  auto mass = boundary_operator<double>(s.model, {{&s.p1}});
  EXPECT_THROW(mass.add_local(0, Operator::grad, 0, Operator::value), std::invalid_argument);
}

// Helmholtz on the unit sphere: V 1 = sin(k) exp(i k) / k (l = 0), with complex k too.
TEST(BemOperators, HelmholtzSphere) {
  const UnitSphere s(2);
  for (const C k : {C(1, 0), C(2, 0.5)}) {
    auto V = boundary_operator<C>(s.model, {{&s.p1}});
    V.add(0, Operator::value, 0, Operator::value, Side::inside, Helmholtz<double, 3>(k));
    Matrix<C> v;
    MatrixOptions options;
    options.threads = 0;
    assemble(V, v, options);
    const C exact = std::sin(k) * std::exp(C(0, 1) * k) / k;
    const double error = std::abs(quotient(v, s.mass, s.one) - exact) / std::abs(exact);
    std::printf("Helmholtz on the sphere, k = (%g, %g): error %.1e\n", k.real(), k.imag(), error);
    EXPECT_LT(error, 6e-4);  // measured: 4.1e-4 and 4.3e-4
    // Complex symmetric, not Hermitian.
    EXPECT_LT((v - v.transpose()).cwiseAbs().maxCoeff(), 1e-12 * v.cwiseAbs().maxCoeff());
  }
}

// On the circle of radius R, counterclockwise: V 1 = -R log R, V cos = (R / 2) cos, K 1 = -1/2, K cos = 0; Helmholtz:
// V 1 = (i pi R / 2) J_0(k R) H_0(k R). P1 on lines of order 3.
TEST(BemOperators, Circle) {
  const double R = 2, pi = test::pi;
  const Mesh<double, 1, 2> mesh = test::circle<double>(48, 3, R);
  const Model2 model({Medium<C>::other(0), Medium<C>::other(1)}, {{&mesh, 1, 0}});
  const FunctionSpace<double, 1, 2> p1(mesh, Family::Lagrange, 1);
  const Vector<double> one = Vector<double>::Ones(p1.num_dofs());
  const Vector<double> c = test::interpolate(p1, [R](const Eigen::Vector2d& x) { return x(0) / R; });
  auto V = boundary_operator<double>(model, {{&p1}});
  V.add(0, Operator::value, 0, Operator::value, Side::inside, laplace());
  auto K = boundary_operator<double>(model, {{&p1}});
  K.add(0, Operator::value, 0, Operator::value, Side::inside, laplace(KernelPart::normal_y));
  auto M = boundary_operator<double>(model, {{&p1}});
  M.add_local(0, Operator::value, 0, Operator::value);
  Matrix<double> v, k, m;
  assemble(V, v);
  assemble(K, k);
  assemble(M, m);
  EXPECT_NEAR(quotient(v, m, one) / (-R * std::log(R)), 1, 1e-5);
  EXPECT_NEAR(quotient(v, m, c) / (R / 2), 1, 1e-5);
  EXPECT_NEAR(quotient(k, m, one), -0.5, 1e-5);
  EXPECT_NEAR(quotient(k, m, c), 0, 1e-5);
  const C wavenumber(1.5, 0.2);
  auto H = boundary_operator<C>(model, {{&p1}});
  H.add(0, Operator::value, 0, Operator::value, Side::inside, Helmholtz<double, 2>(wavenumber));
  Matrix<C> h;
  assemble(H, h);
  C h0, h1;
  detail::hankel1(wavenumber * R, h0, h1);
  // J_0 from H_0^(1) and H_0^(2)(z) = conj(H_0^(1)(conj z)).
  C g0, g1;
  detail::hankel1(std::conj(wavenumber * R), g0, g1);
  const C j0 = 0.5 * (h0 + std::conj(g0));
  const C exact = C(0, pi * R / 2) * j0 * h0;
  EXPECT_LT(std::abs(quotient(h, m, one) - exact) / std::abs(exact), 1e-5);
}

/// A kernel of the user: twice the Laplace kernel, written on the batch.
class TwiceLaplace {
 public:
  using Scalar = double;
  int rows() const { return 1; }
  int cols() const { return 1; }
  KernelInfo<double> info() const { return {Singularity::weak, 0, true}; }
  void operator()(const KernelPoints<double, 3>& p, MatrixOut<double> values) const {
    values.row(0) = (2 / (4 * test::pi)) / p.d.colwise().norm().array();
  }
};

TEST(BemOperators, KernelsCopiesAndBases) {
  const UnitSphere s(1);
  auto V = boundary_operator<double>(s.model, {{&s.p1}});
  V.add(0, Operator::value, 0, Operator::value, Side::inside, laplace());
  Matrix<double> v;
  assemble(V, v);
  // A kernel of the user, and a family of the user that builds it from the medium.
  auto U = boundary_operator<double>(s.model, {{&s.p1}});
  U.add(0, Operator::value, 0, Operator::value, Side::inside, TwiceLaplace())
      .add(0, Operator::value, 0, Operator::value, Side::inside, [](const Medium<C>&) { return TwiceLaplace(); });
  Matrix<double> u;
  assemble(U, u);
  EXPECT_LT((u - 4 * v).cwiseAbs().maxCoeff(), 1e-14 * v.cwiseAbs().maxCoeff());
  // A complex operator with a real kernel gives the same values.
  auto Vc = boundary_operator<C>(s.model, {{&s.p1}});
  Vc.add(0, Operator::value, 0, Operator::value, Side::inside, laplace());
  Matrix<C> vc;
  assemble(Vc, vc);
  EXPECT_LT((vc - v.cast<C>()).cwiseAbs().maxCoeff(), 1e-14 * v.cwiseAbs().maxCoeff());
  // Three copies with a scalar kernel: V on each copy, block diagonal.
  auto V3 = boundary_operator<double>(s.model, {{&s.p1, 3}});
  V3.add(0, Operator::value, 0, Operator::value, Side::inside, laplace());
  Matrix<double> v3;
  assemble(V3, v3);
  const Index n = s.p1.num_dofs();
  ASSERT_EQ(v3.rows(), 3 * n);
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b)
      EXPECT_LT((v3.block(a * n, b * n, n, n) - (a == b ? v : Matrix<double>::Zero(n, n))).cwiseAbs().maxCoeff(),
                1e-14 * v.cwiseAbs().maxCoeff());
  // A basis: the block is B^T V B.
  Eigen::SparseMatrix<double> basis(n, 2);
  for (Index i = 0; i < n; ++i) {
    basis.insert(i, 0) = 1;
    basis.insert(i, 1) = s.z(i);
  }
  auto Vb = boundary_operator<double>(s.model, {{&s.p1, 1, &basis}});
  Vb.add(0, Operator::value, 0, Operator::value, Side::inside, laplace());
  Matrix<double> vb;
  assemble(Vb, vb);
  EXPECT_EQ(vb.rows(), 2);
  EXPECT_LT((vb - Matrix<double>(basis.transpose() * v * basis)).cwiseAbs().maxCoeff(), 1e-13 * v.sum());
  // Errors: an operator the space lacks, a kernel of the wrong size, a field out of range.
  EXPECT_THROW(V.add(0, Operator::div, 0, Operator::value, Side::inside, laplace()), std::invalid_argument);
  EXPECT_THROW(V.add(0, Operator::value, 0, Operator::value, Side::inside, laplace(KernelPart::gradient_x)),
               std::invalid_argument);
  EXPECT_THROW(V.add(1, Operator::value, 0, Operator::value, Side::inside, laplace()), std::invalid_argument);
  EXPECT_THROW(boundary_operator<double>(s.model, {{nullptr}}), std::invalid_argument);
}

// Two concentric spheres of radii 1 and 1.05, whose cells face each other at 7 % of their size: the pairs of cells of
// the two meshes are close without touching, and need the tree of sub-pairs. The constant 1 on the outer sphere S2 has,
// at every point inside it, the single layer R and the double layer -1 (Gauss, with the normal out of the ball).
// Tested on the inner sphere S1; the single layer also carries the error of the curved geometry.
TEST(BemOperators, CloseInterfaces) {
  const double R = 1.05;
  const Mesh<double, 2, 3> inner = test::sphere<double>(1, 2), outer = test::sphere<double>(1, 2, R);
  const Model3 model({Medium<C>::other(0), Medium<C>::other(1), Medium<C>::other(2)}, {{&inner, 0, 1}, {&outer, 1, 2}});
  const FunctionSpace<double, 2, 3> p1(inner, Family::Lagrange, 1), q1(outer, Family::Lagrange, 1);
  auto A = boundary_operator<double>(model, {{&p1}}, {{&q1}});
  A.add(0, Operator::value, 0, Operator::value, Side::outside, laplace());
  auto B = boundary_operator<double>(model, {{&p1}}, {{&q1}});
  B.add(0, Operator::value, 0, Operator::value, Side::outside, laplace(KernelPart::normal_y));
  auto M = boundary_operator<double>(model, {{&p1}});
  M.add_local(0, Operator::value, 0, Operator::value);
  MatrixOptions options;
  options.threads = 0;
  Matrix<double> v, k, m;
  assemble(A, v, options);
  assemble(B, k, options);
  assemble(M, m, options);
  const double area = m.sum();
  const double ev = v.sum() / area / R - 1, ek = k.sum() / area + 1;
  std::printf("close interfaces: V %.2e, K %.2e\n", ev, ek);
  EXPECT_LT(std::abs(ev), 5e-3);
  EXPECT_LT(std::abs(ek), 1e-5);
}

/// A matrix kernel of the user: G times the identity (3 x 3), for the dot product with fields of 3 copies.
class IdentityLaplace {
 public:
  using Scalar = double;
  int rows() const { return 3; }
  int cols() const { return 3; }
  KernelInfo<double> info() const { return {Singularity::weak, 0, true}; }
  void operator()(const KernelPoints<double, 3>& p, MatrixOut<double> values) const {
    values.setZero();
    const Eigen::ArrayXXd g = (1 / (4 * test::pi)) / p.d.colwise().norm().array();
    for (int a = 0; a < 3; ++a) values.row(a + 3 * a) = g.matrix();
  }
};

/// The matrix of the cross product with grad_x G: [grad G]_x u = grad G x u, 3 x 3, for the dot product.
class CrossLaplace {
 public:
  using Scalar = double;
  int rows() const { return 3; }
  int cols() const { return 3; }
  KernelInfo<double> info() const { return {Singularity::strong, 0, false}; }
  void operator()(const KernelPoints<double, 3>& p, MatrixOut<double> values) const {
    Matrix<double> g(3, p.d.cols());
    Laplace<double, 3>{KernelPart::gradient_x}(p, g);
    values.setZero();
    // column-major 3 x 3 per pair: entry (i, j) in row i + 3 j; [g]_x = [0 -g2 g1; g2 0 -g0; -g1 g0 0]
    values.row(1 + 3 * 0) = g.row(2), values.row(2 + 3 * 0) = -g.row(1);
    values.row(0 + 3 * 1) = -g.row(2), values.row(2 + 3 * 1) = g.row(0);
    values.row(0 + 3 * 2) = g.row(1), values.row(1 + 3 * 2) = -g.row(0);
  }
};

// The products: a matrix kernel with the dot product on fields of 3 copies, and the cross product, against equivalent
// forms.
TEST(BemOperators, Products) {
  const UnitSphere s(1);
  auto V = boundary_operator<double>(s.model, {{&s.p1}});
  V.add(0, Operator::value, 0, Operator::value, Side::inside, laplace());
  auto I3 = boundary_operator<double>(s.model, {{&s.p1, 3}});
  I3.add(0, Operator::value, 0, Operator::value, Side::inside, IdentityLaplace());
  Matrix<double> v, i3;
  assemble(V, v);
  assemble(I3, i3);
  const Index n = s.p1.num_dofs();
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b)
      EXPECT_LT((i3.block(a * n, b * n, n, n) - (a == b ? v : Matrix<double>::Zero(n, n))).cwiseAbs().maxCoeff(),
                1e-14 * v.cwiseAbs().maxCoeff());
  // The operator K of electromagnetism on RT_0: v . (grad G x u) by Product::cross, and by the dot product with the
  // matrix of the cross product.
  const FunctionSpace<double, 2, 3> rt(s.mesh, Family::RT, 0);
  auto K = boundary_operator<double>(s.model, {{&rt}});
  K.add(0, Operator::value, 0, Operator::value, Side::inside, laplace(KernelPart::gradient_x), 1.0, Product::cross);
  auto Kd = boundary_operator<double>(s.model, {{&rt}});
  Kd.add(0, Operator::value, 0, Operator::value, Side::inside, CrossLaplace());
  Matrix<double> k, kd;
  assemble(K, k);
  assemble(Kd, kd);
  EXPECT_GT(k.cwiseAbs().maxCoeff(), 1e-3);
  EXPECT_LT((k - kd).cwiseAbs().maxCoeff(), 1e-13 * k.cwiseAbs().maxCoeff());
}

// The storages: an Eigen matrix and a DenseMatrix in RAM and on disk (by panels of columns) give the same bits, for
// any number of threads; a filled storage is added into.
TEST(BemOperators, StoragesAndThreads) {
  const UnitSphere s(1);
  auto V = boundary_operator<C>(s.model, {{&s.p1}});
  V.add(0, Operator::value, 0, Operator::value, Side::inside, helmholtz())
      .add(0, Operator::curlS, 0, Operator::curlS, Side::inside, helmholtz(KernelPart::normals));
  Matrix<C> one;
  assemble(V, one);
  MatrixOptions options;
  options.threads = 0;
  Matrix<C> all;
  assemble(V, all, options);
  EXPECT_TRUE(all == one);
  DenseMatrix<C> ram;
  assemble(V, ram, options);
  EXPECT_TRUE(ram.in_core());
  EXPECT_TRUE(Matrix<C>(ram.matrix()) == one);
  const std::filesystem::path folder = std::filesystem::temp_directory_path() / "fe_bem_tests_storages";
  std::filesystem::create_directories(folder);
  options.memory.folder = folder;
  options.memory.budget = 4 * s.p1.num_dofs() * sizeof(C) * 3;  // the matrix on disk, panels of a few columns
  DenseMatrix<C> disk;
  assemble(V, disk, options);
  EXPECT_FALSE(disk.in_core());
  Matrix<C> back(one.rows(), one.cols());
  disk.read(0, 0, back);
  EXPECT_TRUE(back == one);
  // Added into.
  assemble(V, all, options);
  EXPECT_LT((all - 2.0 * one).cwiseAbs().maxCoeff(), 1e-15 * one.cwiseAbs().maxCoeff());
  Matrix<C> wrong(3, 3);
  EXPECT_THROW(assemble(V, wrong), std::invalid_argument);
  // An Eigen matrix that does not fit in the budget is refused before it is allocated.
  Matrix<C> refused;
  EXPECT_THROW(assemble(V, refused, options), std::runtime_error);
  EXPECT_EQ(refused.size(), 0);
  disk = DenseMatrix<C>();
  std::filesystem::remove_all(folder);
}

}  // namespace
}  // namespace fe
