// Tests of the operator terms of the forms (module 5, phase 4): every operator against a kernel that integrates the same
// term with an implementation of the operators written apart, exact integrals of polynomials, the identities between
// operators, and the errors.

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "assembly_test_helpers.hpp"

namespace fe::test {
namespace {

template <class T>
class AssemblyOperators : public ::testing::Test {};
TYPED_TEST_SUITE(AssemblyOperators, Scalars);

template <class M>
struct MeshSpaceDim;
template <class T, int Dim, int SpaceDim>
struct MeshSpaceDim<Mesh<T, Dim, SpaceDim>> {
  static constexpr int value = SpaceDim;
};

/// Assembles one operator term, and the same term as a kernel with the reference operators, and compares them.
template <class S, class TestSpace, class TrialSpace, class Domain, class K>
void expect_term(const TestSpace& test, const TrialSpace& trial, const Domain& mesh, int tf, Operator top, int sf,
                 Operator sop, K&& k, PointMaterial<S, MeshSpaceDim<Domain>::value> reference, int degree = 4) {
  auto a = bilinear_form<S>(test, trial, degree);
  a.add(tf, top, sf, sop, mesh, std::forward<K>(k));
  auto b = bilinear_form<S>(test, trial, degree);
  b.add_cells(reference_kernel<S, MeshSpaceDim<Domain>::value>(tf, top, sf, sop, reference));
  const Matrix<S> A = dense(a);
  const Matrix<S> B = dense(b);
  EXPECT_LT(relative_difference(A, B), matrix_tolerance<S>())
      << detail::name(top) << " / " << detail::name(sop) << " on fields " << tf << " and " << sf;
  EXPECT_GT(double(B.cwiseAbs().maxCoeff()), 0.0) << detail::name(top) << " / " << detail::name(sop);
}

/// The constant matrix c I (a x a) as a point material.
template <class S, int SpaceDim>
PointMaterial<S, SpaceDim> identity(int a, double c = 1.0) {
  return [=](const Eigen::Matrix<Real<S>, SpaceDim, 1>&) { return Matrix<S>(S(Real<S>(c)) * Matrix<S>::Identity(a, a)); };
}

/// A constant point material.
template <class S, int SpaceDim>
PointMaterial<S, SpaceDim> constant(const Matrix<S>& m) {
  return [=](const Eigen::Matrix<Real<S>, SpaceDim, 1>&) { return m; };
}

/// A fixed non-symmetric a x b matrix.
template <class S>
Matrix<S> some_constant(int a, int b) {
  Matrix<S> m(a, b);
  for (int i = 0; i < a; ++i)
    for (int j = 0; j < b; ++j) m(i, j) = S(Real<S>(i == j ? 1.5 : 0.25 * (i - 2 * j) + 0.1));
  return m;
}

TYPED_TEST(AssemblyOperators, ScalarFamiliesInThePlane) {
  using T = TypeParam;
  Mesh<T, 2> triangles = triangle_grid<T>(2, 2, 2);
  bend(triangles);
  Mesh<T, 2> quads = quad_grid<T>(2, 2, 2);
  bend(quads);
  const FunctionSpace<T, 2> p2(triangles, Family::Lagrange, 2);
  const FunctionSpace<T, 2> q2(quads, Family::Lagrange, 2);
  constexpr int D = 2;
  // A scalar function (one row), a full tensor, a vector between grad and value (a * b rows), constants.
  expect_term<T>(p2, p2, triangles, 0, Operator::value, 0, Operator::value,
                 material_rows<T, D>(varying_scalar<T, D>()), varying_scalar<T, D>());
  expect_term<T>(p2, p2, triangles, 0, Operator::grad, 0, Operator::grad,
                 tensor(material_rows<T, D>(varying_matrix<T, D>(2, 2))), varying_matrix<T, D>(2, 2));
  expect_term<T>(p2, p2, triangles, 0, Operator::grad, 0, Operator::grad, T(2.5), identity<T, D>(2, 2.5));
  expect_term<T>(p2, p2, triangles, 0, Operator::grad, 0, Operator::value,
                 material_rows<T, D>(varying_matrix<T, D>(2, 1)), varying_matrix<T, D>(2, 1));
  expect_term<T>(p2, p2, triangles, 0, Operator::value, 0, Operator::grad, some_constant<T>(1, 2),
                 constant<T, D>(some_constant<T>(1, 2)));
  expect_term<T>(p2, p2, triangles, 0, Operator::hessian, 0, Operator::hessian, T(1), identity<T, D>(4));
  expect_term<T>(p2, p2, triangles, 0, Operator::laplacian, 0, Operator::value, T(-1), identity<T, D>(1, -1.0));
  expect_term<T>(q2, q2, quads, 0, Operator::hessian, 0, Operator::laplacian, some_constant<T>(4, 1),
                 constant<T, D>(some_constant<T>(4, 1)));

  // A material function of the cell: against a kernel that reads the cell.
  auto by_cell = bilinear_form<T>(q2, q2, 4);
  by_cell.add(Operator::grad, Operator::grad, quads,
              [](Index cell, PointsIn<T, D>, MatrixOut<T> values) { values.setConstant(T(1 + cell % 3)); });
  auto kernel = bilinear_form<T>(q2, q2, 4);
  kernel.add_cells([](const auto& c, MatrixOut<T> local) {
    const auto grad = c.test.grad_bf();
    const auto w = c.test.weights();
    for (int q = 0; q < c.test.num_points(); ++q)
      local.noalias() += T(1 + c.cell % 3) * w(q) * grad[q] * grad[q].transpose();
  });
  EXPECT_LT(relative_difference(dense(by_cell), dense(kernel)), matrix_tolerance<T>());
}

TYPED_TEST(AssemblyOperators, VectorFamilies) {
  using T = TypeParam;
  Mesh<T, 2> quads = quad_grid<T>(2, 2, 1);
  const Mesh<T, 2> triangles = triangle_grid<T>(2, 2, 1);
  const FunctionSpace<T, 2> rt(quads, Family::RT, 1);
  SpaceOptions piola;
  piola.l2_piola = true;
  const FunctionSpace<T, 2> dg(quads, Family::DG, 1, piola);
  const FunctionSpace<T, 2> n1(triangles, Family::N1, 2);
  constexpr int D = 2;
  expect_term<T>(rt, rt, quads, 0, Operator::value, 0, Operator::value,
                 tensor(material_rows<T, D>(varying_matrix<T, D>(2, 2))), varying_matrix<T, D>(2, 2));
  expect_term<T>(rt, rt, quads, 0, Operator::div, 0, Operator::div, T(1), identity<T, D>(1));
  expect_term<T>(rt, dg, quads, 0, Operator::div, 0, Operator::value, material_rows<T, D>(varying_scalar<T, D>()),
                 varying_scalar<T, D>());
  expect_term<T>(dg, rt, quads, 0, Operator::value, 0, Operator::div, T(1), identity<T, D>(1));
  expect_term<T>(n1, n1, triangles, 0, Operator::curl, 0, Operator::curl, T(3), identity<T, D>(1, 3.0));
  expect_term<T>(n1, n1, triangles, 0, Operator::value, 0, Operator::value, some_constant<T>(2, 2),
                 constant<T, D>(some_constant<T>(2, 2)));

  const Mesh<T, 3> cube = kuhn_cube<T>();
  const Mesh<T, 3> hexes = hex_grid<T>(2, 1);
  const FunctionSpace<T, 3> p2(cube, Family::Lagrange, 2);
  const FunctionSpace<T, 3> ned(cube, Family::N1, 2);
  const FunctionSpace<T, 3> rt3(hexes, Family::RT, 1);
  constexpr int E = 3;
  expect_term<T>(p2, p2, cube, 0, Operator::grad, 0, Operator::grad,
                 tensor(material_rows<T, E>(varying_matrix<T, E>(3, 3))), varying_matrix<T, E>(3, 3));
  expect_term<T>(p2, p2, cube, 0, Operator::hessian, 0, Operator::value, some_constant<T>(9, 1),
                 constant<T, E>(some_constant<T>(9, 1)));
  expect_term<T>(ned, ned, cube, 0, Operator::curl, 0, Operator::curl,
                 tensor(material_rows<T, E>(varying_matrix<T, E>(3, 3))), varying_matrix<T, E>(3, 3));
  expect_term<T>(rt3, rt3, hexes, 0, Operator::div, 0, Operator::div, T(1), identity<T, E>(1));
}

TYPED_TEST(AssemblyOperators, SurfacesAndWires) {
  using T = TypeParam;
  const Mesh<T, 2, 3> surface = octahedron<T>();
  const FunctionSpace<T, 2, 3> p2(surface, Family::Lagrange, 2);
  const FunctionSpace<T, 2, 3> rt(surface, Family::RT, 1);
  const FunctionSpace<T, 2, 3> n1(surface, Family::N1, 1);
  constexpr int D = 3;
  expect_term<T>(p2, p2, surface, 0, Operator::curlS, 0, Operator::curlS,
                 tensor(material_rows<T, D>(varying_matrix<T, D>(3, 3))), varying_matrix<T, D>(3, 3));
  expect_term<T>(p2, p2, surface, 0, Operator::grad, 0, Operator::grad, T(1), identity<T, D>(3));
  expect_term<T>(rt, rt, surface, 0, Operator::tangential_component, 0, Operator::value,
                 tensor(material_rows<T, D>(varying_matrix<T, D>(3, 3))), varying_matrix<T, D>(3, 3));
  expect_term<T>(rt, rt, surface, 0, Operator::div, 0, Operator::div, T(1), identity<T, D>(1));
  expect_term<T>(n1, n1, surface, 0, Operator::curl, 0, Operator::curl, T(1), identity<T, D>(1));

  const Mesh<T, 1, 2> circle = wire<T, 2>(12, true);
  const FunctionSpace<T, 1, 2> w2(circle, Family::Lagrange, 2);
  constexpr int W = 2;
  expect_term<T>(w2, w2, circle, 0, Operator::curlS, 0, Operator::curlS, material_rows<T, W>(varying_scalar<T, W>()),
                 varying_scalar<T, W>());
  expect_term<T>(w2, w2, circle, 0, Operator::grad, 0, Operator::curlS,
                 material_rows<T, W>(varying_matrix<T, W>(2, 1)), varying_matrix<T, W>(2, 1));
}

TYPED_TEST(AssemblyOperators, FieldsOfProducts) {
  using T = TypeParam;
  Mesh<T, 2> mesh = triangle_grid<T>(2, 2, 2);
  bend(mesh);
  const FunctionSpace<T, 2> p2(mesh, Family::Lagrange, 2);
  const FunctionSpace<T, 2> p1(mesh, Family::Lagrange, 1);
  constexpr int D = 2;
  for (const Numbering numbering : {Numbering::by_component, Numbering::by_node}) {
    const ProductSpace<T, 2> th({{&p2, 2}, {&p1, 1}}, numbering);
    expect_term<T>(th, th, mesh, 0, Operator::grad, 0, Operator::grad, T(1), identity<T, D>(4));
    expect_term<T>(th, th, mesh, 0, Operator::grad, 0, Operator::grad,
                   tensor(material_rows<T, D>(varying_matrix<T, D>(4, 4))), varying_matrix<T, D>(4, 4));
    expect_term<T>(th, th, mesh, 0, Operator::value, 0, Operator::value, some_constant<T>(2, 2),
                   constant<T, D>(some_constant<T>(2, 2)));
    expect_term<T>(th, th, mesh, 0, Operator::div, 1, Operator::value, T(-1), identity<T, D>(1, -1.0));
    expect_term<T>(th, th, mesh, 1, Operator::value, 0, Operator::div, material_rows<T, D>(varying_scalar<T, D>()),
                   varying_scalar<T, D>());
    expect_term<T>(th, th, mesh, 0, Operator::curl, 0, Operator::curl, T(1), identity<T, D>(1));
    expect_term<T>(th, th, mesh, 0, Operator::symmetric_gradient, 0, Operator::symmetric_gradient,
                   some_constant<T>(3, 3), constant<T, D>(some_constant<T>(3, 3)));
    expect_term<T>(th, th, mesh, 0, Operator::value, 1, Operator::grad,
                   tensor(material_rows<T, D>(varying_matrix<T, D>(2, 2))), varying_matrix<T, D>(2, 2));
    // A plain space against a field of the product: rectangular.
    expect_term<T>(p1, th, mesh, 0, Operator::grad, 0, Operator::value, T(1), identity<T, D>(2));
  }

  const Mesh<T, 3> cube = kuhn_cube<T>();
  const FunctionSpace<T, 3> q(cube, Family::Lagrange, 2);
  const ProductSpace<T, 3> u({{&q, 3}}, Numbering::by_node);
  constexpr int E = 3;
  expect_term<T>(u, u, cube, 0, Operator::symmetric_gradient, 0, Operator::symmetric_gradient,
                 tensor(material_rows<T, E>(varying_matrix<T, E>(6, 6))), varying_matrix<T, E>(6, 6));
  expect_term<T>(u, u, cube, 0, Operator::curl, 0, Operator::curl, some_constant<T>(3, 3),
                 constant<T, E>(some_constant<T>(3, 3)));
  expect_term<T>(u, u, cube, 0, Operator::div, 0, Operator::div, material_rows<T, E>(varying_scalar<T, E>()),
                 varying_scalar<T, E>());
  expect_term<T>(u, u, cube, 0, Operator::grad, 0, Operator::grad, material_rows<T, E>(varying_scalar<T, E>()),
                 [](const Eigen::Matrix<T, 3, 1>& x) {
                   return Matrix<T>(varying_scalar<T, 3>()(x)(0, 0) * Matrix<T>::Identity(9, 9));
                 });

  // A vector field on a surface, and a mixed product of an H(div) field with copies.
  const Mesh<T, 2, 3> surface = octahedron<T>();
  const FunctionSpace<T, 2, 3> s1(surface, Family::Lagrange, 1);
  const ProductSpace<T, 2, 3> v({{&s1, 3}});
  expect_term<T>(v, v, surface, 0, Operator::normal_component, 0, Operator::normal_component, T(1), identity<T, E>(1));
  expect_term<T>(v, v, surface, 0, Operator::tangential_component, 0, Operator::value,
                 tensor(material_rows<T, E>(varying_matrix<T, E>(3, 3))), varying_matrix<T, E>(3, 3));
  const Mesh<T, 2> quads = quad_grid<T>(2, 2, 1);
  const FunctionSpace<T, 2> rt(quads, Family::RT, 1);
  SpaceOptions piola;
  piola.l2_piola = true;
  const FunctionSpace<T, 2> dg(quads, Family::DG, 1, piola);
  const ProductSpace<T, 2> mixed({{&rt, 2}, {&dg, 1}});
  expect_term<T>(mixed, mixed, quads, 0, Operator::div, 0, Operator::div, some_constant<T>(2, 2),
                 constant<T, D>(some_constant<T>(2, 2)));
  expect_term<T>(mixed, mixed, quads, 0, Operator::div, 1, Operator::value, some_constant<T>(2, 1),
                 constant<T, D>(some_constant<T>(2, 1)));
}

/// u^T A v for the interpolants of two polynomials.
template <class T, int Dim, class F, class G>
T pairing(const FunctionSpace<T, Dim>& space, const Matrix<T>& A, F&& f, G&& g) {
  const Vector<T> u = interpolate(space, f);
  const Vector<T> v = interpolate(space, g);
  return u.dot(A * v);
}

TYPED_TEST(AssemblyOperators, ExactIntegralsOfPolynomials) {
  using T = TypeParam;
  const T tol = T(std::is_same_v<T, float> ? 1e-4 : 1e-11);
  // On [0, 2]^2: u = x^2 + y and v = x y, in Q2 and P2; the integrals of u v, grad u . grad v and (1 + x) v.
  const auto u2 = [](PointsIn<T, 2> x, MatrixOut<T> values) {
    values.row(0) = x.row(0).array().square() + x.row(1).array();
  };
  const auto v2 = [](PointsIn<T, 2> x, MatrixOut<T> values) { values.row(0) = x.row(0).array() * x.row(1).array(); };
  for (const bool triangles : {false, true}) {
    const Mesh<T, 2> mesh = triangles ? triangle_grid<T>(2, 2, 2) : quad_grid<T>(2, 2, 2);
    const FunctionSpace<T, 2> V(mesh, Family::Lagrange, 2);
    auto mass = bilinear_form<T>(V, V, 4);
    mass.add(Operator::value, Operator::value, mesh);
    auto stiffness = bilinear_form<T>(V, V, 4);
    stiffness.add(Operator::grad, Operator::grad, mesh);
    auto load = linear_form<T>(V, 4);
    load.add(Operator::value, mesh, [](PointsIn<T, 2> x, MatrixOut<T> values) {
      values.row(0) = T(1) + x.row(0).array();
    });
    EXPECT_NEAR(pairing(V, dense(mass), u2, v2), T(40) / T(3), tol * 40);
    EXPECT_NEAR(pairing(V, dense(stiffness), u2, v2), T(12), tol * 12);
    // The integral of (1 + x) x y over [0, 2]^2 = (2 + 8 / 3) * 2.
    EXPECT_NEAR(dense(load).col(0).dot(interpolate(V, v2)), T(28) / T(3), tol * 10);
  }
  // On [0, 2]^3: u = x^2 + y z and v = x y.
  const Mesh<T, 3> hexes = hex_grid<T>(2, 2);
  const FunctionSpace<T, 3> Q(hexes, Family::Lagrange, 2);
  auto mass = bilinear_form<T>(Q, Q, 4);
  mass.add(Operator::value, Operator::value, hexes);
  auto stiffness = bilinear_form<T>(Q, Q, 4);
  stiffness.add(Operator::grad, Operator::grad, hexes);
  const auto u3 = [](PointsIn<T, 3> x, MatrixOut<T> values) {
    values.row(0) = x.row(0).array().square() + x.row(1).array() * x.row(2).array();
  };
  const auto v3 = [](PointsIn<T, 3> x, MatrixOut<T> values) { values.row(0) = x.row(0).array() * x.row(1).array(); };
  EXPECT_NEAR(pairing(Q, dense(mass), u3, v3), T(80) / T(3), tol * 80);
  EXPECT_NEAR(pairing(Q, dense(stiffness), u3, v3), T(24), tol * 24);
}

TYPED_TEST(AssemblyOperators, SymmetricGradientMatchesGradients) {
  using T = TypeParam;
  // Isotropic elasticity: eps^T C eps in Voigt notation equals grad u : K : grad v with K_{ca,db} = lambda d_ca d_db +
  // mu (d_cd d_ab + d_cb d_ad), component c of the gradient of copy c along a in row SpaceDim c + a.
  const auto check = [](const auto& mesh, auto dimension) {
    constexpr int D = decltype(dimension)::value;
    const T lambda = T(1.3);
    const T mu = T(0.7);
    const FunctionSpace<T, D> q(mesh, Family::Lagrange, 2);
    const ProductSpace<T, D> u({{&q, D}});
    const std::vector<std::array<int, 2>> pairs = voigt_pairs(D);
    const int m = static_cast<int>(pairs.size());
    Matrix<T> voigt = Matrix<T>::Zero(m, m);
    for (int i = 0; i < D; ++i)
      for (int j = 0; j < D; ++j) voigt(i, j) = lambda + (i == j ? 2 * mu : T(0));
    for (int i = D; i < m; ++i) voigt(i, i) = mu;
    Matrix<T> full = Matrix<T>::Zero(D * D, D * D);
    for (int c = 0; c < D; ++c)
      for (int a = 0; a < D; ++a)
        for (int d = 0; d < D; ++d)
          for (int b = 0; b < D; ++b)
            full(D * c + a, D * d + b) =
                lambda * T(c == a) * T(d == b) + mu * (T(c == d) * T(a == b) + T(c == b) * T(a == d));
    auto strain = bilinear_form<T>(u, u, 4);
    strain.add(0, Operator::symmetric_gradient, 0, Operator::symmetric_gradient, mesh, voigt);
    auto gradients = bilinear_form<T>(u, u, 4);
    gradients.add(0, Operator::grad, 0, Operator::grad, mesh, full);
    EXPECT_LT(relative_difference(dense(strain), dense(gradients)), matrix_tolerance<T>()) << "dimension " << D;
  };
  Mesh<T, 2> plane = quad_grid<T>(2, 2, 2);
  bend(plane);
  check(plane, std::integral_constant<int, 2>());
  check(kuhn_cube<T>(), std::integral_constant<int, 3>());
}

TYPED_TEST(AssemblyOperators, IdentitiesBetweenOperators) {
  using T = TypeParam;
  const double tol = matrix_tolerance<T>();
  Mesh<T, 2> mesh = triangle_grid<T>(2, 2, 2);
  bend(mesh);
  const FunctionSpace<T, 2> p2(mesh, Family::Lagrange, 2);
  // The Laplacian is the trace of the Hessian.
  Matrix<T> trace = Matrix<T>::Zero(4, 4);
  trace(0, 0) = trace(0, 3) = trace(3, 0) = trace(3, 3) = T(1);
  auto laplacians = bilinear_form<T>(p2, p2, 4);
  laplacians.add(Operator::laplacian, Operator::laplacian, mesh);
  auto hessians = bilinear_form<T>(p2, p2, 4);
  hessians.add(Operator::hessian, Operator::hessian, mesh, trace);
  EXPECT_LT(relative_difference(dense(laplacians), dense(hessians)), tol);

  // The divergence and the curl of a vector field from its gradient, component SpaceDim c + a for du_c / dx_a.
  const ProductSpace<T, 2> u({{&p2, 2}});
  Matrix<T> div = Matrix<T>::Zero(4, 4);
  div(0, 0) = div(0, 3) = div(3, 0) = div(3, 3) = T(1);
  Matrix<T> curl = Matrix<T>::Zero(4, 4);
  const Eigen::Matrix<T, 4, 1> e(T(0), T(-1), T(1), T(0));  // d u_y / dx - d u_x / dy
  curl = e * e.transpose();
  for (const auto& [op, k] : {std::pair<Operator, Matrix<T>>{Operator::div, div}, {Operator::curl, curl}}) {
    auto direct = bilinear_form<T>(u, u, 4);
    direct.add(0, op, 0, op, mesh);
    auto through = bilinear_form<T>(u, u, 4);
    through.add(0, Operator::grad, 0, Operator::grad, mesh, k);
    EXPECT_LT(relative_difference(dense(direct), dense(through)), tol) << detail::name(op);
  }

  // On surfaces and wires, |grad phi x n| = |grad phi| for tangential gradients: curlS . curlS = grad . grad.
  const Mesh<T, 2, 3> surface = octahedron<T>();
  const FunctionSpace<T, 2, 3> s2(surface, Family::Lagrange, 2);
  auto curls = bilinear_form<T>(s2, s2, 4);
  curls.add(Operator::curlS, Operator::curlS, surface);
  auto grads = bilinear_form<T>(s2, s2, 4);
  grads.add(Operator::grad, Operator::grad, surface);
  EXPECT_LT(relative_difference(dense(curls), dense(grads)), tol);
  const Mesh<T, 1, 2> circle = wire<T, 2>(10, true);
  const FunctionSpace<T, 1, 2> w2(circle, Family::Lagrange, 2);
  auto wire_curls = bilinear_form<T>(w2, w2, 4);
  wire_curls.add(Operator::curlS, Operator::curlS, circle);
  auto wire_grads = bilinear_form<T>(w2, w2, 4);
  wire_grads.add(Operator::grad, Operator::grad, circle);
  EXPECT_LT(relative_difference(dense(wire_curls), dense(wire_grads)), tol);

  // The tangential part is the value without its normal part: (u_t, v_t) = (u, v) - (u . n, v . n), for a vector
  // field and for H(div) on a surface (whose normal part is zero).
  const FunctionSpace<T, 2, 3> s1(surface, Family::Lagrange, 1);
  const ProductSpace<T, 2, 3> field({{&s1, 3}});
  auto tangential = bilinear_form<T>(field, field, 4);
  tangential.add(0, Operator::tangential_component, 0, Operator::tangential_component, surface);
  auto split = bilinear_form<T>(field, field, 4);
  split.add(0, Operator::value, 0, Operator::value, surface)
      .add(0, Operator::normal_component, 0, Operator::normal_component, surface, T(-1));
  EXPECT_LT(relative_difference(dense(tangential), dense(split)), tol);
  const FunctionSpace<T, 2, 3> rt(surface, Family::RT, 1);
  auto rt_tangential = bilinear_form<T>(rt, rt, 4);
  rt_tangential.add(Operator::tangential_component, Operator::tangential_component, surface);
  auto rt_values = bilinear_form<T>(rt, rt, 4);
  rt_values.add(Operator::value, Operator::value, surface);
  EXPECT_LT(relative_difference(dense(rt_tangential), dense(rt_values)), tol);
  auto rt_normal = bilinear_form<T>(rt, rt, 4);
  rt_normal.add(Operator::normal_component, Operator::value, surface, Matrix<T>::Ones(1, 3));
  EXPECT_LT(double(dense(rt_normal).cwiseAbs().maxCoeff()), tol);

  // Two copies with a scalar (one product added to each copy) against the same term with an identity matrix (the
  // general path); and a scalar function against the tensor function c I.
  const ProductSpace<T, 2> two({{&p2, 2}});
  auto scalar = bilinear_form<T>(two, two, 4);
  scalar.add(0, Operator::grad, 0, Operator::grad, mesh, T(2));
  auto matrix = bilinear_form<T>(two, two, 4);
  matrix.add(0, Operator::grad, 0, Operator::grad, mesh, Matrix<T>(T(2) * Matrix<T>::Identity(4, 4)));
  EXPECT_LT(relative_difference(dense(scalar), dense(matrix)), tol);
  const auto k = varying_scalar<T, 2>();
  auto one_row = bilinear_form<T>(two, two, 4);
  one_row.add(0, Operator::value, 0, Operator::value, mesh, material_rows<T, 2>(k));
  auto full_rows = bilinear_form<T>(two, two, 4);
  full_rows.add(0, Operator::value, 0, Operator::value, mesh,
                tensor(material_rows<T, 2>([k](const Eigen::Matrix<T, 2, 1>& x) {
                  return Matrix<T>(k(x)(0, 0) * Matrix<T>::Identity(2, 2));
                })));
  EXPECT_LT(relative_difference(dense(one_row), dense(full_rows)), tol);
}

TYPED_TEST(AssemblyOperators, ColoursSelectTheCells) {
  using T = TypeParam;
  Mesh<T, 2> mesh = quad_grid<T>(2, 2, 1);
  for (Index c = 0; c < mesh.num_cells(); ++c) mesh.colors()(c) = c < 2 ? 10 : 11;
  const FunctionSpace<T, 2> V(mesh, Family::Lagrange, 1);
  auto both = bilinear_form<T>(V, V, 2);
  both.add(Operator::grad, Operator::grad, mesh, T(1), {10}).add(Operator::grad, Operator::grad, mesh, T(50), {11});
  auto by_cell = bilinear_form<T>(V, V, 2);
  by_cell.add(Operator::grad, Operator::grad, mesh, [](Index cell, PointsIn<T, 2>, MatrixOut<T> values) {
    values.setConstant(cell < 2 ? T(1) : T(50));
  });
  EXPECT_LT(relative_difference(dense(both), dense(by_cell)), matrix_tolerance<T>());
  auto none = bilinear_form<T>(V, V, 2);
  none.add(Operator::grad, Operator::grad, mesh, T(1), {12});
  EXPECT_EQ(dense(none).cwiseAbs().maxCoeff(), T(0));
}

TYPED_TEST(AssemblyOperators, Errors) {
  using T = TypeParam;
  const Mesh<T, 2> mesh = quad_grid<T>(2, 2, 1);
  const Mesh<T, 2> other = quad_grid<T>(2, 2, 1);
  const FunctionSpace<T, 2> V(mesh, Family::Lagrange, 1);
  const FunctionSpace<T, 2> W(other, Family::Lagrange, 1);
  const FunctionSpace<T, 2> rt(mesh, Family::RT, 1);
  const ProductSpace<T, 2> u({{&V, 2}, {&V, 1}});
  auto a = bilinear_form<T>(V, V, 2);
  EXPECT_TRUE(contains(error_of([&] { a.add(Operator::div, Operator::value, mesh); }),
                       "the operator div does not apply to field 0"));
  EXPECT_TRUE(contains(error_of([&] { a.add(Operator::normal_component, Operator::value, mesh); }),
                       "lines in the plane or surfaces in space"));
  EXPECT_TRUE(contains(error_of([&] { a.add(Operator::value, Operator::value, other); }),
                       "the integration mesh is not the mesh of the test space"));
  EXPECT_TRUE(contains(error_of([&] { a.add(Operator::grad, Operator::value, mesh); }),
                       "a number needs two operators of the same components"));
  EXPECT_TRUE(contains(error_of([&] { a.add(Operator::grad, Operator::grad, mesh, Matrix<T>::Identity(3, 3)); }),
                       "the matrix is 3 x 3, and the operators need 2 x 2"));
  EXPECT_TRUE(contains(error_of([&] {
                         a.add(Operator::grad, Operator::value, mesh,
                               tensor([](PointsIn<T, 2>, MatrixOut<T>) {}));
                       }),
                       "fe::tensor needs two operators of the same components"));
  auto r = bilinear_form<T>(rt, rt, 2);
  EXPECT_TRUE(contains(error_of([&] { r.add(Operator::grad, Operator::grad, mesh); }),
                       "it needs a scalar family without l2_piola"));
  EXPECT_TRUE(contains(error_of([&] { r.add(Operator::curl, Operator::curl, mesh); }), "the operator curl"));
  auto p = bilinear_form<T>(u, u, 2);
  EXPECT_TRUE(contains(error_of([&] { p.add(2, Operator::value, 0, Operator::value, mesh); }),
                       "the test field 2 is out of range (2 fields)"));
  EXPECT_TRUE(contains(error_of([&] { p.add(1, Operator::div, 1, Operator::value, mesh); }),
                       "the operator div does not apply to field 1 (1 copy"));
  EXPECT_TRUE(contains(error_of([&] { p.add(0, Operator::symmetric_gradient, 1, Operator::value, mesh); }),
                       "the operators have 3 and 1 components"));
  EXPECT_TRUE(contains(error_of([&] { bilinear_form<T>(V, V, -1); }), "the degree is negative"));
  auto l = linear_form<T>(V, 2, 2);
  EXPECT_TRUE(contains(error_of([&] { l.add(Operator::value, mesh, T(1), {}, 2); }),
                       "the column 2 is out of range (2 columns)"));
  EXPECT_TRUE(contains(error_of([&] { l.add(Operator::grad, mesh, T(1)); }),
                       "a number needs an operator of 1 component"));
  EXPECT_TRUE(contains(error_of([&] { linear_form<T>(V, 2, 0); }), "at least one column"));
  auto mixed = bilinear_form<T>(V, W, 2);
  EXPECT_TRUE(contains(error_of([&] { mixed.add_cells([](const auto&, MatrixOut<T>) {}); }),
                       "the test and trial spaces of a kernel must be on the same mesh"));
  EXPECT_TRUE(contains(error_of([&] {
                         Matrix<T> A;
                         AssemblyOptions options;
                         options.threads = -1;
                         assemble(a, A, options);
                       }),
                       "the number of threads is negative"));
}

}  // namespace
}  // namespace fe::test
