// Tests of the error functions of module 5 (errors.hpp): no error for the functions of the spaces, every operator
// against squares computed apart from the module, known integrals, the formula from assembled forms of section 37.11
// of the guide, products in both numberings and blocks of x, colours, derived meshes, complex coefficients, threads,
// and the errors.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include <Eigen/SparseCore>

#include "fe/assembly/errors.hpp"
#include "fe/mesh/operations.hpp"
#include "assembly_problem.hpp"

namespace fe::test {
namespace {

using AllScalars = ::testing::Types<float, double, std::complex<float>, std::complex<double>>;

template <class S>
class AssemblyErrors : public ::testing::Test {};
TYPED_TEST_SUITE(AssemblyErrors, AllScalars);

template <class T>
class AssemblyErrorsReal : public ::testing::Test {};
TYPED_TEST_SUITE(AssemblyErrorsReal, Scalars);

template <class S>
class AssemblyErrorsComplex : public ::testing::Test {};
TYPED_TEST_SUITE(AssemblyErrorsComplex, ComplexScalars);

/// Tolerance of a relative error that vanishes up to rounding: 1e-4 in float, 1e-10 in double.
template <class S>
double zero_tolerance() {
  return std::is_same_v<Real<S>, float> ? 1e-4 : 1e-10;
}

/// Coefficients that vary from one DOF to the next (complex when S is).
template <class S>
Vector<S> coefficients(Index n, int seed = 0) {
  using T = Real<S>;
  Vector<S> x(n);
  for (Index i = 0; i < n; ++i) {
    const T re = T(std::sin(1.3 * double(i) + double(seed)));
    if constexpr (std::is_same_v<S, T>)
      x(i) = re;
    else
      x(i) = S(re, T(std::cos(0.7 * double(i) - double(seed))));
  }
  return x;
}

// --- the calls on a plain space (field 0) or on a field of a product ---

template <class T, int Dim, int SpaceDim, class X, class... Args>
T norm_of(const FunctionSpace<T, Dim, SpaceDim>& space, int field, const X& x, Args&&... args) {
  EXPECT_EQ(field, 0);
  return error_norm(space, x, std::forward<Args>(args)...);
}
template <class T, int Dim, int SpaceDim, class X, class Op, class... Args>
T norm_of(const ProductSpace<T, Dim, SpaceDim>& product, int field, const X& x, Op op, Args&&... args) {
  return error_norm(product, x, field, op, std::forward<Args>(args)...);
}
template <class T, int Dim, int SpaceDim, class X, class... Args>
void cells_of(const FunctionSpace<T, Dim, SpaceDim>& space, int field, const X& x, Args&&... args) {
  EXPECT_EQ(field, 0);
  cell_errors(space, x, std::forward<Args>(args)...);
}
template <class T, int Dim, int SpaceDim, class X, class Op, class... Args>
void cells_of(const ProductSpace<T, Dim, SpaceDim>& product, int field, const X& x, Op op, Args&&... args) {
  cell_errors(product, x, field, op, std::forward<Args>(args)...);
}

// --- squares computed apart from the module ---

/// reference_operator, with curlS of a volume space on a facet: grad v x n with the normal of the facet values.
template <class T, int Dim, int SpaceDim>
Matrix<T> trace_operator(const CellValues<T, Dim, SpaceDim>& v, Operator op, int copies, int q) {
  if (op != Operator::curlS || Dim == SpaceDim - 1) return reference_operator(v, op, copies, q);
  const Matrix<T> g = v.grad_bf()[q];  // s x SpaceDim
  const Vector<T> n = v.normals().col(q);
  const int s = v.size();
  const int c1 = SpaceDim == 3 ? 3 : 1;
  Matrix<T> one = Matrix<T>::Zero(s, c1);
  if (SpaceDim == 3) {
    for (int k = 0; k < 3; ++k)
      for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) one.col(k) += T(levi_civita(k, a, b)) * g.col(a) * n(b);
  } else {
    one.col(0) = g.col(0) * n(1) - g.col(1) * n(0);
  }
  Matrix<T> out = Matrix<T>::Zero(copies * s, copies * c1);
  for (int c = 0; c < copies; ++c) out.block(c * s, c * c1, s, c1) = one;
  return out;
}

/// The rule of `values` applied to |B x - f|^2, B the operator of trace_operator on the field at each point and f the
/// matrix of `exact` there.
template <class S, class Values, int SpaceDim>
Real<S> reference_square(const Values& values, int field, Operator op, const Vector<S>& x,
                         const PointMaterial<S, SpaceDim>& exact) {
  using T = Real<S>;
  const auto& v = field_values(values, field);
  const int copies = field_copies(values, field);
  const int row = field_row(values, field);
  const Span<Index> dofs = values.dofs();
  Vector<S> local(copies * v.size());
  for (Index i = 0; i < local.size(); ++i) local(i) = x(dofs[row + i]);
  const auto w = v.weights();
  const auto points = v.points();
  T sum(0);
  for (int q = 0; q < v.num_points(); ++q) {
    const Matrix<S> B = trace_operator(v, op, copies, q).template cast<S>();
    const Eigen::Matrix<T, SpaceDim, 1> point = points.col(q);
    const Vector<S> e = B.transpose() * local - exact(point);
    sum += w(q) * e.squaredNorm();
  }
  return sum;
}

/// The squares of the cells of the mesh of the space.
template <class S, class Space, int SpaceDim>
Vector<Real<S>> reference_cells(const Space& space, int field, Operator op, const Vector<S>& x,
                                const PointMaterial<S, SpaceDim>& exact, int degree) {
  using T = Real<S>;
  using Traits = detail::SpaceTraits<Space>;
  const auto& mesh = space.mesh();
  typename Traits::Values values(space);
  Vector<T> out(mesh.num_cells());
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    values.reinit(c, quadrature<T, Traits::dim>(mesh.cell_shape(c), degree));
    out(c) = reference_square(values, field, op, x, exact);
  }
  return out;
}

/// The squares of the cells of a mesh of facets derived from the mesh of the space, on the facets of their source
/// cells.
template <class S, class Space, int E, int SpaceDim>
Vector<Real<S>> reference_facets(const Space& space, const DerivedMesh<Real<S>, E, SpaceDim>& derived, int field,
                                 Operator op, const Vector<S>& x, const PointMaterial<S, SpaceDim>& exact,
                                 int degree) {
  using T = Real<S>;
  using Traits = detail::SpaceTraits<Space>;
  constexpr int Dim = Traits::dim;
  static_assert(E == Dim - 1);
  const auto& mesh = space.mesh();
  typename Traits::Values values(space);
  Vector<T> out(derived.mesh.num_cells());
  for (Index c = 0; c < derived.mesh.num_cells(); ++c) {
    const Index cell = derived.link.cell[static_cast<std::size_t>(c)];
    const int facet = derived.link.entity[static_cast<std::size_t>(c)];
    const Shape shape = reference_element<T, Dim>(mesh.cell_shape(cell)).entity_shape(Dim - 1, facet);
    values.reinit(cell, facet, quadrature<T, Dim - 1>(shape, degree));
    out(c) = reference_square(values, field, op, x, exact);
  }
  return out;
}

/// cell_errors on the mesh of the space against reference_cells, with coefficients and a datum that vary.
template <class S, class Space>
void expect_cells(const Space& space, int field, Operator op, int components, int degree = 6) {
  using T = Real<S>;
  constexpr int D = detail::SpaceTraits<Space>::space_dim;
  const Vector<S> x = coefficients<S>(space.num_dofs(), components);
  const PointMaterial<S, D> exact = varying_matrix<S, D>(components, 1, 1);
  Vector<T> squares(space.mesh().num_cells());
  cells_of(space, field, x, op, space.mesh(), material_rows<S, D>(exact), degree, squares);
  const Vector<T> reference = reference_cells<S>(space, field, op, x, exact, degree);
  EXPECT_LT(relative_difference(squares, reference), matrix_tolerance<S>()) << detail::name(op) << " on " << field;
  EXPECT_GT(double(reference.maxCoeff()), 0.0) << detail::name(op);
  const T norm = norm_of(space, field, x, op, space.mesh(), material_rows<S, D>(exact), degree);
  EXPECT_NEAR(double(norm), std::sqrt(double(reference.sum())), matrix_tolerance<S>() * double(norm));
}

/// The same on a mesh of facets derived from the mesh of the space.
template <class S, class Space, int E, int D>
void expect_facets(const Space& space, const DerivedMesh<Real<S>, E, D>& derived, int field, Operator op,
                   int components, const std::vector<int>& colors = {}, int degree = 6) {
  using T = Real<S>;
  const Vector<S> x = coefficients<S>(space.num_dofs(), components + 3);
  const PointMaterial<S, D> exact = varying_matrix<S, D>(components, 1, 2);
  Vector<T> squares(derived.mesh.num_cells());
  cells_of(space, field, x, op, derived, material_rows<S, D>(exact), degree, squares, colors);
  Vector<T> reference = reference_facets<S>(space, derived, field, op, x, exact, degree);
  for (Index c = 0; c < reference.size(); ++c)
    if (!colors.empty() && std::find(colors.begin(), colors.end(),
                                     derived.mesh.colors(E)[static_cast<std::size_t>(c)]) == colors.end())
      reference(c) = T(0);
  EXPECT_LT(relative_difference(squares, reference), matrix_tolerance<S>()) << detail::name(op) << " on " << field;
  EXPECT_GT(double(reference.maxCoeff()), 0.0) << detail::name(op);
}

// --- no error for the functions of the spaces ---

/// The error of x relative to the norm of A u (the error of the zero function), which must not vanish.
template <class Space, class T, class Domain, class F>
double relative_error(const Space& space, int field, const Vector<T>& x, Operator op, const Domain& mesh,
                      const F& exact, int degree = 8) {
  const Vector<T> zero = Vector<T>::Zero(x.size());
  const double norm = double(norm_of(space, field, zero, op, mesh, exact, degree));
  EXPECT_GT(norm, 0.0) << detail::name(op);
  return double(norm_of(space, field, x, op, mesh, exact, degree)) / norm;
}

TYPED_TEST(AssemblyErrorsReal, ScalarFamiliesHaveNoErrorOnTheirPolynomials) {
  using T = TypeParam;
  const double tolerance = zero_tolerance<T>();
  // P3 on straight triangles holds the cubic u, and Q2 on squares the biquadratic v.
  const Mesh<T, 2> triangles = triangle_grid<T>(2, 2, 1);
  const Mesh<T, 2> quads = quad_grid<T>(2, 2, 1);
  const FunctionSpace<T, 2> p3(triangles, Family::Lagrange, 3);
  const FunctionSpace<T, 2> q2(quads, Family::Lagrange, 2);
  const auto u = [](PointsIn<T, 2> p, MatrixOut<T> v) {
    const auto x = p.row(0).array();
    const auto y = p.row(1).array();
    v.row(0) = x.cube() + x.square() * y - y.cube() + T(2) * x * y + T(1);
  };
  const auto grad_u = [](PointsIn<T, 2> p, MatrixOut<T> v) {
    const auto x = p.row(0).array();
    const auto y = p.row(1).array();
    v.row(0) = T(3) * x.square() + T(2) * x * y + T(2) * y;
    v.row(1) = x.square() - T(3) * y.square() + T(2) * x;
  };
  const auto hessian_u = [](PointsIn<T, 2> p, MatrixOut<T> v) {
    const auto x = p.row(0).array();
    const auto y = p.row(1).array();
    v.row(0) = T(6) * x + T(2) * y;
    v.row(1) = T(2) * x + T(2);
    v.row(2) = T(2) * x + T(2);
    v.row(3) = T(-6) * y;
  };
  const auto laplacian_u = [](PointsIn<T, 2> p, MatrixOut<T> v) { v.row(0) = T(6) * p.row(0) - T(4) * p.row(1); };
  const Vector<T> x = interpolate(p3, u);
  EXPECT_LT(relative_error(p3, 0, x, Operator::value, triangles, u), tolerance);
  EXPECT_LT(relative_error(p3, 0, x, Operator::grad, triangles, grad_u), tolerance);
  EXPECT_LT(relative_error(p3, 0, x, Operator::hessian, triangles, hessian_u), tolerance);
  EXPECT_LT(relative_error(p3, 0, x, Operator::laplacian, triangles, laplacian_u), tolerance);

  const auto v = [](PointsIn<T, 2> p, MatrixOut<T> w) {
    const auto x = p.row(0).array();
    const auto y = p.row(1).array();
    w.row(0) = x.square() * y.square() + x * y - y.square();
  };
  const auto grad_v = [](PointsIn<T, 2> p, MatrixOut<T> w) {
    const auto x = p.row(0).array();
    const auto y = p.row(1).array();
    w.row(0) = T(2) * x * y.square() + y;
    w.row(1) = T(2) * x.square() * y + x - T(2) * y;
  };
  const auto hessian_v = [](PointsIn<T, 2> p, MatrixOut<T> w) {
    const auto x = p.row(0).array();
    const auto y = p.row(1).array();
    w.row(0) = T(2) * y.square();
    w.row(1) = T(4) * x * y + T(1);
    w.row(2) = T(4) * x * y + T(1);
    w.row(3) = T(2) * x.square() - T(2);
  };
  const auto laplacian_v = [](PointsIn<T, 2> p, MatrixOut<T> w) {
    w.row(0) = T(2) * p.row(0).array().square() + T(2) * p.row(1).array().square() - T(2);
  };
  const Vector<T> y = interpolate(q2, v);
  EXPECT_LT(relative_error(q2, 0, y, Operator::value, quads, v), tolerance);
  EXPECT_LT(relative_error(q2, 0, y, Operator::grad, quads, grad_v), tolerance);
  EXPECT_LT(relative_error(q2, 0, y, Operator::hessian, quads, hessian_v), tolerance);
  EXPECT_LT(relative_error(q2, 0, y, Operator::laplacian, quads, laplacian_v), tolerance);
  // Not in the space: the error does not vanish.
  EXPECT_GT(relative_error(q2, 0, y, Operator::value, quads, u), 1e-2);
}

TYPED_TEST(AssemblyErrorsReal, VectorFamiliesAndFieldsHaveNoErrorOnTheirFunctions) {
  using T = TypeParam;
  const double tolerance = zero_tolerance<T>();
  // RT on squares holds (1 + 2x, -1 + 3y), and N1 on triangles (1 - y, 2 + x), on any degree.
  const Mesh<T, 2> quads = quad_grid<T>(2, 2, 1);
  const Mesh<T, 2> triangles = triangle_grid<T>(2, 2, 1);
  const FunctionSpace<T, 2> rt(quads, Family::RT, 1);
  const FunctionSpace<T, 2> n1(triangles, Family::N1, 1);
  const auto flux = [](PointsIn<T, 2> p, MatrixOut<T> v) {
    v.row(0) = T(1) + T(2) * p.row(0).array();
    v.row(1) = T(-1) + T(3) * p.row(1).array();
  };
  const auto rotation = [](PointsIn<T, 2> p, MatrixOut<T> v) {
    v.row(0) = T(1) - p.row(1).array();
    v.row(1) = T(2) + p.row(0).array();
  };
  const Vector<T> a = interpolate(rt, flux);
  const Vector<T> b = interpolate(n1, rotation);
  EXPECT_LT(relative_error(rt, 0, a, Operator::value, quads, flux), tolerance);
  EXPECT_LT(relative_error(rt, 0, a, Operator::div, quads, T(5)), tolerance);
  EXPECT_LT(relative_error(n1, 0, b, Operator::value, triangles, rotation), tolerance);
  EXPECT_LT(relative_error(n1, 0, b, Operator::curl, triangles, T(2)), tolerance);

  // A quadratic vector field in P2 x P2: its value, gradient (copy after copy), divergence, curl and strain.
  const FunctionSpace<T, 2> p2(triangles, Family::Lagrange, 2);
  const ProductSpace<T, 2> field({{&p2, 2}});
  const auto u = [](PointsIn<T, 2> p, MatrixOut<T> v) {
    const auto x = p.row(0).array();
    const auto y = p.row(1).array();
    v.row(0) = x.square() - y;
    v.row(1) = x * y + y.square();
  };
  const auto grad_u = [](PointsIn<T, 2> p, MatrixOut<T> v) {
    const auto x = p.row(0).array();
    const auto y = p.row(1).array();
    v.row(0) = T(2) * x;
    v.row(1).setConstant(T(-1));
    v.row(2) = y;
    v.row(3) = x + T(2) * y;
  };
  const auto div_u = [](PointsIn<T, 2> p, MatrixOut<T> v) { v.row(0) = T(3) * p.row(0) + T(2) * p.row(1); };
  const auto curl_u = [](PointsIn<T, 2> p, MatrixOut<T> v) { v.row(0) = p.row(1).array() + T(1); };
  const auto strain_u = [](PointsIn<T, 2> p, MatrixOut<T> v) {
    const auto x = p.row(0).array();
    const auto y = p.row(1).array();
    v.row(0) = T(2) * x;
    v.row(1) = x + T(2) * y;
    v.row(2) = y - T(1);  // engineering shear: d u_x / dy + d u_y / dx
  };
  Vector<T> x = Vector<T>::Zero(field.num_dofs());
  interpolate(field, 0, u, x);
  EXPECT_LT(relative_error(field, 0, x, Operator::value, triangles, u), tolerance);
  EXPECT_LT(relative_error(field, 0, x, Operator::grad, triangles, grad_u), tolerance);
  EXPECT_LT(relative_error(field, 0, x, Operator::div, triangles, div_u), tolerance);
  EXPECT_LT(relative_error(field, 0, x, Operator::curl, triangles, curl_u), tolerance);
  EXPECT_LT(relative_error(field, 0, x, Operator::symmetric_gradient, triangles, strain_u), tolerance);

  // In space: u = (y z, x^2, x y + z^2) in P2 x P2 x P2 on tetrahedra.
  const Mesh<T, 3> cube = kuhn_cube<T>();
  const FunctionSpace<T, 3> q(cube, Family::Lagrange, 2);
  const ProductSpace<T, 3> solid({{&q, 3}});
  const auto w = [](PointsIn<T, 3> p, MatrixOut<T> v) {
    const auto x = p.row(0).array();
    const auto y = p.row(1).array();
    const auto z = p.row(2).array();
    v.row(0) = y * z;
    v.row(1) = x.square();
    v.row(2) = x * y + z.square();
  };
  const auto div_w = [](PointsIn<T, 3> p, MatrixOut<T> v) { v.row(0) = T(2) * p.row(2); };
  const auto curl_w = [](PointsIn<T, 3> p, MatrixOut<T> v) {
    v.row(0) = p.row(0);
    v.row(1).setZero();
    v.row(2) = T(2) * p.row(0) - p.row(2);
  };
  const auto strain_w = [](PointsIn<T, 3> p, MatrixOut<T> v) {  // xx, yy, zz, yz, xz, xy
    v.row(0).setZero();
    v.row(1).setZero();
    v.row(2) = T(2) * p.row(2);
    v.row(3) = p.row(0);
    v.row(4) = T(2) * p.row(1);
    v.row(5) = p.row(2) + T(2) * p.row(0);
  };
  Vector<T> s = Vector<T>::Zero(solid.num_dofs());
  interpolate(solid, 0, w, s);
  EXPECT_LT(relative_error(solid, 0, s, Operator::value, cube, w), tolerance);
  EXPECT_LT(relative_error(solid, 0, s, Operator::div, cube, div_w), tolerance);
  EXPECT_LT(relative_error(solid, 0, s, Operator::curl, cube, curl_w), tolerance);
  EXPECT_LT(relative_error(solid, 0, s, Operator::symmetric_gradient, cube, strain_w), tolerance);
}

TYPED_TEST(AssemblyErrorsReal, LinearFunctionsHaveNoErrorOnCurvedCells) {
  using T = TypeParam;
  const double tolerance = zero_tolerance<T>();
  // The isoparametric spaces of order 2 hold the functions linear in x and y, whatever the curvature of the cells.
  Mesh<T, 2> triangles = triangle_grid<T>(2, 2, 2);
  bend(triangles);
  Mesh<T, 2> quads = quad_grid<T>(2, 2, 2);
  bend(quads);
  const auto u = [](PointsIn<T, 2> p, MatrixOut<T> v) {
    v.row(0) = T(1) + T(2) * p.row(0).array() - T(3) * p.row(1).array();
  };
  const Matrix<T> grad_u = (Matrix<T>(2, 1) << T(2), T(-3)).finished();
  for (const Mesh<T, 2>* mesh : {&triangles, &quads}) {
    const FunctionSpace<T, 2> V(*mesh, Family::Lagrange, 2);
    const Vector<T> x = interpolate(V, u);
    EXPECT_LT(relative_error(V, 0, x, Operator::value, *mesh, u), tolerance);
    EXPECT_LT(relative_error(V, 0, x, Operator::grad, *mesh, grad_u), tolerance);
    // The second derivatives vanish, measured against the gradient.
    const double scale = double(error_norm(V, Vector<T>::Zero(x.size()), Operator::grad, *mesh, grad_u, 8));
    EXPECT_LT(double(error_norm(V, x, Operator::hessian, *mesh, Matrix<T>::Zero(4, 1), 8)), tolerance * scale);
    EXPECT_LT(double(error_norm(V, x, Operator::laplacian, *mesh, T(0), 8)), tolerance * scale);
    // A linear vector field: its divergence 2, curl 5 and strain (1, 1, 1).
    const ProductSpace<T, 2> field({{&V, 2}});
    const auto w = [](PointsIn<T, 2> p, MatrixOut<T> v) {
      v.row(0) = p.row(0) - T(2) * p.row(1);
      v.row(1) = T(3) * p.row(0) + p.row(1);
    };
    Vector<T> y = Vector<T>::Zero(field.num_dofs());
    interpolate(field, 0, w, y);
    EXPECT_LT(relative_error(field, 0, y, Operator::value, *mesh, w), tolerance);
    EXPECT_LT(relative_error(field, 0, y, Operator::div, *mesh, T(2)), tolerance);
    EXPECT_LT(relative_error(field, 0, y, Operator::curl, *mesh, T(5)), tolerance);
    EXPECT_LT(relative_error(field, 0, y, Operator::symmetric_gradient, *mesh, Matrix<T>::Ones(3, 1)), tolerance);
  }
}

// --- every operator against squares computed apart ---

TYPED_TEST(AssemblyErrors, EveryOperatorOnCurvedCellsMatchesSquaresComputedApart) {
  using S = TypeParam;
  using T = Real<S>;
  Mesh<T, 2> triangles = shuffled(triangle_grid<T>(2, 2, 2));
  bend(triangles);
  Mesh<T, 2> quads = shuffled(quad_grid<T>(2, 2, 2));
  bend(quads);
  const FunctionSpace<T, 2> p3(triangles, Family::Lagrange, 3);
  const FunctionSpace<T, 2> q2(quads, Family::Lagrange, 2);
  const FunctionSpace<T, 2> rt(quads, Family::RT, 1);
  const FunctionSpace<T, 2> n1(triangles, Family::N1, 2);
  SpaceOptions piola;
  piola.l2_piola = true;
  const FunctionSpace<T, 2> dg(quads, Family::DG, 1, piola);
  for (const FunctionSpace<T, 2>* V : {&p3, &q2}) {
    expect_cells<S>(*V, 0, Operator::value, 1);
    expect_cells<S>(*V, 0, Operator::grad, 2);
    expect_cells<S>(*V, 0, Operator::hessian, 4);
    expect_cells<S>(*V, 0, Operator::laplacian, 1);
  }
  expect_cells<S>(rt, 0, Operator::value, 2);
  expect_cells<S>(rt, 0, Operator::div, 1);
  expect_cells<S>(n1, 0, Operator::value, 2);
  expect_cells<S>(n1, 0, Operator::curl, 1);
  expect_cells<S>(dg, 0, Operator::value, 1);

  // The fields of a product numbered by node: a vector field and a scalar.
  const FunctionSpace<T, 2> p2(triangles, Family::Lagrange, 2);
  const ProductSpace<T, 2> product({{&p2, 2}, {&p3, 1}}, Numbering::by_node);
  expect_cells<S>(product, 0, Operator::value, 2);
  expect_cells<S>(product, 0, Operator::grad, 4);
  expect_cells<S>(product, 0, Operator::div, 1);
  expect_cells<S>(product, 0, Operator::curl, 1);
  expect_cells<S>(product, 0, Operator::symmetric_gradient, 3);
  expect_cells<S>(product, 0, Operator::hessian, 8);
  expect_cells<S>(product, 1, Operator::value, 1);
  expect_cells<S>(product, 1, Operator::grad, 2);

  // In space: tetrahedra, curved hexahedra and a surface.
  const Mesh<T, 3> cube = shuffled(kuhn_cube<T>());
  Mesh<T, 3> hexes = hex_grid<T>(2, 2);
  bend(hexes);
  const FunctionSpace<T, 3> p2_3(cube, Family::Lagrange, 2);
  const ProductSpace<T, 3> solid({{&p2_3, 3}});
  const FunctionSpace<T, 3> ned(cube, Family::N1, 1);
  const FunctionSpace<T, 3> rt3(hexes, Family::RT, 1);
  const FunctionSpace<T, 3> q2_3(hexes, Family::Lagrange, 2);
  expect_cells<S>(solid, 0, Operator::div, 1);
  expect_cells<S>(solid, 0, Operator::curl, 3);
  expect_cells<S>(solid, 0, Operator::symmetric_gradient, 6);
  expect_cells<S>(ned, 0, Operator::curl, 3);
  expect_cells<S>(rt3, 0, Operator::div, 1);
  expect_cells<S>(q2_3, 0, Operator::hessian, 9);
  const Mesh<T, 2, 3> surface = octahedron<T>();
  const FunctionSpace<T, 2, 3> on_surface(surface, Family::Lagrange, 2);
  expect_cells<S>(on_surface, 0, Operator::curlS, 3);
  expect_cells<S>(on_surface, 0, Operator::grad, 3);
  expect_cells<S>(on_surface, 0, Operator::normal_derivative, 1);  // 0 for u_h, the gradient being tangent
}

TYPED_TEST(AssemblyErrors, DerivedMeshesMatchSquaresComputedApart) {
  using S = TypeParam;
  using T = Real<S>;
  // Curved triangles and quadrangles, their boundary coloured 1, 2, 3 in turn, and every edge.
  Mesh<T, 2> mesh = shuffled(mixed_mesh<T>(2));
  bend(mesh);
  int k = 0;
  for (Index f = 0; f < mesh.num_entities(1); ++f)
    if (mesh.entity_cells(1, f).size() == 1) mesh.colors(1)(f) = 1 + k++ % 3;
  const DerivedMesh<T, 1, 2> gamma = boundary(mesh);
  const DerivedMesh<T, 1, 2> edges = entities<1>(mesh);
  const FunctionSpace<T, 2> p2(mesh, Family::Lagrange, 2);
  const ProductSpace<T, 2> field({{&p2, 2}, {&p2, 1}});
  expect_facets<S>(p2, gamma, 0, Operator::value, 1);
  expect_facets<S>(p2, gamma, 0, Operator::grad, 2, {1, 3});
  expect_facets<S>(p2, gamma, 0, Operator::normal_derivative, 1);
  expect_facets<S>(p2, gamma, 0, Operator::hessian, 4, {2});
  expect_facets<S>(p2, gamma, 0, Operator::curlS, 1);
  expect_facets<S>(field, gamma, 0, Operator::normal_component, 1);
  expect_facets<S>(field, gamma, 0, Operator::tangential_component, 2);
  expect_facets<S>(field, gamma, 0, Operator::div, 1);
  expect_facets<S>(field, gamma, 1, Operator::normal_derivative, 1);
  // Every edge, interior ones included, on the side of its first cell.
  expect_facets<S>(p2, edges, 0, Operator::value, 1);
  expect_facets<S>(field, edges, 0, Operator::grad, 4);

  // The vector families on the boundary of tetrahedra.
  const Mesh<T, 3> cube = shuffled(kuhn_cube<T>());
  const DerivedMesh<T, 2, 3> faces = boundary(cube);
  const FunctionSpace<T, 3> rt(cube, Family::RT, 1);
  const FunctionSpace<T, 3> ned(cube, Family::N1, 1);
  const FunctionSpace<T, 3> p1(cube, Family::Lagrange, 1);
  const ProductSpace<T, 3> solid({{&p1, 3}});
  expect_facets<S>(rt, faces, 0, Operator::normal_component, 1);
  expect_facets<S>(ned, faces, 0, Operator::tangential_component, 3);
  expect_facets<S>(solid, faces, 0, Operator::normal_component, 1);
  expect_facets<S>(p1, faces, 0, Operator::normal_derivative, 1);
  expect_facets<S>(p1, faces, 0, Operator::curlS, 3);
}

// --- known integrals and the formula from assembled forms ---

TYPED_TEST(AssemblyErrorsReal, KnownIntegrals) {
  using T = TypeParam;
  const double tolerance = matrix_tolerance<T>();
  // On [0, 2]^2: the norm of x is 4 / sqrt(3), the norm of 1 on the boundary sqrt(8), and the norm of the gradient of
  // the interpolant of x + 2y sqrt(5 * 4).
  const Mesh<T, 2> mesh = triangle_grid<T>(2, 2, 1);
  const FunctionSpace<T, 2> V(mesh, Family::Lagrange, 1);
  const Vector<T> zero = Vector<T>::Zero(V.num_dofs());
  const auto x = [](PointsIn<T, 2> p, MatrixOut<T> v) { v.row(0) = p.row(0); };
  EXPECT_NEAR(double(error_norm(V, zero, Operator::value, mesh, x, 2)), 4.0 / std::sqrt(3.0), tolerance);
  EXPECT_NEAR(double(error_norm(V, zero, Operator::value, boundary(mesh), T(1), 0)), std::sqrt(8.0), tolerance);
  const Vector<T> u = interpolate(V, [](PointsIn<T, 2> p, MatrixOut<T> v) { v.row(0) = p.row(0) + T(2) * p.row(1); });
  EXPECT_NEAR(double(error_norm(V, u, Operator::grad, mesh, Matrix<T>::Zero(2, 1), 0)), std::sqrt(20.0), tolerance);
  // The norm of u_h itself, with the datum 0, is that of x + 2y: sqrt(4 (4/3 + 4 + 16/3)) = sqrt(128 / 3).
  EXPECT_NEAR(double(error_norm(V, u, Operator::value, mesh, T(0), 2)), std::sqrt(128.0 / 3.0), tolerance * 10);
  // A rule of degree 0 is not exact for x^2: one point per triangle.
  EXPECT_GT(std::abs(double(error_norm(V, zero, Operator::value, mesh, x, 0)) - 4.0 / std::sqrt(3.0)), 1e-2);
}

/// The formula from assembled forms of section 37.11 of the guide: the square of the error is x^T M x - 2 x^T b + c.
template <class T, class Space, class F, class G>
double forms_error(const Space& space, const Vector<T>& x, Operator op, const Mesh<T, 2>& mesh, const F& exact,
                   const G& squared, int degree) {
  auto m = bilinear_form<T>(space, space, degree);
  m.add(op, op, mesh);
  auto b = linear_form<T>(space, degree);
  b.add(op, mesh, exact);
  const FunctionSpace<T, 2> p0(mesh, Family::DG, 0);
  auto c = linear_form<T>(p0, degree);
  c.add(Operator::value, mesh, squared);
  Eigen::SparseMatrix<T> M;
  Matrix<T> B, C;
  assemble(m, b, M, B);
  assemble(c, C);
  return std::sqrt(std::max(0.0, double(x.dot(M * x)) - 2 * double(x.dot(B.col(0))) + double(C.sum())));
}

TYPED_TEST(AssemblyErrorsReal, AgreesWithAssembledForms) {
  using T = TypeParam;
  // The formula loses about 1e-8 of the norm to the cancellation in double, so the errors are large: P1 for sin.
  const double tolerance = std::is_same_v<T, float> ? 2e-2 : 1e-6;
  Mesh<T, 2> mesh = triangle_grid<T>(3, 3, 2);
  bend(mesh);
  const FunctionSpace<T, 2> V(mesh, Family::Lagrange, 1);
  const auto u = [](PointsIn<T, 2> p, MatrixOut<T> v) {
    v.row(0) = p.row(0).array().sin() * p.row(1).array().cos();
  };
  const auto grad_u = [](PointsIn<T, 2> p, MatrixOut<T> v) {
    v.row(0) = p.row(0).array().cos() * p.row(1).array().cos();
    v.row(1) = -p.row(0).array().sin() * p.row(1).array().sin();
  };
  const auto u2 = [&u](PointsIn<T, 2> p, MatrixOut<T> v) {
    Matrix<T> values(1, p.cols());
    u(p, values);
    v.row(0) = values.colwise().squaredNorm();
  };
  const auto grad2 = [&grad_u](PointsIn<T, 2> p, MatrixOut<T> v) {
    Matrix<T> values(2, p.cols());
    grad_u(p, values);
    v.row(0) = values.colwise().squaredNorm();
  };
  const Vector<T> x = interpolate(V, u);
  const double l2 = double(error_norm(V, x, Operator::value, mesh, u, 6));
  const double h1 = double(error_norm(V, x, Operator::grad, mesh, grad_u, 6));
  EXPECT_GT(l2, 1e-3);
  EXPECT_NEAR(l2, forms_error(V, x, Operator::value, mesh, u, u2, 6), tolerance * l2);
  EXPECT_NEAR(h1, forms_error(V, x, Operator::grad, mesh, grad_u, grad2, 6), tolerance * h1);
}

// --- products, blocks, colours ---

TYPED_TEST(AssemblyErrors, ProductsInBothNumberingsAndBlocksOfX) {
  using S = TypeParam;
  using T = Real<S>;
  constexpr int D = 2;
  const double tolerance = matrix_tolerance<S>();
  Mesh<T, 2> mesh = triangle_grid<T>(2, 2, 2);
  bend(mesh);
  const FunctionSpace<T, 2> p2(mesh, Family::Lagrange, 2);
  const FunctionSpace<T, 2> p1(mesh, Family::Lagrange, 1);
  const ProductSpace<T, 2> by_component({{&p2, 2}, {&p1, 1}});
  const ProductSpace<T, 2> by_node({{&p2, 2}, {&p1, 1}}, Numbering::by_node);
  // One function: copies a0 and a1 of the velocity, b of the pressure.
  const Index n = p2.num_dofs();
  const Vector<S> a0 = coefficients<S>(n, 1);
  const Vector<S> a1 = coefficients<S>(n, 2);
  const Vector<S> b = coefficients<S>(p1.num_dofs(), 3);
  Vector<S> xc(by_component.num_dofs()), xn(by_node.num_dofs());
  for (Index j = 0; j < n; ++j) {
    xc(by_component.dof(0, 0, j)) = a0(j);
    xc(by_component.dof(0, 1, j)) = a1(j);
    xn(by_node.dof(0, 0, j)) = a0(j);
    xn(by_node.dof(0, 1, j)) = a1(j);
  }
  for (Index j = 0; j < p1.num_dofs(); ++j) {
    xc(by_component.dof(1, 0, j)) = b(j);
    xn(by_node.dof(1, 0, j)) = b(j);
  }
  const PointMaterial<S, D> velocity = varying_matrix<S, D>(2, 1, 1);
  const PointMaterial<S, D> component0 = [velocity](const Eigen::Matrix<T, D, 1>& p) {
    return Matrix<S>(velocity(p).topRows(1));
  };
  const PointMaterial<S, D> component1 = [velocity](const Eigen::Matrix<T, D, 1>& p) {
    return Matrix<S>(velocity(p).bottomRows(1));
  };
  const auto f = material_rows<S, D>(velocity);
  const double ec = double(error_norm(by_component, xc, 0, Operator::value, mesh, f, 6));
  const double en = double(error_norm(by_node, xn, 0, Operator::value, mesh, f, 6));
  const double e0 = double(error_norm(p2, a0, Operator::value, mesh, material_rows<S, D>(component0), 6));
  const double e1 = double(error_norm(p2, a1, Operator::value, mesh, material_rows<S, D>(component1), 6));
  EXPECT_GT(ec, 0.1);
  EXPECT_NEAR(ec, en, tolerance * ec);
  EXPECT_NEAR(ec, std::hypot(e0, e1), tolerance * ec);
  const auto g = material_rows<S, D>(varying_matrix<S, D>(2, 1, 4));
  const double pressure = double(error_norm(p1, b, Operator::grad, mesh, g, 6));
  EXPECT_NEAR(double(error_norm(by_node, xn, 1, Operator::grad, mesh, g, 6)), pressure, tolerance * pressure);
  EXPECT_NEAR(double(error_norm(by_component, xc, 1, Operator::grad, mesh, g, 6)), pressure, tolerance * pressure);

  // The members of a system read through blocks of one vector, without copy: the same bits.
  Vector<S> stacked(b.size() + a0.size());
  stacked << b, a0;
  EXPECT_EQ(error_norm(p1, stacked.head(b.size()), Operator::grad, mesh, g, 6),
            error_norm(p1, b, Operator::grad, mesh, g, 6));
  EXPECT_EQ(error_norm(p2, stacked.segment(b.size(), a0.size()), Operator::value, mesh,
                       material_rows<S, D>(component0), 6),
            error_norm(p2, a0, Operator::value, mesh, material_rows<S, D>(component0), 6));
}

TYPED_TEST(AssemblyErrors, ColoursSelectTheCellsAndCellErrorsAddUpToTheNorm) {
  using S = TypeParam;
  using T = Real<S>;
  constexpr int D = 2;
  Mesh<T, 2> mesh = quad_grid<T>(3, 2, 2);
  bend(mesh);
  for (Index c = 0; c < mesh.num_cells(); ++c) mesh.colors()(c) = c % 2 == 0 ? 10 : 11;
  const FunctionSpace<T, 2> V(mesh, Family::Lagrange, 2);
  const Vector<S> x = coefficients<S>(V.num_dofs());
  const auto f = material_rows<S, D>(varying_matrix<S, D>(2, 1));
  Vector<T> all(mesh.num_cells()), even(mesh.num_cells()), none(mesh.num_cells());
  cell_errors(V, x, Operator::grad, mesh, f, 4, all);
  cell_errors(V, x, Operator::grad, mesh, f, 4, even, {10});
  cell_errors(V, x, Operator::grad, mesh, f, 4, none, {12});
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    EXPECT_GT(all(c), T(0));
    EXPECT_EQ(even(c), c % 2 == 0 ? all(c) : T(0));
    EXPECT_EQ(none(c), T(0));
  }
  // The sum of the squares in the order of the cells is the square of the norm, to the bit.
  T sum(0);
  for (Index c = 0; c < all.size(); ++c) sum += all(c);
  EXPECT_EQ(error_norm(V, x, Operator::grad, mesh, f, 4), std::sqrt(sum));
  const double whole = double(error_norm(V, x, Operator::grad, mesh, f, 4));
  const double ten = double(error_norm(V, x, Operator::grad, mesh, f, 4, {10}));
  const double eleven = double(error_norm(V, x, Operator::grad, mesh, f, 4, {11}));
  EXPECT_NEAR(std::hypot(ten, eleven), whole, matrix_tolerance<S>() * whole);
  EXPECT_EQ(error_norm(V, x, Operator::grad, mesh, f, 4, {12}), T(0));
  // A function of the cell receives the cell of the domain: 1 on the even cells, 2 on the odd ones.
  const auto by_cell = [](Index cell, PointsIn<T, D> p, MatrixOut<S> v) {
    v.setConstant(S(T(1 + cell % 2)));
    (void)p;
  };
  const Vector<S> zero = Vector<S>::Zero(V.num_dofs());
  Vector<T> areas(mesh.num_cells());
  cell_errors(V, zero, Operator::value, mesh, by_cell, 4, areas);
  Vector<T> measure(mesh.num_cells());
  cell_errors(V, zero, Operator::value, mesh, T(1), 4, measure);
  for (Index c = 0; c < mesh.num_cells(); ++c)
    EXPECT_NEAR(double(areas(c)), double(measure(c)) * (c % 2 == 0 ? 1.0 : 4.0), matrix_tolerance<S>());
}

// --- derived meshes ---

TYPED_TEST(AssemblyErrors, TraceAndSpaceOnTheBoundaryMesh) {
  using S = TypeParam;
  using T = Real<S>;
  constexpr int D = 2;
  const double tolerance = matrix_tolerance<S>();
  // The trace of the interpolant of u in P2 is the interpolant of u in P2 on the boundary mesh, so the two errors
  // agree for any datum, on the derived mesh and on the boundary mesh itself.
  Mesh<T, 2> mesh = shuffled(triangle_grid<T>(3, 2, 2));
  bend(mesh);
  int k = 0;
  for (Index f = 0; f < mesh.num_entities(1); ++f)
    if (mesh.entity_cells(1, f).size() == 1) mesh.colors(1)(f) = 1 + k++ % 2;
  const DerivedMesh<T, 1, 2> gamma = boundary(mesh);
  const FunctionSpace<T, 2> V(mesh, Family::Lagrange, 2);
  const FunctionSpace<T, 1, 2> M(gamma.mesh, Family::Lagrange, 2);
  const auto u = [](PointsIn<T, 2> p, MatrixOut<T> v) {
    v.row(0) = (p.row(0).array() * p.row(1).array()).sin() + p.row(0).array().square();
  };
  const Vector<S> x = interpolate(V, u).template cast<S>();
  const Vector<S> y = interpolate(M, u).template cast<S>();
  const auto f = material_rows<S, D>(varying_scalar<S, D>());
  const double trace = double(error_norm(V, x, Operator::value, gamma, f, 6));
  EXPECT_GT(trace, 0.1);
  EXPECT_NEAR(double(error_norm(M, y, Operator::value, gamma.mesh, f, 6)), trace, tolerance * trace);
  EXPECT_NEAR(double(error_norm(M, y, Operator::value, gamma, f, 6)), trace, tolerance * trace);
  const double side = double(error_norm(V, x, Operator::value, gamma, f, 6, {2}));
  EXPECT_NEAR(double(error_norm(M, y, Operator::value, gamma.mesh, f, 6, {2})), side, tolerance * side);
  EXPECT_LT(side, trace);
  // The gradient of M, on the boundary mesh and on the derived mesh.
  Vector<T> on_mesh(gamma.mesh.num_cells()), on_derived(gamma.mesh.num_cells());
  cell_errors(M, y, Operator::grad, gamma.mesh, Matrix<S>::Zero(2, 1), 6, on_mesh);
  cell_errors(M, y, Operator::grad, gamma, Matrix<S>::Zero(2, 1), 6, on_derived);
  EXPECT_LT(relative_difference(on_derived, on_mesh), tolerance);
}

TYPED_TEST(AssemblyErrorsReal, NormalAndTangentialComponentsOnTheBoundaryOfACube) {
  using T = TypeParam;
  const double tolerance = zero_tolerance<T>();
  // u = (x, 2y, -z) on the unit cube: u.n and the tangential part from the face of each point.
  const Mesh<T, 3> cube = shuffled(kuhn_cube<T>());
  const DerivedMesh<T, 2, 3> faces = boundary(cube);
  const FunctionSpace<T, 3> p1(cube, Family::Lagrange, 1);
  const ProductSpace<T, 3> field({{&p1, 3}});
  const auto u = [](PointsIn<T, 3> p, MatrixOut<T> v) {
    v.row(0) = p.row(0);
    v.row(1) = T(2) * p.row(1);
    v.row(2) = -p.row(2);
  };
  const auto normal = [](const auto& point) {
    Eigen::Matrix<T, 3, 1> n = Eigen::Matrix<T, 3, 1>::Zero();
    for (int d = 0; d < 3; ++d) {
      if (point(d) < T(1e-3)) n(d) = T(-1);
      if (point(d) > T(1 - 1e-3)) n(d) = T(1);
    }
    return n;
  };
  const auto normal_u = [&](PointsIn<T, 3> p, MatrixOut<T> v) {
    Matrix<T> values(3, p.cols());
    u(p, values);
    for (Index q = 0; q < p.cols(); ++q) v(0, q) = normal(p.col(q)).dot(values.col(q));
  };
  const auto tangential_u = [&](PointsIn<T, 3> p, MatrixOut<T> v) {
    Matrix<T> values(3, p.cols());
    u(p, values);
    for (Index q = 0; q < p.cols(); ++q) {
      const Eigen::Matrix<T, 3, 1> n = normal(p.col(q));
      v.col(q) = values.col(q) - n.dot(values.col(q)) * n;
    }
  };
  Vector<T> x = Vector<T>::Zero(field.num_dofs());
  interpolate(field, 0, u, x);
  const Vector<T> zero = Vector<T>::Zero(x.size());
  const double normal_norm = double(error_norm(field, zero, 0, Operator::normal_component, faces, normal_u, 4));
  const double tangential_norm =
      double(error_norm(field, zero, 0, Operator::tangential_component, faces, tangential_u, 4));
  EXPECT_GT(normal_norm, 1.0);
  EXPECT_GT(tangential_norm, 1.0);
  EXPECT_LT(double(error_norm(field, x, 0, Operator::normal_component, faces, normal_u, 4)), tolerance * normal_norm);
  EXPECT_LT(double(error_norm(field, x, 0, Operator::tangential_component, faces, tangential_u, 4)),
            tolerance * tangential_norm);
}

// --- complex coefficients and threads ---

TYPED_TEST(AssemblyErrorsComplex, ComplexErrorsFromTheirParts) {
  using S = TypeParam;
  using T = Real<S>;
  constexpr int D = 2;
  const double tolerance = matrix_tolerance<S>();
  // |e|^2 = |Re e|^2 + |Im e|^2: the complex error from the errors of the real and imaginary parts.
  Mesh<T, 2> mesh = mixed_mesh<T>(2);
  bend(mesh);
  const FunctionSpace<T, 2> V(mesh, Family::Lagrange, 2);
  const Vector<S> x = coefficients<S>(V.num_dofs());
  const Vector<T> re = x.real();
  const Vector<T> im = x.imag();
  const PointMaterial<S, D> g = varying_matrix<S, D>(2, 1, 2);
  const auto complex_grad = material_rows<S, D>(g);
  const auto real_grad = [g](PointsIn<T, D> p, MatrixOut<T> v) {
    for (Index q = 0; q < p.cols(); ++q) v.col(q) = g(p.col(q)).real();
  };
  const auto imag_grad = [g](PointsIn<T, D> p, MatrixOut<T> v) {
    for (Index q = 0; q < p.cols(); ++q) v.col(q) = g(p.col(q)).imag();
  };
  const double whole = double(error_norm(V, x, Operator::grad, mesh, complex_grad, 6));
  const double parts = std::hypot(double(error_norm(V, re, Operator::grad, mesh, real_grad, 6)),
                                  double(error_norm(V, im, Operator::grad, mesh, imag_grad, 6)));
  EXPECT_GT(whole, 0.1);
  EXPECT_NEAR(whole, parts, tolerance * whole);
  // A real datum for complex coefficients, and the column of a complex matrix read without copy.
  Matrix<S> X(V.num_dofs(), 2);
  X.col(0) = x;
  X.col(1).setZero();
  EXPECT_EQ(error_norm(V, X.col(0), Operator::value, mesh, T(1), 4), error_norm(V, x, Operator::value, mesh, S(1), 4));
  const double imaginary_unit = double(error_norm(V, X.col(1), Operator::value, mesh, S(0, 1), 4));
  const double one = double(error_norm(V, X.col(1), Operator::value, mesh, T(1), 4));
  EXPECT_NEAR(imaginary_unit, one, tolerance);
}

TYPED_TEST(AssemblyErrors, ThreadsGiveTheSameBits) {
  using S = TypeParam;
  using T = Real<S>;
  constexpr int D = 2;
  Mesh<T, 2> mesh = triangle_grid<T>(6, 6, 2);
  bend(mesh);
  const DerivedMesh<T, 1, 2> gamma = boundary(mesh);
  const FunctionSpace<T, 2> V(mesh, Family::Lagrange, 2);
  const ProductSpace<T, 2> field({{&V, 2}});
  const Vector<S> x = coefficients<S>(V.num_dofs());
  const Vector<S> y = coefficients<S>(field.num_dofs(), 1);
  const auto f = material_rows<S, D>(varying_matrix<S, D>(2, 1));
  const auto s = material_rows<S, D>(varying_matrix<S, D>(3, 1));
  Vector<T> one(mesh.num_cells()), boundary_one(gamma.mesh.num_cells()), strain_one(mesh.num_cells());
  cell_errors(V, x, Operator::grad, mesh, f, 6, one);
  cell_errors(V, x, Operator::normal_derivative, gamma, T(0.5), 6, boundary_one);
  cell_errors(field, y, 0, Operator::symmetric_gradient, mesh, s, 6, strain_one);
  for (const int threads : {2, 3, 7, 0, 100}) {
    AssemblyOptions options;
    options.threads = threads;
    Vector<T> many(mesh.num_cells()), boundary_many(gamma.mesh.num_cells()), strain_many(mesh.num_cells());
    cell_errors(V, x, Operator::grad, mesh, f, 6, many, {}, options);
    cell_errors(V, x, Operator::normal_derivative, gamma, T(0.5), 6, boundary_many, {}, options);
    cell_errors(field, y, 0, Operator::symmetric_gradient, mesh, s, 6, strain_many, {}, options);
    EXPECT_TRUE(many == one) << threads << " threads";
    EXPECT_TRUE(boundary_many == boundary_one) << threads << " threads";
    EXPECT_TRUE(strain_many == strain_one) << threads << " threads";
    EXPECT_EQ(error_norm(V, x, Operator::grad, mesh, f, 6, {}, options), error_norm(V, x, Operator::grad, mesh, f, 6));
  }
  // An exception thrown by the datum on a thread reaches the caller.
  const auto failing = [](Index cell, PointsIn<T, D>, MatrixOut<S>) {
    if (cell == 50) throw std::runtime_error("datum failed");
  };
  AssemblyOptions options;
  options.threads = 4;
  EXPECT_THROW(error_norm(V, x, Operator::value, mesh, failing, 4, {}, options), std::runtime_error);
}

// --- errors ---

TYPED_TEST(AssemblyErrorsReal, Errors) {
  using T = TypeParam;
  const Mesh<T, 2> mesh = triangle_grid<T>(2, 2, 1);
  const Mesh<T, 2> other = triangle_grid<T>(2, 2, 1);
  const DerivedMesh<T, 1, 2> gamma = boundary(mesh);
  const DerivedMesh<T, 1, 2> large = boundary(triangle_grid<T>(3, 3, 1));
  const FunctionSpace<T, 2> V(mesh, Family::Lagrange, 1);
  const ProductSpace<T, 2> product({{&V, 2}, {&V, 1}});
  const Vector<T> x = Vector<T>::Zero(V.num_dofs());
  const Vector<T> y = Vector<T>::Zero(product.num_dofs());
  Vector<T> squares(mesh.num_cells());
  std::string text = error_of([&] { error_norm(V, Vector<T>::Zero(3), Operator::value, mesh, T(0), 2); });
  EXPECT_TRUE(contains(text, "error_norm: x has 3 entries, and the space has 9 DOFs")) << text;
  text = error_of([&] { error_norm(V, Vector<T>::Zero(10), Operator::value, mesh, T(0), 2); });
  EXPECT_TRUE(contains(text, "error_norm: x has 10 entries, and the space has 9 DOFs")) << text;
  text = error_of([&] { error_norm(product, x, 0, Operator::value, mesh, T(0), 2); });
  EXPECT_TRUE(contains(text, "error_norm: x has 9 entries, and the product has 27 DOFs")) << text;
  text = error_of([&] { error_norm(product, y, 2, Operator::value, mesh, T(0), 2); });
  EXPECT_TRUE(contains(text, "error_norm: the field 2 is out of range (2 fields)")) << text;
  text = error_of([&] { error_norm(V, x, Operator::div, mesh, T(0), 2); });
  EXPECT_TRUE(contains(text, "error_norm: the operator div does not apply to field 0")) << text;
  text = error_of([&] { error_norm(V, x, Operator::normal_derivative, mesh, T(0), 2); });
  EXPECT_TRUE(contains(text, "lines in the plane or surfaces in space")) << text;
  text = error_of([&] { error_norm(V, x, Operator::value, other, T(0), 2); });
  EXPECT_TRUE(contains(text, "error_norm: the integration mesh is not the mesh of the space")) << text;
  text = error_of([&] { error_norm(V, x, Operator::value, large, T(0), 2); });
  EXPECT_TRUE(contains(text, "error_norm: the space is not on the integration mesh")) << text;
  text = error_of([&] { error_norm(V, x, Operator::grad, mesh, T(0), 2); });
  EXPECT_TRUE(contains(text, "error_norm: a number needs an operator of 1 component, and the operators have 2 "
                             "components"))
      << text;
  text = error_of([&] { error_norm(V, x, Operator::grad, mesh, Matrix<T>::Zero(3, 1), 2); });
  EXPECT_TRUE(contains(text, "error_norm: the matrix is 3 x 1, and the operators need 2 x 1")) << text;
  text = error_of([&] { error_norm(product, y, 0, Operator::value, mesh, T(0), 2); });
  EXPECT_TRUE(contains(text, "the operators have 2 components")) << text;
  text = error_of([&] { error_norm(V, x, Operator::value, mesh, T(0), -1); });
  EXPECT_TRUE(contains(text, "error_norm: the degree is negative (-1)")) << text;
  AssemblyOptions negative;
  negative.threads = -2;
  text = error_of([&] { error_norm(V, x, Operator::value, mesh, T(0), 2, {}, negative); });
  EXPECT_TRUE(contains(text, "error_norm: the number of threads is negative (-2)")) << text;
  Vector<T> short_squares(3);
  text = error_of([&] { cell_errors(V, x, Operator::value, mesh, T(0), 2, short_squares); });
  EXPECT_TRUE(contains(text, "cell_errors: squares has 3 entries, and the integration mesh has 8 cells")) << text;
  Vector<T> five(5);
  text = error_of([&] { cell_errors(V, x, Operator::value, gamma, T(0), 2, five); });
  EXPECT_TRUE(contains(text, "cell_errors: squares has 5 entries, and the integration mesh has 8 cells")) << text;
  Vector<T> nine(9);
  text = error_of([&] { cell_errors(V, x, Operator::value, mesh, T(0), 2, nine); });
  EXPECT_TRUE(contains(text, "cell_errors: squares has 9 entries, and the integration mesh has 8 cells")) << text;
  text = error_of([&] { cell_errors(product, y, 1, Operator::grad, mesh, T(0), 2, squares); });
  EXPECT_TRUE(contains(text, "cell_errors: a number needs an operator of 1 component")) << text;
  // Nothing is written when a check fails.
  squares.setConstant(T(7));
  error_of([&] { cell_errors(V, x, Operator::grad, mesh, T(0), 2, squares); });
  EXPECT_TRUE((squares.array() == T(7)).all());
}

}  // namespace
}  // namespace fe::test
