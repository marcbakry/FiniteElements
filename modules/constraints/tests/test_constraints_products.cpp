// Tests of the constraints on the fields of a product (module 4, project 5 phase 3): constrain_trace and
// constrain_periodic per copy and for all copies, in both numberings and inside a larger system, against the versions
// on a space, for real and complex scalars and for H(div) and H(curl) fields; the periodic condition that rotates a
// vector field (fields with u(R x) = R u(x), a sector against the whole disc, the centre and the axis, reflections,
// Floquet-Bloch factors); the errors.

#include <gtest/gtest.h>

#include <Eigen/Cholesky>

#include <algorithm>
#include <cmath>
#include <complex>
#include <map>
#include <string>
#include <vector>

#include "product_constraints_test_helpers.hpp"

namespace fe {
namespace {

using test::colour_box;
using test::contains;
using test::error_of;
using test::RealOf;
using test::WarningCapture;

template <class T>
class ConstraintsProducts : public ::testing::Test {};
TYPED_TEST_SUITE(ConstraintsProducts, test::Scalars);

template <class S>
class ConstraintsProductsComplex : public ::testing::Test {};
TYPED_TEST_SUITE(ConstraintsProductsComplex, test::ComplexScalars);

// --- the overloads against the versions on a space ---

/// Every overload on the fields of a P2 x 2 and P1 product, from unknown 3 of a larger system, against the versions on
/// a space with the first DOF of each copy in the numbering by component: the same calls, in the same order, give the
/// same constraints, up to the numbering of the product.
template <class S>
void check_overloads(Numbering numbering) {
  using T = RealOf<S>;
  const Mesh<T, 2> mesh = test::unit_square<T>(3, 2);
  const FunctionSpace<T, 2> p2(mesh, Family::Lagrange, 2), p1(mesh, Family::Lagrange, 1);
  const ProductSpace<T, 2> product({{&p2, 2}, {&p1, 1}}, numbering);
  const ProductSpace<T, 2> by_component({{&p2, 2}, {&p1, 1}});
  const Index first = 3, n = first + product.num_dofs() + 2;
  const S i = test::unit<S>();
  S factor = S(-1);
  if constexpr (test::is_complex<S>) factor = std::polar(T(1), T(0.7));
  // A vector datum (2 rows) and a scalar one.
  const auto f = [i](PointsIn<T, 2> x, MatrixOut<S> g) {
    for (Eigen::Index q = 0; q < x.cols(); ++q) {
      g(0, q) = S(1 + x(0, q)) + i * S(x(1, q) * x(1, q));
      g(1, q) = S(x(0, q) * x(1, q)) - i * S(2);
    }
  };
  const auto row = [&f](int r) {
    return [&f, r](PointsIn<T, 2> x, MatrixOut<S> g) {
      Matrix<S> both(2, x.cols());
      f(x, MatrixOut<S>(both));
      g = both.row(r);
    };
  };
  const auto h = [i](PointsIn<T, 2> x, MatrixOut<S> g) {
    for (Eigen::Index q = 0; q < x.cols(); ++q) g(0, q) = S(2 - x(1, q)) + i * S(x(0, q));
  };

  AffineConstraints<S> a(n);
  constrain_trace(a, product, 0, all_copies, f, {1}, first);
  constrain_trace(a, product, 0, 1, h, {3}, first);
  constrain_trace(a, product, 1, 0, {4}, first);
  constrain_periodic(a, product, 0, 0, {4}, {3}, test::shift(T(0), T(-1)), factor, first);
  constrain_periodic(a, product, 0, all_copies, {2}, {1}, test::shift(T(-1), T(0)), S(1), first);
  constrain_periodic(a, product, 1, 0, {1}, {2}, test::shift(T(1), T(0)), factor, first);
  a.close();

  AffineConstraints<S> b(n);
  const auto start = [&](int field, int copy) { return first + by_component.dof(field, copy, 0); };
  constrain_trace(b, p2, row(0), {1}, start(0, 0));
  constrain_trace(b, p2, row(1), {1}, start(0, 1));
  constrain_trace(b, p2, h, {3}, start(0, 1));
  constrain_trace(b, p1, {4}, start(1, 0));
  constrain_periodic(b, p2, {4}, {3}, test::shift(T(0), T(-1)), factor, start(0, 0));
  constrain_periodic(b, p2, {2}, {1}, test::shift(T(-1), T(0)), S(1), start(0, 0));
  constrain_periodic(b, p2, {2}, {1}, test::shift(T(-1), T(0)), S(1), start(0, 1));
  constrain_periodic(b, p1, {1}, {2}, test::shift(T(1), T(0)), factor, start(1, 0));
  b.close();

  EXPECT_GT(a.num_constrained(), 0);
  EXPECT_EQ(a.num_constrained(), b.num_constrained());
  for (Index k = 0; k < first; ++k) EXPECT_FALSE(a.is_constrained(k));
  for (Index k = first + product.num_dofs(); k < n; ++k) EXPECT_FALSE(a.is_constrained(k));
  test::expect_same_constraints(a, b, test::positions(by_component, product, first, n), test::tolerance<T>(100));
}

TYPED_TEST(ConstraintsProducts, OverloadsMatchTheSpaceFunctions) {
  check_overloads<TypeParam>(Numbering::by_component);
  check_overloads<TypeParam>(Numbering::by_node);
}

TYPED_TEST(ConstraintsProductsComplex, OverloadsMatchTheSpaceFunctions) {
  check_overloads<TypeParam>(Numbering::by_component);
  check_overloads<TypeParam>(Numbering::by_node);
}

/// With all_copies, the datum of an H(div) field has one row per copy (the flux), that of an H(curl) field value_size
/// rows per copy.
TYPED_TEST(ConstraintsProducts, HdivAndHcurlFieldsTakeTheirRows) {
  using T = TypeParam;
  const Mesh<T, 2> mesh = test::unit_square<T>(2, 1, true);
  const FunctionSpace<T, 2> rt(mesh, Family::RT, 1), nedelec(mesh, Family::N1, 1);
  const auto f = [](PointsIn<T, 2> x, MatrixOut<T> g) {
    for (Eigen::Index q = 0; q < x.cols(); ++q)
      for (Eigen::Index r = 0; r < g.rows(); ++r) g(r, q) = T(r + 1) + x(0, q) * x(1, q) - T(r) * x(1, q);
  };
  const auto rows = [&f](int begin, int count, int total) {
    return [&f, begin, count, total](PointsIn<T, 2> x, MatrixOut<T> g) {
      Matrix<T> all(total, x.cols());
      f(x, MatrixOut<T>(all));
      g = all.middleRows(begin, count);
    };
  };
  for (const Numbering numbering : {Numbering::by_component, Numbering::by_node}) {
    const ProductSpace<T, 2> product({{&rt, 2}, {&nedelec, 2}}, numbering);
    const ProductSpace<T, 2> by_component({{&rt, 2}, {&nedelec, 2}});
    const Index first = 1, n = first + product.num_dofs();
    AffineConstraints<T> a(n);
    constrain_trace(a, product, 0, all_copies, f, {1, 3}, first);  // 2 rows: the flux of each copy
    constrain_trace(a, product, 1, all_copies, f, {2, 3}, first);  // 4 rows: 2 per copy
    constrain_trace(a, product, 1, 0, f, {4}, first);              // 2 rows: copy 0 only
    a.close();
    AffineConstraints<T> b(n);
    const auto start = [&](int field, int copy) { return first + by_component.dof(field, copy, 0); };
    constrain_trace(b, rt, rows(0, 1, 2), {1, 3}, start(0, 0));
    constrain_trace(b, rt, rows(1, 1, 2), {1, 3}, start(0, 1));
    constrain_trace(b, nedelec, rows(0, 2, 4), {2, 3}, start(1, 0));
    constrain_trace(b, nedelec, rows(2, 2, 4), {2, 3}, start(1, 1));
    constrain_trace(b, nedelec, rows(0, 2, 2), {4}, start(1, 0));
    b.close();
    EXPECT_GT(a.num_constrained(), 0);
    test::expect_same_constraints(a, b, test::positions(by_component, product, first, n), test::tolerance<T>(100));
  }
}

TYPED_TEST(ConstraintsProducts, OverloadErrorsAndWarnings) {
  using T = TypeParam;
  const Mesh<T, 2> mesh = test::unit_square<T>(2, 1);
  const FunctionSpace<T, 2> p1(mesh, Family::Lagrange, 1), dg(mesh, Family::DG, 1), rt(mesh, Family::RT, 1);
  const ProductSpace<T, 2> product({{&p1, 2}, {&dg, 1}, {&rt, 1}});
  AffineConstraints<T> constraints(product.num_dofs() + 1);
  const auto zero = [](PointsIn<T, 2>, MatrixOut<T> g) { g.setZero(); };
  const auto none = test::shift(T(1), T(0));

  EXPECT_EQ(error_of([&] { constrain_trace(constraints, product, 3, 0, {1}); }),
            "fe: constrain_trace: field 3 out of range (3 fields)");
  EXPECT_EQ(error_of([&] { constrain_trace(constraints, product, -1, 0, zero, {1}); }),
            "fe: constrain_trace: field -1 out of range (3 fields)");
  EXPECT_EQ(error_of([&] { constrain_trace(constraints, product, 0, 2, {1}); }),
            "fe: constrain_trace: copy 2 of field 0 out of range (2 copies; all_copies for every copy)");
  EXPECT_EQ(error_of([&] { constrain_trace(constraints, product, 2, -2, {1}); }),
            "fe: constrain_trace: copy -2 of field 2 out of range (1 copy; all_copies for every copy)");
  EXPECT_TRUE(contains(error_of([&] { constrain_trace(constraints, product, 1, 0, {1}); }), "DG has no trace"));
  EXPECT_EQ(error_of([&] { constrain_trace(constraints, product, 0, 0, {1}, 2); }),
            "fe: constrain_trace: the " + std::to_string(product.num_dofs()) +
                " DOFs of the product from unknown 2 do not fit in the " + std::to_string(product.num_dofs() + 1) +
                " unknowns of the constraints");
  EXPECT_TRUE(contains(error_of([&] { constrain_trace(constraints, product, 0, 0, {1}, -1); }), "do not fit"));
  EXPECT_EQ(error_of([&] { constrain_periodic(constraints, product, 0, 2, {1}, {2}, none); }),
            "fe: constrain_periodic: copy 2 of field 0 out of range (2 copies; all_copies for every copy)");
  EXPECT_TRUE(contains(error_of([&] { constrain_periodic(constraints, product, 2, 0, {1}, {2}, none); }),
                       "is not a scalar point family"));
  EXPECT_TRUE(contains(error_of([&] { constrain_periodic(constraints, product, 0, 0, {1}, {2}, none, T(1), 2); }),
                       "do not fit"));
  EXPECT_EQ(constraints.num_constrained(), 0);

  WarningCapture warnings;
  constrain_trace(constraints, product, 0, all_copies, {1, 9});
  ASSERT_EQ(warnings.messages.size(), 1u);
  EXPECT_EQ(warnings.messages[0], "constrain_trace: no facet has the colour 9");
  EXPECT_EQ(constraints.num_constrained(), 2 * static_cast<Index>(p1.boundary_dofs({1}).size()));
}

// --- periodic conditions that rotate a vector field ---

/// z^m, in the type of z (std::pow promotes std::complex<float> to std::complex<double>).
template <class Z>
Z power(Z z, int m) {
  Z result(1);
  for (int k = 0; k < m; ++k) result *= z;
  return result;
}

/// The DOF of a space whose point is x.
template <class T, int Dim, int SpaceDim, class P>
Index point_dof(const FunctionSpace<T, Dim, SpaceDim>& space, const P& x) {
  const PointMatrix<T, SpaceDim> points = space.dof_points();
  for (Index j = 0; j < space.num_dofs(); ++j)
    if ((points.col(j) - x).norm() < T(1e-5)) return j;
  ADD_FAILURE() << "no DOF at the point";
  return 0;
}

/// Interpolates the vector field u (2 or 3 rows, a function of the point) into field 0 of a product at unknown first
/// of a vector of n unknowns, the other unknowns zero: the values at the points of the DOFs (Lagrange).
template <class S, class T, int Dim, int SpaceDim, class U>
Vector<S> sample(const ProductSpace<T, Dim, SpaceDim>& product, Index first, Index n, const U& u) {
  Vector<S> x = Vector<S>::Zero(n);
  const FunctionSpace<T, Dim, SpaceDim>& space = product.space(0);
  const PointMatrix<T, SpaceDim> points = space.dof_points();
  for (Index j = 0; j < space.num_dofs(); ++j) {
    const Eigen::Matrix<S, SpaceDim, 1> value = u(Eigen::Matrix<T, SpaceDim, 1>(points.col(j)));
    for (int c = 0; c < SpaceDim; ++c) x(first + product.dof(0, c, j)) = value(c);
  }
  return x;
}

/// The quarter [0, 1]^2 of a square turned by a quarter turn about its corner: side y = 0 (colour 3) goes to side
/// x = 0 (colour 1). Fields with u(R x) = R u(x) satisfy the constraints exactly, the others do not, and the centre is
/// fixed to zero.
TYPED_TEST(ConstraintsProducts, QuarterTurnKeepsEquivariantFields) {
  using T = TypeParam;
  using Point = Eigen::Matrix<T, 2, 1>;
  const Mesh<T, 2> mesh = test::unit_square<T>(3, 2);
  const FunctionSpace<T, 2> q2(mesh, Family::Lagrange, 2), q1(mesh, Family::Lagrange, 1);
  const Matrix<T> R = test::rotation_2d<T>(test::pi / 2);
  for (const Numbering numbering : {Numbering::by_component, Numbering::by_node}) {
    const ProductSpace<T, 2> product({{&q2, 2}, {&q1, 1}}, numbering);
    const Index first = 2, n = first + product.num_dofs() + 1;
    AffineConstraints<T> constraints(n);
    constrain_periodic(constraints, product, 0, {3}, {1}, test::linear_map<T, 2>(R), R, T(1), first);
    constraints.close();
    const std::vector<Index> side = q2.boundary_dofs({3});
    EXPECT_EQ(constraints.num_constrained(), 2 * static_cast<Index>(side.size()));
    for (const Index j : q2.boundary_dofs({1}))
      if (std::find(side.begin(), side.end(), j) == side.end())
        for (int c = 0; c < 2; ++c) EXPECT_FALSE(constraints.is_constrained(first + product.dof(0, c, j)));

    const T tol = test::tolerance<T>(100);
    const auto check = [&](auto u, bool equivariant, const char* name) {
      const T error = test::violation(constraints, sample<T>(product, first, n, u));
      if (equivariant)
        EXPECT_LE(error, tol) << name;
      else
        EXPECT_GT(error, T(0.01)) << name;
    };
    check([](const Point& x) { return Point(-x(1), x(0)); }, true, "rigid rotation");
    check([](const Point& x) { return Point(x(0), x(1)) * (1 + x.squaredNorm()); }, true, "radial");
    check([](const Point& x) {  // conj(z)^3, which turns with a quarter turn
      return Point(x(0) * x(0) * x(0) - 3 * x(0) * x(1) * x(1), x(1) * x(1) * x(1) - 3 * x(0) * x(0) * x(1));
    }, true, "conj(z)^3");
    check([](const Point&) { return Point(1, 0); }, false, "a constant");
    check([](const Point& x) { return Point(x(0), 0); }, false, "(x, 0)");

    // The centre is its own image: I - R^T is invertible there, so u = 0.
    const std::map<Index, T> values = test::constrained_values(constraints);
    for (Index j = 0; j < q2.num_dofs(); ++j)
      if (q2.dof_points().col(j).norm() == T(0))
        for (int c = 0; c < 2; ++c) {
          const auto at = values.find(first + product.dof(0, c, j));
          ASSERT_NE(at, values.end());
          EXPECT_EQ(at->second, T(0));
        }
  }
}

/// The vector Laplace problem -laplacian(u) = f with u = 0 on the circle, f with u(R x) = R u(x) for the rotation R by
/// pi / 4: on one sector with a rotating periodic condition, and on the whole disc. The disc is made of eight copies of
/// the mesh of the sector, so both discrete solutions agree at the DOFs of the sector.
TYPED_TEST(ConstraintsProducts, SectorMatchesTheWholeDisc) {
  using T = TypeParam;
  const auto load = [](T x, T y) {  // z + i z + conj(z)^7, as a vector: it turns with the rotation by pi / 4
    const std::complex<T> z(x, y), w = z + std::complex<T>(0, 1) * z + power(std::conj(z), 7);
    return Eigen::Matrix<T, 2, 1>(w.real(), w.imag());
  };
  // The stiffness matrix and the load of the vector Laplace problem on field 0 of a product.
  const auto solve = [&load](const ProductSpace<T, 2>& product, const AffineConstraints<T>& constraints) {
    const FunctionSpace<T, 2>& space = product.space(0);
    Matrix<T> A = Matrix<T>::Zero(product.num_dofs(), product.num_dofs());
    Vector<T> b = Vector<T>::Zero(product.num_dofs());
    CellValues<T, 2> values(space);
    for (Index c = 0; c < space.mesh().num_cells(); ++c) {
      values.reinit(c, quadrature<T, 2>(Shape::triangle, 8));
      const Span<Index> dofs = values.dofs();
      const auto bf = values.bf();
      const auto grad = values.grad_bf();
      for (int q = 0; q < values.num_points(); ++q) {
        const T w = values.weights()(q);
        const Eigen::Matrix<T, 2, 1> f = load(values.points()(0, q), values.points()(1, q));
        for (int k = 0; k < 2; ++k)
          for (int i = 0; i < values.size(); ++i) {
            const Index row = product.dof(0, k, dofs[i]);
            b(row) += w * f(k) * bf[q](i, 0);
            for (int j = 0; j < values.size(); ++j)
              A(row, product.dof(0, k, dofs[j])) += w * grad[q].row(i).dot(grad[q].row(j));
          }
      }
    }
    const Matrix<T> reduced = reduce(constraints, A);
    const Matrix<T> rhs = reduce_rhs(constraints, A, b);
    return Vector<T>(expand(constraints, Matrix<T>(reduced.ldlt().solve(rhs))).col(0));
  };

  const Matrix<T> R = test::rotation_2d<T>(test::pi / 4);
  const Mesh<T, 2> sector = test::fan<T>(3, 1), disc = test::fan<T>(3, 8);
  const FunctionSpace<T, 2> s2(sector, Family::Lagrange, 2), d2(disc, Family::Lagrange, 2);
  const ProductSpace<T, 2> on_sector({{&s2, 2}}, Numbering::by_node), on_disc({{&d2, 2}});
  AffineConstraints<T> periodic(on_sector.num_dofs()), clamped(on_disc.num_dofs());
  constrain_trace(periodic, on_sector, 0, all_copies, {3});
  constrain_periodic(periodic, on_sector, 0, {1}, {2}, test::linear_map<T, 2>(R), R);
  periodic.close();
  constrain_trace(clamped, on_disc, 0, all_copies, {3});
  clamped.close();
  const Vector<T> u = solve(on_sector, periodic), v = solve(on_disc, clamped);

  // The DOFs of the sector among those of the disc, by their points.
  const PointMatrix<T, 2> sector_points = s2.dof_points(), disc_points = d2.dof_points();
  const T scale = v.cwiseAbs().maxCoeff();
  ASSERT_GT(scale, T(0.01));
  T error = 0;
  int matched = 0;
  for (Index j = 0; j < s2.num_dofs(); ++j)
    for (Index k = 0; k < d2.num_dofs(); ++k)
      if ((sector_points.col(j) - disc_points.col(k)).norm() < T(1e-4)) {
        ++matched;
        for (int c = 0; c < 2; ++c)
          error = std::max(error, T(std::abs(u(on_sector.dof(0, c, j)) - v(on_disc.dof(0, c, k)))));
      }
  EXPECT_EQ(matched, s2.num_dofs());
  const T bound = std::is_same_v<T, float> ? T(1e-4) : T(1e-10);
  EXPECT_LE(error / scale, bound);
  // At the centre, the sector solution vanishes.
  const Index centre = point_dof(s2, Eigen::Matrix<T, 2, 1>::Zero());
  EXPECT_EQ(std::abs(u(on_sector.dof(0, 0, centre))) + std::abs(u(on_sector.dof(0, 1, centre))), T(0));
}

/// A quarter of a cube turned by a quarter turn about the z axis: the DOFs on the axis are their own images, with
/// u_x = u_y = 0 and u_z free.
TYPED_TEST(ConstraintsProducts, AxisKeepsItsComponentAlongTheAxis) {
  using T = TypeParam;
  using Point = Eigen::Matrix<T, 3, 1>;
  Mesh<T, 3> mesh = test::hex_grid<T>(2);
  mesh.nodes() /= T(2);
  colour_box<T>(mesh, {T(1), T(1), T(1)});
  const FunctionSpace<T, 3> q2(mesh, Family::Lagrange, 2);
  const ProductSpace<T, 3> product({{&q2, 3}}, Numbering::by_node);
  Matrix<T> R = Matrix<T>::Zero(3, 3);
  R(0, 1) = T(-1);
  R(1, 0) = T(1);
  R(2, 2) = T(1);
  AffineConstraints<T> constraints(product.num_dofs());
  constrain_periodic(constraints, product, 0, {3}, {1}, test::linear_map<T, 3>(R), R);
  constraints.close();

  const PointMatrix<T, 3> points = q2.dof_points();
  int on_axis = 0;
  for (const Index j : q2.boundary_dofs({3})) {
    const bool axis = std::abs(points(0, j)) < T(1e-6) && std::abs(points(1, j)) < T(1e-6);
    on_axis += axis;
    EXPECT_TRUE(constraints.is_constrained(product.dof(0, 0, j)));
    EXPECT_TRUE(constraints.is_constrained(product.dof(0, 1, j)));
    EXPECT_EQ(constraints.is_constrained(product.dof(0, 2, j)), !axis);
  }
  EXPECT_EQ(on_axis, 5);  // z = 0, 1/4, ..., 1
  const T tol = test::tolerance<T>(100);
  const Vector<T> values = expand(constraints, test::random_matrix<T>(Index(constraints.free_dofs().size()), 1, 5));
  for (const Index j : q2.boundary_dofs({3}))
    if (std::abs(points(0, j)) < T(1e-6) && std::abs(points(1, j)) < T(1e-6)) {
      EXPECT_LE(std::abs(values(product.dof(0, 0, j))) + std::abs(values(product.dof(0, 1, j))), tol);
      EXPECT_GT(std::abs(values(product.dof(0, 2, j))), T(0));
    }
  const auto u = [](const Point& x) { return Point(x(0) - x(1), x(1) + x(0), 1 + x(2)); };
  EXPECT_LE(test::violation(constraints, sample<T>(product, 0, product.num_dofs(), u)), tol);
}

/// A reflection: across the line y = 0 onto itself, a symmetry (u_y = 0) or with factor -1 an antisymmetry (u_x = 0);
/// across the diagonal, from side y = 0 to side x = 0, where the corner keeps u_x = u_y.
TYPED_TEST(ConstraintsProducts, ReflectionsGiveSymmetryConditions) {
  using T = TypeParam;
  using Point = Eigen::Matrix<T, 2, 1>;
  const Mesh<T, 2> mesh = test::unit_square<T>(2, 2);
  const FunctionSpace<T, 2> q2(mesh, Family::Lagrange, 2);
  const ProductSpace<T, 2> product({{&q2, 2}});
  const std::vector<Index> side = q2.boundary_dofs({3});
  Matrix<T> mirror = Matrix<T>::Identity(2, 2);
  mirror(1, 1) = T(-1);
  for (const T factor : {T(1), T(-1)}) {
    AffineConstraints<T> constraints(product.num_dofs());
    constrain_periodic(constraints, product, 0, {3}, {3}, test::linear_map<T, 2>(mirror), mirror, factor);
    constraints.close();
    EXPECT_EQ(constraints.num_constrained(), static_cast<Index>(side.size()));
    const std::map<Index, T> values = test::constrained_values(constraints);
    const int fixed = factor == T(1) ? 1 : 0;
    for (const Index j : side) {
      EXPECT_FALSE(constraints.is_constrained(product.dof(0, 1 - fixed, j)));
      const auto at = values.find(product.dof(0, fixed, j));
      ASSERT_NE(at, values.end());
      EXPECT_EQ(at->second, T(0));
    }
  }

  Matrix<T> diagonal(2, 2);
  diagonal << T(0), T(1), T(1), T(0);
  AffineConstraints<T> constraints(product.num_dofs());
  constrain_periodic(constraints, product, 0, {3}, {1}, test::linear_map<T, 2>(diagonal), diagonal);
  constraints.close();
  // Two copies per DOF of the side, but one at the corner, its own image.
  EXPECT_EQ(constraints.num_constrained(), 2 * static_cast<Index>(side.size()) - 1);
  const T tol = test::tolerance<T>(100);
  const Index corner = point_dof(q2, Eigen::Matrix<T, 2, 1>::Zero());
  const Vector<T> values = expand(constraints, test::random_matrix<T>(Index(constraints.free_dofs().size()), 1, 2));
  EXPECT_LE(std::abs(values(product.dof(0, 0, corner)) - values(product.dof(0, 1, corner))), tol);
  EXPECT_GT(std::abs(values(product.dof(0, 0, corner))), T(0));
  EXPECT_LE(test::violation(constraints, sample<T>(product, 0, product.num_dofs(),
                                                   [](const Point& x) { return Point(x(1), x(0)); })),
            tol);
  EXPECT_GT(test::violation(constraints, sample<T>(product, 0, product.num_dofs(),
                                                   [](const Point& x) { return Point(-x(1), x(0)); })),
            T(0.01));
}

/// With R the identity, the rotating condition is the per-copy condition on every copy.
TYPED_TEST(ConstraintsProducts, IdentityRotationIsThePerCopyCondition) {
  using T = TypeParam;
  const Mesh<T, 2> mesh = test::unit_square<T>(3, 2);
  const FunctionSpace<T, 2> q2(mesh, Family::Lagrange, 2);
  const ProductSpace<T, 2> product({{&q2, 2}}, Numbering::by_node);
  const Matrix<T> identity = Matrix<T>::Identity(2, 2);
  AffineConstraints<T> a(product.num_dofs() + 2), b(product.num_dofs() + 2);
  constrain_periodic(a, product, 0, {2}, {1}, test::shift(T(-1), T(0)), identity, T(-1), 2);
  constrain_periodic(b, product, 0, all_copies, {2}, {1}, test::shift(T(-1), T(0)), T(-1), 2);
  a.close();
  b.close();
  std::vector<Index> same(static_cast<std::size_t>(a.num_dofs()));
  for (std::size_t i = 0; i < same.size(); ++i) same[i] = static_cast<Index>(i);
  test::expect_same_constraints(a, b, same, test::tolerance<T>(10));
}

TYPED_TEST(ConstraintsProducts, RotationErrors) {
  using T = TypeParam;
  const Mesh<T, 2> mesh = test::unit_square<T>(2, 1);
  const FunctionSpace<T, 2> p1(mesh, Family::Lagrange, 1), rt(mesh, Family::RT, 1);
  const ProductSpace<T, 2> product({{&p1, 2}, {&p1, 1}, {&rt, 2}, {&p1, 3}});
  const Matrix<T> R = test::rotation_2d<T>(test::pi / 2);
  const auto turn = test::linear_map<T, 2>(R);
  AffineConstraints<T> constraints(product.num_dofs());
  EXPECT_EQ(error_of([&] { constrain_periodic(constraints, product, 1, {3}, {1}, turn, R); }),
            "fe: constrain_periodic: field 1 is Lagrange with 1 copy, not a vector field (Lagrange or Serendipity "
            "with 2 copies)");
  EXPECT_TRUE(contains(error_of([&] { constrain_periodic(constraints, product, 2, {3}, {1}, turn, R); }),
                       "field 2 is RT with 2 copies, not a vector field"));
  EXPECT_TRUE(contains(error_of([&] { constrain_periodic(constraints, product, 3, {3}, {1}, turn, R); }),
                       "with 3 copies, not a vector field"));
  EXPECT_EQ(error_of([&] { constrain_periodic(constraints, product, 4, {3}, {1}, turn, R); }),
            "fe: constrain_periodic: field 4 out of range (4 fields)");
  EXPECT_EQ(error_of([&] { constrain_periodic(constraints, product, 0, {3}, {1}, turn, Matrix<T>::Identity(3, 3)); }),
            "fe: constrain_periodic: the rotation is 3 x 3; a 2 x 2 matrix is expected");
  Matrix<T> shear = Matrix<T>::Identity(2, 2);
  shear(0, 1) = T(0.1);
  EXPECT_TRUE(contains(error_of([&] { constrain_periodic(constraints, product, 0, {3}, {1}, turn, shear); }),
                       "the rotation is not orthogonal: the largest entry of R^T R - I is 0.1"));
  EXPECT_TRUE(contains(error_of([&] { constrain_periodic(constraints, product, 0, {3}, {1}, turn, R, T(1), 1); }),
                       "do not fit"));
  // A transform that does not match the rotation leaves DOFs without a partner.
  EXPECT_TRUE(contains(
      error_of([&] { constrain_periodic(constraints, product, 0, {3}, {1}, test::shift(T(0), T(1)), R); }),
      "has no partner"));
  EXPECT_EQ(constraints.num_constrained(), 0);
}

// --- Floquet-Bloch factors ---

/// One sector of the disc and the factor exp(i m alpha): the field conj(z)^m v, v = (x, y) + (-y, x), satisfies
/// u(R x) = exp(-i m alpha) R u(x) and so the constraints u_j = factor R^T u_k. At the centre, I - factor R^T is
/// singular for m = 1, which leaves free the constant field (1, -i) (an eigenvector of R), and invertible for m = 2.
TYPED_TEST(ConstraintsProductsComplex, FloquetBlochFactor) {
  using S = TypeParam;
  using T = RealOf<S>;
  using Point = Eigen::Matrix<T, 2, 1>;
  using Value = Eigen::Matrix<S, 2, 1>;
  const T alpha = T(test::pi / 4);
  const Matrix<T> R = test::rotation_2d<T>(test::pi / 4);
  const Mesh<T, 2> sector = test::fan<T>(2, 1);
  const FunctionSpace<T, 2> s2(sector, Family::Lagrange, 2);
  const ProductSpace<T, 2> product({{&s2, 2}}, Numbering::by_node);
  const Index n = product.num_dofs();
  const T tol = test::tolerance<T>(100);
  for (const int m : {1, 2, 3}) {
    const S factor = std::polar(T(1), m * alpha);
    AffineConstraints<S> constraints(n);
    constrain_periodic(constraints, product, 0, {1}, {2}, test::linear_map<T, 2>(R), R, factor);
    constraints.close();
    const auto mode = [m](const Point& x) {
      const S s = power(std::conj(S(x(0), x(1))), m);
      return Value(s * S(x(0) - x(1)), s * S(x(1) + x(0)));
    };
    EXPECT_LE(test::violation(constraints, sample<S>(product, 0, n, mode)), tol) << "m = " << m;
    // The opposite factor is another mode.
    AffineConstraints<S> other(n);
    constrain_periodic(other, product, 0, {1}, {2}, test::linear_map<T, 2>(R), R, std::conj(factor));
    other.close();
    EXPECT_GT(test::violation(other, sample<S>(product, 0, n, mode)), T(0.01)) << "m = " << m;

    // The centre: one constrained copy for m = 1, two otherwise.
    const Index centre = point_dof(s2, Point::Zero());
    const int constrained = int(constraints.is_constrained(product.dof(0, 0, centre))) +
                            int(constraints.is_constrained(product.dof(0, 1, centre)));
    EXPECT_EQ(constrained, m == 1 ? 1 : 2) << "m = " << m;
    const auto constant = [](const Point&) { return Value(S(1), S(0, -1)); };
    if (m == 1)
      EXPECT_LE(test::violation(constraints, sample<S>(product, 0, n, constant)), tol);
    else
      EXPECT_GT(test::violation(constraints, sample<S>(product, 0, n, constant)), T(0.01));
  }
}

}  // namespace
}  // namespace fe
