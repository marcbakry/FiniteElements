// Tests of the products without a matrix (module 5, matrix-free phase 1): apply against the product with the assembled
// matrix for every operator and family, kernels on cells and facets, derived meshes, products of spaces, blocks of
// larger vectors, complex forms and threads, the diagonal against that of the assembled matrix, and the errors.

#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <string>
#include <type_traits>
#include <vector>

#include "fe/assembly/matrix_free.hpp"
#include "fe/mesh/operations.hpp"
#include "fe/mesh/refinement.hpp"
#include "assembly_problem.hpp"

namespace fe::test {
namespace {

using AllScalars = ::testing::Types<float, double, std::complex<float>, std::complex<double>>;

template <class S>
class MatrixFree : public ::testing::Test {};
TYPED_TEST_SUITE(MatrixFree, AllScalars);

template <class T>
class MatrixFreeReal : public ::testing::Test {};
TYPED_TEST_SUITE(MatrixFreeReal, Scalars);

template <class M>
struct MeshSpaceDim;
template <class T, int Dim, int SpaceDim>
struct MeshSpaceDim<Mesh<T, Dim, SpaceDim>> {
  static constexpr int value = SpaceDim;
};

/// Entries between -1 and 1 that do not repeat (complex when S is), the same at each call.
template <class S>
Matrix<S> entries(Index rows, Index cols, int seed = 0) {
  Matrix<S> m(rows, cols);
  for (Index j = 0; j < cols; ++j)
    for (Index i = 0; i < rows; ++i) {
      const double a = std::sin(1.3 * double(i) + 2.1 * double(j) + 0.7 * seed + 0.4);
      const double b = std::cos(0.9 * double(i) - 1.7 * double(j) + 0.3 * seed);
      if constexpr (std::is_same_v<S, Real<S>>)
        m(i, j) = S(a);
      else
        m(i, j) = S(Real<S>(a), Real<S>(b));
    }
  return m;
}

/// max |Y - expected|, relative to max (|M| |X|) (at least 1): the size of the rounding of a product with M.
template <class S>
double product_error(const Matrix<S>& Y, const Matrix<S>& expected, const Matrix<S>& M, const Matrix<S>& X) {
  EXPECT_EQ(Y.rows(), expected.rows());
  EXPECT_EQ(Y.cols(), expected.cols());
  if (Y.rows() != expected.rows() || Y.cols() != expected.cols()) return 1e30;
  if (Y.size() == 0) return 0;
  const Matrix<Real<S>> bound = M.cwiseAbs() * X.cwiseAbs();
  const double scale = std::max(1.0, double(bound.maxCoeff()));
  return double((Y - expected).cwiseAbs().maxCoeff()) / scale;
}

/// apply against the product with the assembled matrix: three columns added to a non-zero Y, then one column as a
/// vector; and the same bits with 3 threads and with every hardware thread.
template <class S, class A, class B>
void expect_product(const BilinearForm<S, A, B>& form, const std::string& what) {
  const Matrix<S> M = dense(form);
  ASSERT_GT(double(M.cwiseAbs().maxCoeff()), 0.0) << what;
  const Matrix<S> X = entries<S>(M.cols(), 3, 1);
  const Matrix<S> Y0 = entries<S>(M.rows(), 3, 2);
  Matrix<S> Y = Y0;
  apply(form, X, Y);
  EXPECT_LT(product_error<S>(Y, Matrix<S>(Y0 + M * X), M, X), matrix_tolerance<S>()) << what;
  Vector<S> y = Vector<S>::Zero(M.rows());
  const Vector<S> x = X.col(1);
  apply(form, x, y);
  EXPECT_LT(product_error<S>(y, Matrix<S>(M * x), M, x), matrix_tolerance<S>()) << what;
  for (const int threads : {3, 0}) {
    AssemblyOptions options;
    options.threads = threads;
    Matrix<S> Z = Y0;
    apply(form, X, Z, options);
    EXPECT_TRUE(Z == Y) << what << ", " << threads << " threads";
  }
}

/// One operator term between two spaces (fields `tf` and `sf`), against the assembled matrix.
template <class S, class TestSpace, class TrialSpace, class Domain, class K>
void expect_term(const TestSpace& test, const TrialSpace& trial, const Domain& domain, int tf, Operator top, int sf,
                 Operator sop, K&& k, int degree = 4) {
  auto a = bilinear_form<S>(test, trial, degree);
  a.add(tf, top, sf, sop, domain, std::forward<K>(k));
  expect_product(a, std::string(detail::name(top)) + " / " + detail::name(sop) + " on fields " +
                        std::to_string(tf) + " and " + std::to_string(sf));
}

/// The kernel of sigma times the integral of [u] [v] over the interior facets: rows of the first side, then across.
template <class S>
auto jump_kernel(S sigma) {
  return [sigma](const auto& c, MatrixOut<S> local) {
    using T = Real<S>;
    const auto& v1 = c.test;
    const auto& v2 = *c.test_across;
    const auto phi1 = v1.bf();
    const auto phi2 = v2.bf();
    const auto w = v1.weights();
    Vector<T> jump(v1.size() + v2.size());
    for (int q = 0; q < v1.num_points(); ++q) {
      jump << phi1[q].col(0), -phi2[q].col(0);
      local.noalias() += (sigma * S(w(q))) * Matrix<T>(jump * jump.transpose()).template cast<S>();
    }
  };
}

TYPED_TEST(MatrixFreeReal, ScalarFamiliesInThePlane) {
  using T = TypeParam;
  Mesh<T, 2> triangles = triangle_grid<T>(2, 2, 2);
  bend(triangles);
  Mesh<T, 2> quads = quad_grid<T>(2, 2, 2);
  bend(quads);
  const FunctionSpace<T, 2> p2(triangles, Family::Lagrange, 2);
  const FunctionSpace<T, 2> p3(triangles, Family::Lagrange, 3);
  const FunctionSpace<T, 2> q2(quads, Family::Lagrange, 2);
  constexpr int D = 2;
  expect_term<T>(p2, p2, triangles, 0, Operator::value, 0, Operator::value,
                 material_rows<T, D>(varying_scalar<T, D>()));
  expect_term<T>(p2, p2, triangles, 0, Operator::grad, 0, Operator::grad,
                 tensor(material_rows<T, D>(varying_matrix<T, D>(2, 2))));
  expect_term<T>(p2, p2, triangles, 0, Operator::grad, 0, Operator::grad, T(2.5));
  expect_term<T>(p2, p2, triangles, 0, Operator::grad, 0, Operator::value,
                 material_rows<T, D>(varying_matrix<T, D>(2, 1)));
  Matrix<T> row(1, 2);
  row << T(0.5), T(-1.25);
  expect_term<T>(p2, p2, triangles, 0, Operator::value, 0, Operator::grad, row);
  expect_term<T>(p2, p2, triangles, 0, Operator::hessian, 0, Operator::hessian, T(1));
  expect_term<T>(p2, p2, triangles, 0, Operator::laplacian, 0, Operator::value, T(-1));
  expect_term<T>(p3, p3, triangles, 0, Operator::grad, 0, Operator::grad,
                 tensor(material_rows<T, D>(varying_matrix<T, D>(2, 2, 1))), 6);
  expect_term<T>(q2, q2, quads, 0, Operator::hessian, 0, Operator::laplacian,
                 Matrix<T>(Matrix<T>::Constant(4, 1, T(0.75))));
  expect_term<T>(q2, q2, quads, 0, Operator::grad, 0, Operator::grad,
                 [](Index cell, PointsIn<T, D>, MatrixOut<T> values) { values.setConstant(T(1 + cell % 3)); });
  // Rectangular: P3 against P2.
  expect_term<T>(p3, p2, triangles, 0, Operator::grad, 0, Operator::grad, T(1));
}

TYPED_TEST(MatrixFreeReal, VectorFamiliesAndSolids) {
  using T = TypeParam;
  const Mesh<T, 2> quads = quad_grid<T>(2, 2, 1);
  Mesh<T, 2> triangles = triangle_grid<T>(2, 2, 2);
  bend(triangles);
  const FunctionSpace<T, 2> rt(quads, Family::RT, 1);
  SpaceOptions piola;
  piola.l2_piola = true;
  const FunctionSpace<T, 2> dg(quads, Family::DG, 1, piola);
  const FunctionSpace<T, 2> n1(triangles, Family::N1, 2);
  constexpr int D = 2;
  expect_term<T>(rt, rt, quads, 0, Operator::value, 0, Operator::value,
                 tensor(material_rows<T, D>(varying_matrix<T, D>(2, 2))));
  expect_term<T>(rt, rt, quads, 0, Operator::div, 0, Operator::div, T(1));
  expect_term<T>(rt, dg, quads, 0, Operator::div, 0, Operator::value, material_rows<T, D>(varying_scalar<T, D>()));
  expect_term<T>(dg, rt, quads, 0, Operator::value, 0, Operator::div, T(1));
  expect_term<T>(n1, n1, triangles, 0, Operator::curl, 0, Operator::curl, T(3));
  Matrix<T> two(2, 2);
  two << T(1.5), T(0.25), T(-0.4), T(0.9);
  expect_term<T>(n1, n1, triangles, 0, Operator::value, 0, Operator::value, two);

  Mesh<T, 3> cube = kuhn_cube<T>();
  const Mesh<T, 3> hexes = hex_grid<T>(2, 1);
  Mesh<T, 3> curved = hex_grid<T>(2, 2);
  bend(curved);
  const Mesh<T, 3> mixed = mixed_3d<T>();
  const FunctionSpace<T, 3> p2(cube, Family::Lagrange, 2);
  const FunctionSpace<T, 3> ned(cube, Family::N1, 2);
  const FunctionSpace<T, 3> rt3(hexes, Family::RT, 1);
  const FunctionSpace<T, 3> q2(curved, Family::Lagrange, 2);
  const FunctionSpace<T, 3> m2(mixed, Family::Lagrange, 2);
  constexpr int E = 3;
  expect_term<T>(p2, p2, cube, 0, Operator::grad, 0, Operator::grad,
                 tensor(material_rows<T, E>(varying_matrix<T, E>(3, 3))));
  expect_term<T>(p2, p2, cube, 0, Operator::hessian, 0, Operator::value,
                 Matrix<T>(Matrix<T>::Constant(9, 1, T(0.5))));
  expect_term<T>(ned, ned, cube, 0, Operator::curl, 0, Operator::curl,
                 tensor(material_rows<T, E>(varying_matrix<T, E>(3, 3))));
  expect_term<T>(rt3, rt3, hexes, 0, Operator::div, 0, Operator::div, T(1));
  expect_term<T>(q2, q2, curved, 0, Operator::grad, 0, Operator::grad, material_rows<T, E>(varying_scalar<T, E>()));
  expect_term<T>(m2, m2, mixed, 0, Operator::grad, 0, Operator::grad, T(1));

  // Elasticity in Q2 on curved hexahedra, by node, and a vector field with a scalar material on its gradient (both
  // operators copy by copy, the shortcut of the products).
  const ProductSpace<T, 3> u({{&q2, 3}}, Numbering::by_node);
  expect_term<T>(u, u, curved, 0, Operator::symmetric_gradient, 0, Operator::symmetric_gradient,
                 tensor(material_rows<T, E>(varying_matrix<T, E>(6, 6))));
  expect_term<T>(u, u, curved, 0, Operator::grad, 0, Operator::grad, material_rows<T, E>(varying_scalar<T, E>()));
  expect_term<T>(u, u, curved, 0, Operator::div, 0, Operator::div, T(2));
}

TYPED_TEST(MatrixFreeReal, SurfacesAndWires) {
  using T = TypeParam;
  const Mesh<T, 2, 3> surface = octahedron<T>();
  const FunctionSpace<T, 2, 3> p2(surface, Family::Lagrange, 2);
  const FunctionSpace<T, 2, 3> rt(surface, Family::RT, 1);
  const FunctionSpace<T, 2, 3> n1(surface, Family::N1, 1);
  const FunctionSpace<T, 2, 3> s1(surface, Family::Lagrange, 1);
  constexpr int D = 3;
  expect_term<T>(p2, p2, surface, 0, Operator::curlS, 0, Operator::curlS,
                 tensor(material_rows<T, D>(varying_matrix<T, D>(3, 3))));
  expect_term<T>(p2, p2, surface, 0, Operator::grad, 0, Operator::grad, T(1));
  expect_term<T>(rt, rt, surface, 0, Operator::tangential_component, 0, Operator::value,
                 tensor(material_rows<T, D>(varying_matrix<T, D>(3, 3))));
  expect_term<T>(rt, rt, surface, 0, Operator::div, 0, Operator::div, T(1));
  expect_term<T>(n1, n1, surface, 0, Operator::curl, 0, Operator::curl, T(1));
  const ProductSpace<T, 2, 3> v({{&s1, 3}});
  expect_term<T>(v, v, surface, 0, Operator::normal_component, 0, Operator::normal_component, T(1));
  expect_term<T>(v, v, surface, 0, Operator::tangential_component, 0, Operator::value,
                 tensor(material_rows<T, D>(varying_matrix<T, D>(3, 3))));

  const Mesh<T, 1, 2> circle = wire<T, 2>(12, true);
  const FunctionSpace<T, 1, 2> w2(circle, Family::Lagrange, 2);
  constexpr int W = 2;
  expect_term<T>(w2, w2, circle, 0, Operator::curlS, 0, Operator::curlS, material_rows<T, W>(varying_scalar<T, W>()));
  expect_term<T>(w2, w2, circle, 0, Operator::grad, 0, Operator::curlS,
                 material_rows<T, W>(varying_matrix<T, W>(2, 1)));
}

TYPED_TEST(MatrixFreeReal, FieldsOfProductsInBothNumberings) {
  using T = TypeParam;
  Mesh<T, 2> mesh = triangle_grid<T>(2, 2, 2);
  bend(mesh);
  const FunctionSpace<T, 2> p2(mesh, Family::Lagrange, 2);
  const FunctionSpace<T, 2> p1(mesh, Family::Lagrange, 1);
  constexpr int D = 2;
  for (const Numbering numbering : {Numbering::by_component, Numbering::by_node}) {
    const ProductSpace<T, 2> th({{&p2, 2}, {&p1, 1}}, numbering);
    // A form of several terms between the fields, as a Stokes or Oseen operator.
    auto a = bilinear_form<T>(th, th, 4);
    a.add(0, Operator::grad, 0, Operator::grad, mesh, T(1))
        .add(0, Operator::grad, 0, Operator::grad, mesh, tensor(material_rows<T, D>(varying_matrix<T, D>(4, 4))))
        .add(0, Operator::div, 1, Operator::value, mesh, T(-1))
        .add(1, Operator::value, 0, Operator::div, mesh, material_rows<T, D>(varying_scalar<T, D>()))
        .add(0, Operator::curl, 0, Operator::curl, mesh, T(0.5))
        .add(0, Operator::symmetric_gradient, 0, Operator::symmetric_gradient, mesh,
             Matrix<T>(Matrix<T>::Identity(3, 3)))
        .add(0, Operator::value, 1, Operator::grad, mesh, tensor(material_rows<T, D>(varying_matrix<T, D>(2, 2))));
    expect_product(a, numbering == Numbering::by_node ? "by node" : "by component");
    // A plain space against a field of the product: rectangular, both ways.
    expect_term<T>(p1, th, mesh, 0, Operator::grad, 0, Operator::value, T(1));
    expect_term<T>(th, p1, mesh, 0, Operator::value, 0, Operator::grad, T(1));
  }
  // A mixed product of an H(div) field with copies and a DG field with the L2 Piola transform.
  const Mesh<T, 2> quads = quad_grid<T>(2, 2, 1);
  const FunctionSpace<T, 2> rt(quads, Family::RT, 1);
  SpaceOptions piola;
  piola.l2_piola = true;
  const FunctionSpace<T, 2> dg(quads, Family::DG, 1, piola);
  const ProductSpace<T, 2> mixed({{&rt, 2}, {&dg, 1}});
  Matrix<T> k(2, 1);
  k << T(1), T(-0.5);
  auto b = bilinear_form<T>(mixed, mixed, 4);
  b.add(0, Operator::div, 0, Operator::div, quads, Matrix<T>(Matrix<T>::Identity(2, 2)))
      .add(0, Operator::div, 1, Operator::value, quads, k);
  expect_product(b, "RT x 2 and DG");
}

TYPED_TEST(MatrixFree, KernelsOnCellsAndFacets) {
  using S = TypeParam;
  using T = Real<S>;
  constexpr int D = 2;
  const S i = unit<S>();
  // Curved quadrangles: a DG1 space with an operator term, a cell kernel, a boundary kernel and a jump kernel.
  Mesh<T, 2> mesh = quad_grid<T>(3, 2, 2);
  bend(mesh);
  const FunctionSpace<T, 2> dg(mesh, Family::DG, 1);
  auto a = bilinear_form<S>(dg, dg, 4);
  a.add(Operator::grad, Operator::grad, mesh, S(1) + i)
      .add_cells(reference_kernel<S, D>(0, Operator::value, 0, Operator::grad, varying_matrix<S, D>(1, 2)))
      .add_boundary(reference_kernel<S, D>(0, Operator::value, 0, Operator::value, varying_scalar<S, D>()))
      .add_interior(jump_kernel(S(3) - i));
  expect_product(a, "DG1 with kernels");

  // A continuous space with an interior kernel: the two sides of a facet share DOFs, which appear twice in the rows
  // and the columns of its local matrix.
  const FunctionSpace<T, 2> p2(mesh, Family::Lagrange, 2);
  auto b = bilinear_form<S>(p2, p2, 4);
  b.add_interior(jump_kernel(S(2))).add(Operator::value, Operator::value, mesh, i);
  expect_product(b, "P2 with a jump kernel");

  // Hanging facets, visited from the fine side.
  const Mesh<T, 2> hanging = refine(quad_grid<T>(2, 2, 1), {0}, Conformity::non_conforming).mesh;
  ASSERT_FALSE(hanging.conforming());
  const FunctionSpace<T, 2> dh(hanging, Family::DG, 1);
  auto c = bilinear_form<S>(dh, dh, 4);
  c.add_interior(jump_kernel(S(1) + i)).add(Operator::grad, Operator::grad, hanging);
  expect_product(c, "hanging facets");

  // Colours select the cells and the facets: 1 to 4 on the sides of the box, cells 1 and 2 in turn.
  Mesh<T, 2> box = quad_grid<T>(2, 2, 1);
  colour_box<T>(box, {T(2), T(2)});
  for (Index cell = 0; cell < box.num_cells(); ++cell) box.colors(2)(cell) = 1 + static_cast<int>(cell % 2);
  const FunctionSpace<T, 2> q1(box, Family::Lagrange, 1);
  auto d = bilinear_form<S>(q1, q1, 2);
  d.add(Operator::grad, Operator::grad, box, S(1), {1})
      .add(Operator::value, Operator::value, box, i, {2})
      .add_boundary(reference_kernel<S, D>(0, Operator::value, 0, Operator::value, varying_scalar<S, D>()), {1, 3});
  expect_product(d, "colours");
}

TYPED_TEST(MatrixFree, DerivedMeshes) {
  using S = TypeParam;
  using T = Real<S>;
  constexpr int D = 2;
  const S i = unit<S>();
  // The boundary of curved triangles, with a volume space and a space on the boundary mesh.
  Mesh<T, 2> mesh = shuffled(triangle_grid<T>(3, 2, 2));
  bend(mesh);
  const DerivedMesh<T, 1, 2> gamma = boundary(mesh);
  const FunctionSpace<T, 2> V(mesh, Family::Lagrange, 2);
  const FunctionSpace<T, 1, 2> M(gamma.mesh, Family::Lagrange, 2);
  const S k = S(1) + i;
  auto robin = bilinear_form<S>(V, V, 4);
  robin.add(Operator::grad, Operator::grad, mesh)
      .add(Operator::value, Operator::value, gamma, k)
      .add(Operator::normal_derivative, Operator::value, gamma, material_rows<S, D>(varying_scalar<S, D>()));
  expect_product(robin, "Robin");
  auto b = bilinear_form<S>(M, V, 4);  // rows in M, columns in V
  b.add(Operator::value, Operator::value, gamma, k);
  expect_product(b, "b(M, V)");
  auto bt = bilinear_form<S>(V, M, 4);
  bt.add(Operator::value, Operator::grad, gamma, material_rows<S, D>(varying_matrix<S, D>(1, 2)));
  expect_product(bt, "b(V, M)");
  auto on_gamma = bilinear_form<S>(M, M, 4);  // both spaces on the derived mesh itself
  on_gamma.add(Operator::value, Operator::value, gamma, k).add(Operator::grad, Operator::grad, gamma.mesh);
  expect_product(on_gamma, "M on gamma");

  // Every facet of a mixed mesh, the edges of a cube and the vertices of a plane mesh.
  Mesh<T, 2> mixed = shuffled(mixed_mesh<T>(2));
  bend(mixed);
  const DerivedMesh<T, 1, 2> facets = entities<1>(mixed);
  const FunctionSpace<T, 2> W(mixed, Family::Lagrange, 2);
  auto e = bilinear_form<S>(W, W, 5);
  e.add(Operator::grad, Operator::grad, facets, tensor(material_rows<S, D>(varying_matrix<S, D>(2, 2))))
      .add(Operator::normal_derivative, Operator::normal_derivative, facets, k);
  expect_product(e, "entities<1>");
  const Mesh<T, 3> cube = shuffled(kuhn_cube<T>());
  const DerivedMesh<T, 1, 3> wires = entities<1>(cube);
  const FunctionSpace<T, 3> C(cube, Family::Lagrange, 2);
  auto w = bilinear_form<S>(C, C, 4);
  w.add(Operator::value, Operator::value, wires, k);
  expect_product(w, "wires");
  const DerivedMesh<T, 0, 2> points = entities<0>(mixed);
  auto p = bilinear_form<S>(W, W, 2);
  p.add(Operator::value, Operator::value, points, k);
  expect_product(p, "points");

  // The boundary of tetrahedra: the surface curl of the trace of a volume space, against the same operator of a space
  // on the boundary mesh, and the normal and tangential components of a vector field.
  constexpr int E = 3;
  const DerivedMesh<T, 2, 3> sides = boundary(cube);
  const FunctionSpace<T, 2, 3> N(sides.mesh, Family::Lagrange, 2);
  const ProductSpace<T, 3> U({{&C, 3}}, Numbering::by_node);
  auto curls = bilinear_form<S>(N, C, 4);
  curls.add(Operator::curlS, Operator::curlS, sides, tensor(material_rows<S, E>(varying_matrix<S, E>(3, 3))));
  expect_product(curls, "curlS of a trace");
  auto traces = bilinear_form<S>(U, U, 4);
  traces.add(0, Operator::normal_component, 0, Operator::normal_component, sides, k)
      .add(0, Operator::tangential_component, 0, Operator::value, sides,
           tensor(material_rows<S, E>(varying_matrix<S, E>(3, 3, 1))));
  expect_product(traces, "components on the boundary");
}

TYPED_TEST(MatrixFree, BlocksOfLargerVectors) {
  using S = TypeParam;
  using T = Real<S>;
  // The system of a volume space V and a multiplier M on the boundary, [A B^T; B 0], applied form by form at the
  // offsets of the members, against the assembled blocks.
  Mesh<T, 2> mesh = triangle_grid<T>(3, 3, 1);
  const DerivedMesh<T, 1, 2> gamma = boundary(mesh);
  const FunctionSpace<T, 2> V(mesh, Family::Lagrange, 2);
  const FunctionSpace<T, 1, 2> M(gamma.mesh, Family::Lagrange, 1);
  auto a = bilinear_form<S>(V, V, 4);
  a.add(Operator::grad, Operator::grad, mesh, S(1) + unit<S>());
  auto b = bilinear_form<S>(M, V, 4);
  b.add(Operator::value, Operator::value, gamma);
  auto bt = bilinear_form<S>(V, M, 4);
  bt.add(Operator::value, Operator::value, gamma);
  const Index n = V.num_dofs();
  const Index m = M.num_dofs();
  const Vector<S> x = entries<S>(n + m, 1, 3);
  Vector<S> y = Vector<S>::Zero(n + m);
  apply(a, x.segment(0, n), y.segment(0, n));
  apply(bt, x.segment(n, m), y.segment(0, n));
  apply(b, x.segment(0, n), y.segment(n, m));
  Matrix<S> K = Matrix<S>::Zero(n + m, n + m);
  K.topLeftCorner(n, n) = dense(a);
  K.topRightCorner(n, m) = dense(bt);
  K.bottomLeftCorner(m, n) = dense(b);
  EXPECT_LT(product_error<S>(y, Matrix<S>(K * x), K, x), matrix_tolerance<S>());

  // Columns and blocks of matrices: the middle column of X into the last column of a wider Y, and the rows of a
  // larger matrix.
  const Matrix<S> A = dense(a);
  const Matrix<S> X = entries<S>(n, 3, 4);
  Matrix<S> Y = entries<S>(n, 4, 5);
  const Matrix<S> Y0 = Y;
  apply(a, X.col(1), Y.col(3));
  EXPECT_TRUE(Y.leftCols(3) == Y0.leftCols(3));
  EXPECT_LT(product_error<S>(Y.col(3), Matrix<S>(Y0.col(3) + A * X.col(1)), A, X.col(1)), matrix_tolerance<S>());
  Matrix<S> tall = Matrix<S>::Zero(n + 5, 2);
  apply(a, X.leftCols(2), tall.middleRows(5, n));
  EXPECT_TRUE(tall.topRows(5).isZero(0));
  EXPECT_LT(product_error<S>(tall.bottomRows(n), Matrix<S>(A * X.leftCols(2)), A, X.leftCols(2)),
            matrix_tolerance<S>());
  // X and Y side by side in one matrix, without overlap; a row of a matrix, through a copy.
  Matrix<S> Z = Matrix<S>::Zero(n, 2);
  Z.col(0) = X.col(0);
  apply(a, Z.col(0), Z.col(1));
  EXPECT_LT(product_error<S>(Z.col(1), Matrix<S>(A * X.col(0)), A, X.col(0)), matrix_tolerance<S>());
  const Matrix<S> R = X.transpose();
  Vector<S> r = Vector<S>::Zero(n);
  apply(a, R.row(2).transpose(), r);
  EXPECT_LT(product_error<S>(r, Matrix<S>(A * X.col(2)), A, X.col(2)), matrix_tolerance<S>());
  // No column: nothing to do.
  Matrix<S> none(n, 0);
  apply(a, Matrix<S>(n, 0), none);
}

TYPED_TEST(MatrixFree, ProblemOfTheStorageTests) {
  using S = TypeParam;
  // The non-symmetric form of the storage tests: a product numbered by node, operator terms with materials and a jump
  // kernel of the DG pressure. Complex when S is.
  const Problem<S> problem(2);
  expect_product(problem.a, "problem");
  // A Helmholtz operator with a complex wave number on the same mesh.
  auto h = bilinear_form<S>(problem.p2, problem.p2, 4);
  h.add(Operator::grad, Operator::grad, problem.mesh).add(Operator::value, Operator::value, problem.mesh,
                                                          -(S(4) + unit<S>()) * (S(4) + unit<S>()));
  expect_product(h, "Helmholtz");
}

TYPED_TEST(MatrixFree, ThreadsGiveTheSameBits) {
  using S = TypeParam;
  // 288 cells and 408 interior facets: several threads in a round of 256 items per thread, and two rounds on 2
  // threads.
  const Problem<S> problem(12);
  const Matrix<S> M = dense(problem.a);
  const Matrix<S> X = entries<S>(M.cols(), 2, 6);
  Matrix<S> Y = Matrix<S>::Zero(M.rows(), 2);
  apply(problem.a, X, Y);
  EXPECT_LT(product_error<S>(Y, Matrix<S>(M * X), M, X), matrix_tolerance<S>());
  Vector<S> d = Vector<S>::Zero(M.rows());
  diagonal(problem.a, d);
  for (const int threads : {2, 3, 7, 0}) {
    AssemblyOptions options;
    options.threads = threads;
    Matrix<S> Z = Matrix<S>::Zero(M.rows(), 2);
    apply(problem.a, X, Z, options);
    EXPECT_TRUE(Z == Y) << threads << " threads";
    Vector<S> e = Vector<S>::Zero(M.rows());
    diagonal(problem.a, e, options);
    EXPECT_TRUE(e == d) << threads << " threads";
  }
}

TYPED_TEST(MatrixFree, DiagonalOfTheAssembledMatrix) {
  using S = TypeParam;
  using T = Real<S>;
  // The diagonal is that of the local matrices added as the assembly adds them: the same bits from zero.
  const Problem<S> problem(3);
  const Matrix<S> A = dense(problem.a);
  Vector<S> d = Vector<S>::Zero(A.rows());
  diagonal(problem.a, d);
  EXPECT_TRUE(d == A.diagonal());
  // Added to a non-zero vector, into a block of a larger one.
  const Vector<S> d0 = entries<S>(A.rows() + 4, 1, 7);
  Vector<S> e = d0;
  diagonal(problem.a, e.segment(2, A.rows()));
  EXPECT_LT(relative_difference(e.segment(2, A.rows()), Vector<S>(d0.segment(2, A.rows()) + A.diagonal())),
            matrix_tolerance<S>());
  EXPECT_TRUE(e.head(2) == d0.head(2));
  EXPECT_TRUE(e.tail(2) == d0.tail(2));
  // Terms on a derived mesh and in space.
  Mesh<T, 3> cube = kuhn_cube<T>();
  const DerivedMesh<T, 2, 3> sides = boundary(cube);
  const FunctionSpace<T, 3> V(cube, Family::Lagrange, 2);
  auto a = bilinear_form<S>(V, V, 4);
  a.add(Operator::grad, Operator::grad, cube, S(1) + unit<S>())
      .add(Operator::value, Operator::value, sides, S(2))
      .add_interior(jump_kernel(S(1)));
  const Matrix<S> B = dense(a);
  Vector<S> b = Vector<S>::Zero(B.rows());
  diagonal(a, b);
  EXPECT_TRUE(b == B.diagonal());
}

TYPED_TEST(MatrixFreeReal, Errors) {
  using T = TypeParam;
  const Mesh<T, 2> mesh = triangle_grid<T>(2, 2, 1);
  const FunctionSpace<T, 2> V(mesh, Family::Lagrange, 1);   // 9 DOFs
  const FunctionSpace<T, 2> W(mesh, Family::Lagrange, 2);   // 25 DOFs
  const FunctionSpace<T, 2> V2(mesh, Family::Lagrange, 1);  // the same DOFs as V, another object
  auto a = bilinear_form<T>(W, V, 2);
  a.add(Operator::grad, Operator::grad, mesh);
  // Rows and columns: Y is left as it was.
  Matrix<T> Y = Matrix<T>::Constant(25, 2, T(7));
  const Matrix<T> Y0 = Y;
  std::string text = error_of([&] { apply(a, Matrix<T>::Ones(8, 2), Y); });
  EXPECT_TRUE(contains(text, "apply: X has 8 rows, and the trial space has 9 DOFs")) << text;
  Matrix<T> short_y(24, 2);
  text = error_of([&] { apply(a, Matrix<T>::Ones(9, 2), short_y); });
  EXPECT_TRUE(contains(text, "apply: Y has 24 rows, and the test space has 25 DOFs")) << text;
  text = error_of([&] { apply(a, Matrix<T>::Ones(10, 2), Y); });
  EXPECT_TRUE(contains(text, "apply: X has 10 rows, and the trial space has 9 DOFs")) << text;
  Matrix<T> long_y(26, 2);
  text = error_of([&] { apply(a, Matrix<T>::Ones(9, 2), long_y); });
  EXPECT_TRUE(contains(text, "apply: Y has 26 rows, and the test space has 25 DOFs")) << text;
  text = error_of([&] { apply(a, Matrix<T>::Ones(9, 1), Y); });
  EXPECT_TRUE(contains(text, "apply: X has 1 column, and Y has 2")) << text;
  EXPECT_TRUE(Y == Y0);
  // Overlap: the same vector, or two blocks of one matrix that share a column.
  auto s = bilinear_form<T>(V, V, 2);
  s.add(Operator::grad, Operator::grad, mesh);
  Vector<T> v = Vector<T>::Ones(9);
  text = error_of([&] { apply(s, v, v); });
  EXPECT_TRUE(contains(text, "apply: X and Y overlap")) << text;
  EXPECT_TRUE(v == Vector<T>::Ones(9));
  Matrix<T> Z = Matrix<T>::Ones(9, 3);
  text = error_of([&] { apply(s, Z.leftCols(2), Z.rightCols(2)); });
  EXPECT_TRUE(contains(text, "apply: X and Y overlap")) << text;
  EXPECT_TRUE(Z == Matrix<T>::Ones(9, 3));
  // A product: its name in the message.
  const ProductSpace<T, 2> P({{&V, 2}});
  auto p = bilinear_form<T>(P, P, 2);
  p.add(0, Operator::div, 0, Operator::div, mesh);
  Vector<T> product_y(18);
  text = error_of([&] { apply(p, Vector<T>::Ones(9), product_y); });
  EXPECT_TRUE(contains(text, "apply: X has 9 rows, and the trial product has 18 DOFs")) << text;
  // Threads.
  AssemblyOptions negative;
  negative.threads = -1;
  text = error_of([&] { apply(s, Vector<T>::Ones(9), v, negative); });
  EXPECT_TRUE(contains(text, "apply: the number of threads is negative (-1)")) << text;
  // The diagonal: the same space object, and one entry per DOF.
  auto r = bilinear_form<T>(V, V2, 2);
  r.add(Operator::value, Operator::value, mesh);
  Vector<T> d = Vector<T>::Zero(9);
  text = error_of([&] { diagonal(r, d); });
  EXPECT_TRUE(contains(text, "diagonal: the test and trial spaces are not the same object")) << text;
  Vector<T> e = Vector<T>::Zero(8);
  text = error_of([&] { diagonal(s, e); });
  EXPECT_TRUE(contains(text, "diagonal: d has 8 entries, and the space has 9 DOFs")) << text;
  Vector<T> f = Vector<T>::Zero(10);
  text = error_of([&] { diagonal(s, f); });
  EXPECT_TRUE(contains(text, "diagonal: d has 10 entries, and the space has 9 DOFs")) << text;
  EXPECT_TRUE(f.isZero(0));
  text = error_of([&] { diagonal(s, d, negative); });
  EXPECT_TRUE(contains(text, "diagonal: the number of threads is negative (-1)")) << text;
  EXPECT_TRUE(d.isZero(0));

  // A junction of three triangles in space.
  PointMatrix<T, 3> nodes(3, 5);
  nodes << T(0), T(1), T(0.5), T(0.5), T(0.5),  //
      T(0), T(0), T(1), T(-1), T(0),              //
      T(0), T(0), T(0), T(0), T(1);
  Mesh<T, 2, 3> junction(std::move(nodes));
  IndexMatrix cells(3, 3);
  cells << 0, 1, 0,  //
      1, 0, 1,       //
      2, 3, 4;
  junction.add_cells({Family::Lagrange, Shape::triangle, 1, {}}, cells);
  const FunctionSpace<T, 2, 3> p0(junction, Family::DG, 0);
  auto j = bilinear_form<T>(p0, p0, 2);
  j.add_interior([](const auto&, MatrixOut<T>) {});
  Vector<T> y = Vector<T>::Zero(3);
  text = error_of([&] { apply(j, Vector<T>::Ones(3), y); });
  EXPECT_TRUE(contains(text, "apply: facet")) << text;
  EXPECT_TRUE(contains(text, "is a junction of 3 cells")) << text;
  Vector<T> dj = Vector<T>::Zero(3);
  text = error_of([&] { diagonal(j, dj); });
  EXPECT_TRUE(contains(text, "is a junction of 3 cells")) << text;
}

}  // namespace
}  // namespace fe::test
