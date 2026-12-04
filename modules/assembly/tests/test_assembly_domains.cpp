// Tests of the operator terms on derived meshes (module 5, phase 6): terms on the boundary of a volume against
// boundary kernels, the vector families and fields there, a space on the boundary mesh against a volume space,
// one-sided terms on every facet, wires and points, a Robin problem solved exactly, the boundary of a surface, threads,
// and the errors.

#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <vector>

#include <Eigen/SparseCholesky>

#include "fe/mesh/operations.hpp"
#include "assembly_problem.hpp"

namespace fe::test {
namespace {

using AllScalars = ::testing::Types<float, double, std::complex<float>, std::complex<double>>;

template <class S>
class AssemblyDomains : public ::testing::Test {};
TYPED_TEST_SUITE(AssemblyDomains, AllScalars);

template <class T>
class AssemblyDomainsReal : public ::testing::Test {};
TYPED_TEST_SUITE(AssemblyDomainsReal, Scalars);

/// reference_operator, with curlS of a volume space on a facet: grad v x n with the normal of the facet values.
template <class T, int Dim, int SpaceDim>
Matrix<T> facet_operator(const CellValues<T, Dim, SpaceDim>& v, Operator op, int copies, int q) {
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

/// A kernel that integrates (A_test v)^T K (A_trial u) with facet_operator, on the first side of a facet.
template <class S, int SpaceDim>
auto facet_kernel(int test_field, Operator test_op, int trial_field, Operator trial_op, PointMaterial<S, SpaceDim> k) {
  return [=](const auto& c, MatrixOut<S> local) {
    const auto& vt = field_values(c.test, test_field);
    const auto& vs = field_values(c.trial, trial_field);
    const int ct = field_copies(c.test, test_field);
    const int cs = field_copies(c.trial, trial_field);
    const auto w = vt.weights();
    const auto x = vt.points();
    for (int q = 0; q < vt.num_points(); ++q) {
      const Matrix<S> bt = facet_operator(vt, test_op, ct, q).template cast<S>();
      const Matrix<S> bs = facet_operator(vs, trial_op, cs, q).template cast<S>();
      const Eigen::Matrix<Real<S>, SpaceDim, 1> point = x.col(q);
      local.block(field_row(c.test, test_field), field_row(c.trial, trial_field), bt.rows(), bs.rows()) +=
          S(w(q)) * bt * k(point) * bs.transpose();
    }
  };
}

/// The same for a linear form.
template <class S, int SpaceDim>
auto facet_load(int test_field, Operator test_op, PointMaterial<S, SpaceDim> f, int column = 0) {
  return [=](const auto& c, MatrixOut<S> local) {
    const auto& vt = field_values(c.test, test_field);
    const int ct = field_copies(c.test, test_field);
    const auto w = vt.weights();
    const auto x = vt.points();
    for (int q = 0; q < vt.num_points(); ++q) {
      const Matrix<S> bt = facet_operator(vt, test_op, ct, q).template cast<S>();
      const Eigen::Matrix<Real<S>, SpaceDim, 1> point = x.col(q);
      local.block(field_row(c.test, test_field), column, bt.rows(), 1) += S(w(q)) * bt * f(point);
    }
  };
}

/// One term on the boundary mesh `gamma` and the same term as a boundary kernel on the volume, of the given colours.
template <class S, class Space, class Gamma, class K, int SpaceDim>
void expect_boundary_term(const Space& space, const Gamma& gamma, int tf, Operator top, int sf, Operator sop, K&& k,
                          PointMaterial<S, SpaceDim> reference, const std::vector<int>& colors = {}) {
  auto a = bilinear_form<S>(space, space, 5);
  a.add(tf, top, sf, sop, gamma, std::forward<K>(k), colors);
  auto b = bilinear_form<S>(space, space, 5);
  b.add_boundary(facet_kernel<S, SpaceDim>(tf, top, sf, sop, reference), colors);
  const Matrix<S> A = dense(a);
  const Matrix<S> B = dense(b);
  EXPECT_LT(relative_difference(A, B), matrix_tolerance<S>())
      << detail::name(top) << " / " << detail::name(sop) << " on fields " << tf << " and " << sf;
  EXPECT_GT(double(B.cwiseAbs().maxCoeff()), 0.0) << detail::name(top) << " / " << detail::name(sop);
}

/// Colours the boundary facets of a mesh 1, 2, 3 in turn (the other facets keep theirs).
template <class T, int Dim>
void colour_boundary(Mesh<T, Dim>& mesh) {
  int k = 0;
  for (Index f = 0; f < mesh.num_entities(Dim - 1); ++f)
    if (mesh.entity_cells(Dim - 1, f).size() == 1) mesh.colors(Dim - 1)(f) = 1 + k++ % 3;
}

TYPED_TEST(AssemblyDomains, BoundaryTermsInThePlaneMatchKernels) {
  using S = TypeParam;
  using T = Real<S>;
  constexpr int D = 2;
  // Curved triangles and quadrangles of order 2, renumbered so that the boundary cells are seen in both orientations.
  Mesh<T, 2> mesh = shuffled(mixed_mesh<T>(2));
  bend(mesh);
  colour_boundary(mesh);
  const DerivedMesh<T, 1, 2> gamma = boundary(mesh);
  const FunctionSpace<T, 2> p2(mesh, Family::Lagrange, 2);
  const FunctionSpace<T, 2> p1(mesh, Family::Lagrange, 1);
  const ProductSpace<T, 2> product({{&p2, 2}, {&p1, 1}});  // a vector field and a scalar
  const S i = unit<S>();
  expect_boundary_term<S>(p2, gamma, 0, Operator::value, 0, Operator::value,
                          material_rows<S, D>(varying_scalar<S, D>()), varying_scalar<S, D>());
  expect_boundary_term<S>(p2, gamma, 0, Operator::grad, 0, Operator::grad,
                          tensor(material_rows<S, D>(varying_matrix<S, D>(2, 2))), varying_matrix<S, D>(2, 2), {1, 3});
  expect_boundary_term<S>(p2, gamma, 0, Operator::normal_derivative, 0, Operator::value, S(1) + i,
                          PointMaterial<S, D>([i](const Eigen::Matrix<T, D, 1>&) {
                            return Matrix<S>::Constant(1, 1, S(1) + i);
                          }));
  expect_boundary_term<S>(p2, gamma, 0, Operator::curlS, 0, Operator::normal_derivative,
                          material_rows<S, D>(varying_scalar<S, D>(1)), varying_scalar<S, D>(1), {2});
  expect_boundary_term<S>(p2, gamma, 0, Operator::hessian, 0, Operator::value,
                          material_rows<S, D>(varying_matrix<S, D>(4, 1)), varying_matrix<S, D>(4, 1));
  expect_boundary_term<S>(product, gamma, 0, Operator::normal_component, 1, Operator::value,
                          material_rows<S, D>(varying_scalar<S, D>(2)), varying_scalar<S, D>(2));
  expect_boundary_term<S>(product, gamma, 0, Operator::tangential_component, 0, Operator::value,
                          tensor(material_rows<S, D>(varying_matrix<S, D>(2, 2))), varying_matrix<S, D>(2, 2), {3});
  expect_boundary_term<S>(product, gamma, 1, Operator::normal_derivative, 0, Operator::div,
                          material_rows<S, D>(varying_scalar<S, D>(3)), varying_scalar<S, D>(3));
  expect_boundary_term<S>(product, gamma, 0, Operator::grad, 0, Operator::curl,
                          material_rows<S, D>(varying_matrix<S, D>(4, 1)), varying_matrix<S, D>(4, 1));

  // Linear terms, in two columns.
  auto l = linear_form<S>(product, 5, 2);
  l.add(1, Operator::value, gamma, material_rows<S, D>(varying_scalar<S, D>()), {1})
      .add(0, Operator::normal_component, gamma, S(2) * i + S(1), {}, 1)
      .add(1, Operator::normal_derivative, gamma, material_rows<S, D>(varying_scalar<S, D>(1)), {2, 3}, 1)
      .add(0, Operator::value, gamma, material_rows<S, D>(varying_matrix<S, D>(2, 1)));
  auto k = linear_form<S>(product, 5, 2);
  k.add_boundary(facet_load<S, D>(1, Operator::value, varying_scalar<S, D>()), {1})
      .add_boundary(facet_load<S, D>(0, Operator::normal_component,
                                     [i](const Eigen::Matrix<T, D, 1>&) {
                                       return Matrix<S>::Constant(1, 1, S(2) * i + S(1));
                                     },
                                     1))
      .add_boundary(facet_load<S, D>(1, Operator::normal_derivative, varying_scalar<S, D>(1), 1), {2, 3})
      .add_boundary(facet_load<S, D>(0, Operator::value, varying_matrix<S, D>(2, 1)));
  const Matrix<S> L = dense(l);
  EXPECT_LT(relative_difference(L, dense(k)), matrix_tolerance<S>());
  EXPECT_GT(double(L.cwiseAbs().maxCoeff()), 0.0);
}

TYPED_TEST(AssemblyDomainsReal, BoundaryTermsInSpaceMatchKernels) {
  using T = TypeParam;
  constexpr int D = 3;
  // Tetrahedra, curved hexahedra of order 2, and prisms and pyramids.
  Mesh<T, 3> tetrahedra = shuffled(kuhn_cube<T>());
  colour_boundary(tetrahedra);
  Mesh<T, 3> hexahedra = shuffled(hex_grid<T>(2, 2));
  bend(hexahedra);
  colour_boundary(hexahedra);
  Mesh<T, 3> mixed = mixed_3d<T>();
  colour_boundary(mixed);
  const DerivedMesh<T, 2, 3> tetrahedra_boundary = boundary(tetrahedra);
  const DerivedMesh<T, 2, 3> hexahedra_boundary = boundary(hexahedra);
  const DerivedMesh<T, 2, 3> mixed_boundary = boundary(mixed);

  const FunctionSpace<T, 3> p2(tetrahedra, Family::Lagrange, 2);
  const ProductSpace<T, 3> field({{&p2, 3}});
  const FunctionSpace<T, 3> ned(tetrahedra, Family::N1, 1);
  const FunctionSpace<T, 3> rt(tetrahedra, Family::RT, 1);
  expect_boundary_term<T>(p2, tetrahedra_boundary, 0, Operator::curlS, 0, Operator::curlS,
                          tensor(material_rows<T, D>(varying_matrix<T, D>(3, 3))), varying_matrix<T, D>(3, 3));
  expect_boundary_term<T>(p2, tetrahedra_boundary, 0, Operator::normal_derivative, 0, Operator::hessian,
                          material_rows<T, D>(varying_matrix<T, D>(1, 9)), varying_matrix<T, D>(1, 9), {2});
  expect_boundary_term<T>(field, tetrahedra_boundary, 0, Operator::tangential_component, 0, Operator::curl,
                          tensor(material_rows<T, D>(varying_matrix<T, D>(3, 3))), varying_matrix<T, D>(3, 3));
  expect_boundary_term<T>(field, tetrahedra_boundary, 0, Operator::normal_component, 0, Operator::symmetric_gradient,
                          material_rows<T, D>(varying_matrix<T, D>(1, 6)), varying_matrix<T, D>(1, 6), {1, 3});
  expect_boundary_term<T>(ned, tetrahedra_boundary, 0, Operator::tangential_component, 0,
                          Operator::tangential_component, tensor(material_rows<T, D>(varying_matrix<T, D>(3, 3))),
                          varying_matrix<T, D>(3, 3));
  expect_boundary_term<T>(ned, tetrahedra_boundary, 0, Operator::curl, 0, Operator::tangential_component,
                          tensor(material_rows<T, D>(varying_matrix<T, D>(3, 3))), varying_matrix<T, D>(3, 3));
  expect_boundary_term<T>(rt, tetrahedra_boundary, 0, Operator::normal_component, 0, Operator::normal_component,
                          material_rows<T, D>(varying_scalar<T, D>()), varying_scalar<T, D>());
  expect_boundary_term<T>(rt, tetrahedra_boundary, 0, Operator::tangential_component, 0, Operator::div,
                          material_rows<T, D>(varying_matrix<T, D>(3, 1)), varying_matrix<T, D>(3, 1));

  const FunctionSpace<T, 3> q2(hexahedra, Family::Lagrange, 2);
  const FunctionSpace<T, 3> hex_ned(hexahedra, Family::N1, 1);
  const FunctionSpace<T, 3> hex_rt(hexahedra, Family::RT, 1);
  expect_boundary_term<T>(q2, hexahedra_boundary, 0, Operator::grad, 0, Operator::normal_derivative,
                          material_rows<T, D>(varying_matrix<T, D>(3, 1)), varying_matrix<T, D>(3, 1));
  expect_boundary_term<T>(hex_ned, hexahedra_boundary, 0, Operator::tangential_component, 0, Operator::value,
                          tensor(material_rows<T, D>(varying_matrix<T, D>(3, 3))), varying_matrix<T, D>(3, 3), {1});
  expect_boundary_term<T>(hex_rt, hexahedra_boundary, 0, Operator::normal_component, 0, Operator::value,
                          material_rows<T, D>(varying_matrix<T, D>(1, 3)), varying_matrix<T, D>(1, 3));

  const FunctionSpace<T, 3> m2(mixed, Family::Lagrange, 2);
  expect_boundary_term<T>(m2, mixed_boundary, 0, Operator::normal_derivative, 0, Operator::normal_derivative,
                          material_rows<T, D>(varying_scalar<T, D>()), varying_scalar<T, D>());
  expect_boundary_term<T>(m2, mixed_boundary, 0, Operator::value, 0, Operator::curlS,
                          material_rows<T, D>(varying_matrix<T, D>(1, 3)), varying_matrix<T, D>(1, 3), {2, 3});
}

TYPED_TEST(AssemblyDomains, SpaceOnTheBoundaryMesh) {
  using S = TypeParam;
  using T = Real<S>;
  // A space M on the boundary mesh against a volume space V: the trace of the interpolant of u in V is the interpolant
  // of u in M, so B x = M_gamma y for any u, with B the coupling of M and V on the boundary.
  Mesh<T, 2> mesh = shuffled(triangle_grid<T>(3, 2, 2));
  bend(mesh);
  const DerivedMesh<T, 1, 2> gamma = boundary(mesh);
  const FunctionSpace<T, 2> V(mesh, Family::Lagrange, 2);
  const FunctionSpace<T, 1, 2> M(gamma.mesh, Family::Lagrange, 2);
  const S k = S(1) + unit<S>();
  auto b = bilinear_form<S>(M, V, 4);  // rows in M, columns in V
  b.add(Operator::value, Operator::value, gamma, k);
  auto bt = bilinear_form<S>(V, M, 4);
  bt.add(Operator::value, Operator::value, gamma, k);
  auto mass = bilinear_form<S>(M, M, 4);
  mass.add(Operator::value, Operator::value, gamma.mesh, k);
  auto on_gamma = bilinear_form<S>(M, M, 4);  // both spaces on the derived mesh itself
  on_gamma.add(Operator::value, Operator::value, gamma, k);
  const auto u = [](PointsIn<T, 2> x, MatrixOut<T> values) {
    values.row(0) = (x.row(0).array() * x.row(1).array()).sin() + x.row(0).array().square();
  };
  const Vector<S> x = interpolate(V, u).template cast<S>();
  const Vector<S> y = interpolate(M, u).template cast<S>();
  const Matrix<S> B = dense(b);
  const Matrix<S> Bt = dense(bt);
  const Matrix<S> G = dense(mass);
  EXPECT_EQ(B.rows(), M.num_dofs());
  EXPECT_EQ(B.cols(), V.num_dofs());
  EXPECT_LT(relative_difference(Matrix<S>(B * x), Matrix<S>(G * y)), matrix_tolerance<S>());
  EXPECT_LT(relative_difference(Bt, Matrix<S>(B.transpose())), matrix_tolerance<S>());
  EXPECT_LT(relative_difference(dense(on_gamma), G), matrix_tolerance<S>());
  // The pattern of the coupling: a sparse matrix holds every non-zero entry.
  Eigen::SparseMatrix<S> sparse;
  assemble(b, sparse);
  EXPECT_LT(relative_difference(Matrix<S>(sparse), B), matrix_tolerance<S>());
  // A linear form on M, on the derived mesh and on its own mesh.
  auto l1 = linear_form<S>(M, 4);
  l1.add(Operator::value, gamma, material_rows<S, 2>(varying_scalar<S, 2>()));
  auto l2 = linear_form<S>(M, 4);
  l2.add(Operator::value, gamma.mesh, material_rows<S, 2>(varying_scalar<S, 2>()));
  EXPECT_LT(relative_difference(dense(l1), dense(l2)), matrix_tolerance<S>());
}

TYPED_TEST(AssemblyDomainsReal, OneSidedTermsOnEveryFacet) {
  using T = TypeParam;
  constexpr int D = 2;
  Mesh<T, 2> mesh = shuffled(mixed_mesh<T>(2));
  bend(mesh);
  const DerivedMesh<T, 1, 2> facets = entities<1>(mesh);
  const FunctionSpace<T, 2> V(mesh, Family::Lagrange, 2);
  // On the first cell of each facet (link.cell): a boundary kernel and an interior kernel that fills the rows and
  // columns of the first side only. The normal appears twice, so its orientation does not matter.
  const auto check = [&](Operator top, Operator sop, PointMaterial<T, D> k) {
    auto a = bilinear_form<T>(V, V, 5);
    if (top == Operator::grad)
      a.add(top, sop, facets, tensor(material_rows<T, D>(k)));
    else
      a.add(top, sop, facets, material_rows<T, D>(k));
    auto b = bilinear_form<T>(V, V, 5);
    b.add_boundary(facet_kernel<T, D>(0, top, 0, sop, k)).add_interior(facet_kernel<T, D>(0, top, 0, sop, k));
    const Matrix<T> B = dense(b);
    EXPECT_LT(relative_difference(dense(a), B), matrix_tolerance<T>()) << detail::name(top);
    EXPECT_GT(double(B.cwiseAbs().maxCoeff()), 0.0);
  };
  check(Operator::value, Operator::value, varying_scalar<T, D>());
  check(Operator::normal_derivative, Operator::normal_derivative, varying_scalar<T, D>(1));
  check(Operator::grad, Operator::grad, varying_matrix<T, D>(2, 2));

  // The normal of each facet is that of the cell of entities(): the integral of du/dn for u = a . x is the sum of
  // |f| a . n_f over the straight facets of a straight mesh.
  const Mesh<T, 2> straight = shuffled(triangle_grid<T>(2, 2, 1));
  const DerivedMesh<T, 1, 2> edges = entities<1>(straight);
  const FunctionSpace<T, 2> W(straight, Family::Lagrange, 1);
  auto l = linear_form<T>(W, 1);
  l.add(Operator::normal_derivative, edges, T(1));
  const Eigen::Matrix<T, 2, 1> a(T(0.7), T(-1.3));
  const Vector<T> x = interpolate(W, [&a](PointsIn<T, 2> p, MatrixOut<T> v) { v = a.transpose() * p; });
  T expected = 0;
  for (Index c = 0; c < edges.mesh.num_cells(); ++c) {
    const PointMatrix<T, 1> middle = PointMatrix<T, 1>::Constant(1, 1, T(0.5));
    const auto [points, normals] = edges.mesh.normals(c, PointsIn<T, 1>(middle));
    const Span<Index> nodes = edges.mesh.cell_nodes(c);
    const T length = (edges.mesh.nodes().col(nodes[0]) - edges.mesh.nodes().col(nodes[1])).norm();
    expected += length * a.dot(normals.col(0));
  }
  EXPECT_NEAR(double(dense(l).col(0).dot(x)), double(expected), 10 * double(matrix_tolerance<T>()));
}

TYPED_TEST(AssemblyDomainsReal, WiresAndPoints) {
  using T = TypeParam;
  // The edges of a volume mesh: the integral of u^2 along every edge, for u quadratic and its interpolant in P2.
  const Mesh<T, 3> cube = shuffled(kuhn_cube<T>());
  const DerivedMesh<T, 1, 3> wires = entities<1>(cube);
  const FunctionSpace<T, 3> V(cube, Family::Lagrange, 2);
  const auto u3 = [](const Eigen::Matrix<T, 3, 1>& p) { return p(0) * p(1) - T(0.5) * p(2) * p(2) + p(0) + T(1); };
  const Vector<T> x = interpolate(V, [&u3](PointsIn<T, 3> p, MatrixOut<T> v) {
    for (Index q = 0; q < p.cols(); ++q) v(0, q) = u3(p.col(q));
  });
  auto a = bilinear_form<T>(V, V, 4);
  a.add(Operator::value, Operator::value, wires);
  T expected = 0;
  const QuadratureRule<T, 1>& rule = quadrature<T, 1>(Shape::line, 5);
  for (Index c = 0; c < wires.mesh.num_cells(); ++c) {
    const Span<Index> nodes = wires.mesh.cell_nodes(c);
    const Eigen::Matrix<T, 3, 1> p = wires.mesh.nodes().col(nodes[0]);
    const Eigen::Matrix<T, 3, 1> q = wires.mesh.nodes().col(nodes[1]);
    for (int k = 0; k < rule.size(); ++k) {
      const T value = u3(p + rule.points()(0, k) * (q - p));
      expected += rule.weights()(k) * (q - p).norm() * value * value;
    }
  }
  EXPECT_NEAR(double(x.dot(dense(a) * x)), double(expected), 1e3 * double(matrix_tolerance<T>()));
  EXPECT_EQ(wires.mesh.num_cells(), 19);  // the edges of the cube and of its 6 tetrahedra

  // The vertices of a plane mesh: P2 functions are 1 at their vertex and 0 at the others, so the matrix is the
  // identity on the vertex DOFs, and the linear form gives f at the vertices.
  const Mesh<T, 2> plane = shuffled(triangle_grid<T>(2, 3, 1));
  const DerivedMesh<T, 0, 2> points = entities<0>(plane);
  const FunctionSpace<T, 2> W(plane, Family::Lagrange, 2);
  auto m = bilinear_form<T>(W, W, 2);
  m.add(Operator::value, Operator::value, points);
  auto f = linear_form<T>(W, 2);
  f.add(Operator::value, points, [](PointsIn<T, 2> p, MatrixOut<T> v) { v.row(0) = p.row(0) + 2 * p.row(1); });
  const Matrix<T> Mp = dense(m);
  const Matrix<T> F = dense(f);
  const PointMatrix<T, 2> dof_points = W.dof_points();
  int vertices = 0;
  for (Index j = 0; j < W.num_dofs(); ++j) {
    bool vertex = false;
    for (Index v = 0; v < plane.num_nodes(); ++v)
      vertex = vertex || (dof_points.col(j) - plane.nodes().col(v)).norm() < T(1e-5);
    vertices += vertex ? 1 : 0;
    EXPECT_NEAR(double(Mp(j, j)), vertex ? 1.0 : 0.0, 1e-5);
    EXPECT_NEAR(double(F(j, 0)), vertex ? double(dof_points(0, j) + 2 * dof_points(1, j)) : 0.0, 1e-4);
  }
  EXPECT_EQ(vertices, 12);
  EXPECT_NEAR(double(Mp.sum()), 12.0, 1e-4);

  // The ends of a line: a Robin term u(0)^2 + u(3)^2.
  const Mesh<T, 1> line = wire<T, 1>(3);
  const DerivedMesh<T, 0, 1> ends = boundary(line);
  const FunctionSpace<T, 1> L(line, Family::Lagrange, 2);
  auto robin = bilinear_form<T>(L, L, 2);
  robin.add(Operator::value, Operator::value, ends);
  const Vector<T> y = interpolate(L, [](PointsIn<T, 1> p, MatrixOut<T> v) { v.row(0) = p.row(0).array() + 2; });
  EXPECT_NEAR(double(y.dot(dense(robin) * y)), 4.0 + 25.0, 1e-4);
}

TYPED_TEST(AssemblyDomainsReal, RobinProblemIsExact) {
  using T = TypeParam;
  // -laplacian(u) = -4 on [0, 3] x [0, 2] with du/dn + u = g on the boundary, u = x^2 + y^2 in P2.
  Mesh<T, 2> mesh = shuffled(triangle_grid<T>(3, 2, 1));
  const DerivedMesh<T, 1, 2> gamma = boundary(mesh);
  const FunctionSpace<T, 2> V(mesh, Family::Lagrange, 2);
  auto a = bilinear_form<T>(V, V, 4);
  a.add(Operator::grad, Operator::grad, mesh).add(Operator::value, Operator::value, gamma);
  auto l = linear_form<T>(V, 4);
  l.add(Operator::value, mesh, T(-4)).add(Operator::value, gamma, [](PointsIn<T, 2> x, MatrixOut<T> g) {
    for (Index q = 0; q < x.cols(); ++q) {
      const T px = x(0, q);
      const T py = x(1, q);
      // The outward normal of the side of the point (the Gauss points are not at the corners).
      const T dn = px < T(1e-4) ? -2 * px : px > T(3 - 1e-4) ? 2 * px : py < T(1e-4) ? -2 * py : 2 * py;
      g(0, q) = dn + px * px + py * py;
    }
  });
  Eigen::SparseMatrix<T> A;
  Matrix<T> B;
  assemble(a, l, A, B);
  const Eigen::SimplicialLDLT<Eigen::SparseMatrix<T>> ldlt(A);
  const Vector<T> u = ldlt.solve(B).col(0);
  const Vector<T> exact = interpolate(V, [](PointsIn<T, 2> x, MatrixOut<T> v) {
    v.row(0) = x.row(0).array().square() + x.row(1).array().square();
  });
  EXPECT_LT(double((u - exact).cwiseAbs().maxCoeff()), (std::is_same_v<T, float> ? 1e-3 : 1e-10));

  // Terms on two derived meshes of one form, each on its own cells: two boundaries of the same mesh.
  const DerivedMesh<T, 1, 2> other = boundary(mesh);
  auto both = bilinear_form<T>(V, V, 4);
  both.add(Operator::value, Operator::value, gamma).add(Operator::grad, Operator::grad, other, T(3));
  auto first = bilinear_form<T>(V, V, 4);
  first.add(Operator::value, Operator::value, gamma);
  auto second = bilinear_form<T>(V, V, 4);
  second.add(Operator::grad, Operator::grad, other, T(3));
  EXPECT_LT(relative_difference(dense(both), Matrix<T>(dense(first) + dense(second))), matrix_tolerance<T>());

  // The pattern of a form on two meshes, every storage, and threads.
  Matrix<T> dense_a;
  assemble(a, dense_a);
  EXPECT_LT(relative_difference(Matrix<T>(A), dense_a), matrix_tolerance<T>());
  std::vector<Eigen::Triplet<T>> triplets;
  assemble(a, triplets);
  Eigen::SparseMatrix<T> from(A.rows(), A.cols());
  from.setFromTriplets(triplets.begin(), triplets.end());
  EXPECT_LT(relative_difference(Matrix<T>(from), dense_a), matrix_tolerance<T>());
  Eigen::SparseMatrix<T> one, three;
  Matrix<T> b1, b3;
  assemble(a, l, one, b1);
  AssemblyOptions options;
  options.threads = 3;
  assemble(a, l, three, b3, options);
  EXPECT_EQ(Matrix<T>(one), Matrix<T>(three));
  EXPECT_EQ(b1, b3);
}

TYPED_TEST(AssemblyDomainsReal, BoundaryOfASurface) {
  using T = TypeParam;
  // A flat surface in space and its boundary, lines in space: the same integrals as in the plane.
  const Mesh<T, 2> plane = shuffled(triangle_grid<T>(2, 2, 2));
  const Mesh<T, 2, 3> surface = lift<3>(plane);
  const DerivedMesh<T, 1, 2> plane_boundary = boundary(plane);
  const DerivedMesh<T, 1, 3> surface_boundary = boundary(surface);
  const FunctionSpace<T, 2> P(plane, Family::Lagrange, 2);
  const FunctionSpace<T, 2, 3> Q(surface, Family::Lagrange, 2);
  auto a = bilinear_form<T>(P, P, 4);
  a.add(Operator::value, Operator::value, plane_boundary).add(Operator::grad, Operator::value, plane_boundary,
                                                              Matrix<T>::Constant(2, 1, T(0.5)));
  auto b = bilinear_form<T>(Q, Q, 4);
  b.add(Operator::value, Operator::value, surface_boundary)
      .add(Operator::grad, Operator::value, surface_boundary, Matrix<T>::Constant(3, 1, T(0.5)));
  EXPECT_LT(relative_difference(dense(b), dense(a)), matrix_tolerance<T>());
  // The normal operators need lines in the plane or surfaces in space.
  const std::string message = error_of([&] { b.add(Operator::normal_derivative, Operator::value, surface_boundary); });
  EXPECT_TRUE(contains(message, "integrated on cells of dimension 1")) << message;
}

TYPED_TEST(AssemblyDomainsReal, Errors) {
  using T = TypeParam;
  Mesh<T, 2> mesh = triangle_grid<T>(2, 2, 1);
  const Mesh<T, 2> small = triangle_grid<T>(1, 1, 1);
  const Mesh<T, 2> other = triangle_grid<T>(3, 3, 1);
  const DerivedMesh<T, 1, 2> gamma = boundary(mesh);
  const DerivedMesh<T, 1, 2> large = boundary(other);  // 12 boundary cells, from cells up to 17
  const DerivedMesh<T, 2, 2> part = submesh(mesh, {0, 1});
  const FunctionSpace<T, 2> V(mesh, Family::Lagrange, 1);
  const FunctionSpace<T, 2> U(small, Family::Lagrange, 1);
  auto a = bilinear_form<T>(V, V, 2);
  std::string message = error_of([&] { a.add(Operator::value, Operator::value, part); });
  EXPECT_TRUE(contains(message, "which has cells of dimension 2, and cannot be on a mesh it derives from")) << message;
  message = error_of([&] { a.add(Operator::value, Operator::value, large); });
  EXPECT_TRUE(contains(message, "which the mesh of the space does not have (8 cells)")) << message;
  auto u = bilinear_form<T>(U, U, 2);
  message = error_of([&] { u.add(Operator::value, Operator::value, gamma); });
  EXPECT_TRUE(contains(message, "which the mesh of the space does not have (2 cells)")) << message;
  // A derived mesh that is not made by boundary() or entities().
  DerivedMesh<T, 1, 2> no_entities = boundary(mesh);
  no_entities.link.entity.clear();
  message = error_of([&] { a.add(Operator::value, Operator::value, no_entities); });
  EXPECT_TRUE(contains(message, "not made by boundary() or entities()")) << message;
  // A boundary of another mesh with the same ranges: the cells do not match, which assembly finds.
  const DerivedMesh<T, 1, 2> shifted_boundary = boundary(shuffled(triangle_grid<T>(2, 2, 1), 7));
  a.add(Operator::value, Operator::value, shifted_boundary);
  message = error_of([&] { dense(a); });
  EXPECT_FALSE(message.empty());
  // An operator that needs normals on points.
  const DerivedMesh<T, 0, 2> points = entities<0>(mesh);
  auto b = bilinear_form<T>(V, V, 2);
  message = error_of([&] { b.add(Operator::normal_derivative, Operator::value, points); });
  EXPECT_TRUE(contains(message, "integrated on cells of dimension 0")) << message;
}

}  // namespace
}  // namespace fe::test
