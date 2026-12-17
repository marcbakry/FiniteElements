// Tests of the coupling of finite elements in a volume (module 5) with boundary elements on its surface, whose matrix
// has sparse and hierarchical blocks: the method of Johnson and Nedelec for the Helmholtz equation, on few hexahedra of
// order 3 and on more of order 1, against an exact solution, the dense LU of the same matrix, and GMRES with a coarse
// decomposition.

#include <gtest/gtest.h>

#include <Eigen/LU>

#include <complex>
#include <cstdio>
#include <memory>
#include <vector>

#include "bem_test_helpers.hpp"
#include "fe/assembly/forms.hpp"
#include "fe/assembly/system.hpp"
#include "fe/bem/assemble.hpp"
#include "fe/linalg/decomposition.hpp"
#include "fe/linalg/gmres.hpp"
#include "test_meshes.hpp"

namespace fe {
namespace {

using C = std::complex<double>;
using Vector3 = Eigen::Vector3d;
constexpr auto val = Operator::value;

/// A wave of the inside, exp(i k d . x), or of the outside, exp(i k r) / (4 pi r) from a point of the inside, and its
/// gradient.
C inner(double k, const Vector3& x) { return std::exp(C(0, k * x.dot(Vector3(0.6, 0, 0.8)))); }
Eigen::Vector3cd inner_gradient(double k, const Vector3& x) { return C(0, k) * inner(k, x) * Vector3(0.6, 0, 0.8); }
C outer(double k, const Vector3& r) { return std::exp(C(0, k * r.norm())) / (4 * test::pi * r.norm()); }
Eigen::Vector3cd outer_gradient(double k, const Vector3& r) {
  return outer(k, r) * (C(0, k) - 1 / r.norm()) / r.norm() * r;
}

/// u in the volume, with the wavenumber ki, and outside, with ke: the traces w and dn u of the outside solution are
/// unknowns on the surface. The jumps of u and dn u are those of the two waves above, the exact solution. The
/// equations:
/// - (grad u, grad v) - ki^2 (u, v) - <dn u, v> = <jump of dn u, v>, for v in the volume;
/// - <w, q> - <u, q> = -<jump of u, q>;
/// - <(1/2 + K) w, m> + <V dn u, m> = 0, K with the normal out of the fluid outside.
struct Coupled {
  Coupled(const Mesh<double, 3>& mesh, int degree, const Vector3& source, const MatrixOptions& options)
      : surface(boundary(mesh)),
        u(mesh, Family::Lagrange, degree),
        w(surface.mesh, Family::Lagrange, degree),
        flux(surface.mesh, Family::DG, degree - 1) {
    const double ki = 1.3, ke = 0.9;
    const int rule = 2 * degree + 2;
    System<double, 3> system;
    system.add(u), system.add(w), system.add(flux);
    auto a = bilinear_form<C>(u, u, rule);
    auto c = bilinear_form<C>(u, flux, rule);
    auto t = bilinear_form<C>(w, u, rule);
    auto m = bilinear_form<C>(w, w, rule);
    a.add(Operator::grad, Operator::grad, mesh).add(val, val, mesh, C(-ki * ki));
    c.add(val, val, surface, C(-1));
    t.add(val, val, surface, C(-1));
    m.add(val, val, surface.mesh);
    auto f = linear_form<C>(u, rule);
    auto g = linear_form<C>(w, rule);
    f.add_boundary([&](const auto& cell, MatrixOut<C> b) {
      const auto phi = cell.test.bf();
      const auto weights = cell.test.weights();
      for (int q = 0; q < cell.test.num_points(); ++q) {
        const Vector3 x = cell.test.points().col(q), n = cell.test.normals().col(q);
        const C jump = n.cast<C>().dot(inner_gradient(ki, x) - outer_gradient(ke, x - source));
        b.col(0) += (weights(q) * jump) * phi[q].col(0);
      }
    });
    g.add(val, surface.mesh, [&](PointsIn<double, 3> x, MatrixOut<C> values) {
      for (Index q = 0; q < x.cols(); ++q) values(0, q) = -(inner(ki, x.col(q)) - outer(ke, x.col(q) - source));
    });
    std::vector<Eigen::SparseMatrix<C>> blocks;
    assemble(system, {a, c, t, m}, {f, g}, blocks, b);
    const std::vector<Index> sizes = {u.num_dofs(), w.num_dofs(), flux.num_dofs()};
    A = BlockMatrix<C>(sizes, sizes);
    A.put(0, 0, std::move(blocks[0]));
    A.put(0, 2, std::move(blocks[2]));
    A.put(1, 0, std::move(blocks[3]));
    A.put(1, 1, std::move(blocks[4]));

    const auto fluid = [](int id, double k) { return Medium<C>::acoustic(id, 1, 2 * test::pi / k, 1); };
    const BemModel<double, 3> model({fluid(0, ke), fluid(1, ki)}, {{&surface.mesh, 1, 0}});
    auto V = boundary_operator<C>(model, {{&flux}}), K = boundary_operator<C>(model, {{&flux}}, {{&w}});
    V.add(0, val, 0, val, Side::outside, helmholtz());
    K.add(0, val, 0, val, Side::outside, helmholtz(KernelPart::normal_y)).add_local(0, val, 0, val, C(0.5));
    HMatrix<C> single, with_double;
    assemble(V, single, options);
    assemble(K, with_double, options);
    A.put(2, 2, std::move(single));
    A.put(2, 1, std::move(with_double));
    A.set_clusters(0, std::make_shared<const ClusterTree<double>>(u.dof_points(), options.clusters));

    exact.resize(u.num_dofs());
    const auto x = u.dof_points();
    for (Index i = 0; i < x.cols(); ++i) exact(i) = inner(ki, x.col(i));
    exact_trace.resize(w.num_dofs());
    const auto y = w.dof_points();
    for (Index i = 0; i < y.cols(); ++i) exact_trace(i) = outer(ke, y.col(i) - source);
  }

  DerivedMesh<double, 2, 3> surface;
  FunctionSpace<double, 3> u;
  FunctionSpace<double, 2, 3> w, flux;
  BlockMatrix<C> A;
  Matrix<C> b;
  Vector<C> exact, exact_trace;  ///< u and w at the points of their functions
};

TEST(BemCoupling, FiniteAndBoundaryElements) {
  for (const bool curved : {true, false}) {
    // Eight curved hexahedra of order 3 with functions of degree 3, and 216 cubes with functions of degree 1.
    Mesh<double, 3> mesh = curved ? test::hex_grid<double>(2, 3) : test::hex_grid<double>(6, 1);
    mesh.nodes() *= curved ? 0.5 : 1.0 / 6;
    if (curved) test::bend(mesh);
    MatrixOptions options;
    options.threads = 8;
    options.clusters.leaf_size = 16;
    options.hierarchical.tolerance = 1e-6;
    const Coupled p(mesh, curved ? 3 : 1, Vector3(0.6, 0.5, 0.45), options);
    EXPECT_EQ(p.A.format(0, 0), Format::sparse);
    const Matrix<C> dense = [&] {
      Matrix<C> a(p.A.rows(), p.A.cols());
      p.A.multiply(1, Matrix<C>::Identity(a.rows(), a.cols()), 0, a, 8);
      return a;
    }();
    const Matrix<C> expected = dense.partialPivLu().solve(p.b);
    const auto error = [](const auto& x, const auto& y) { return (x - y).norm() / y.norm(); };
    // The solution of the problem, and that of the matrix.
    const Index n = p.u.num_dofs();
    Matrix<C> x = p.b;
    Decomposition<C>(p.A.copy(), Factorization::lu, options).solve(x, 8);
    std::printf("%s: %d + %d + %d unknowns, error %.1e inside and %.1e on the surface, H-LU %.1e\n",
                curved ? "order 3" : "order 1", int(n), int(p.w.num_dofs()), int(p.flux.num_dofs()),
                error(x.col(0).head(n), p.exact), error(x.col(0).segment(n, p.w.num_dofs()), p.exact_trace),
                error(x, expected));
    EXPECT_LT(error(x.col(0).head(n), p.exact), curved ? 1e-3 : 1e-2);
    EXPECT_LT(error(x.col(0).segment(n, p.w.num_dofs()), p.exact_trace), curved ? 2e-2 : 5e-2);
    EXPECT_LT(error(x, expected), 1e-4);
    // GMRES on the sparse and hierarchical blocks, with a decomposition at 1e-2.
    options.hierarchical.tolerance = 1e-2;
    const Decomposition<C> coarse(p.A.copy(), Factorization::lu, options);
    GmresOptions iterations;
    iterations.tolerance = 1e-10;
    iterations.threads = 8;
    Matrix<C> y = Matrix<C>::Zero(x.rows(), 1);
    const auto result = gmres(p.A, p.b, y, &coarse, iterations);
    std::printf("  GMRES: %d iterations\n", result[0].iterations);
    EXPECT_TRUE(result[0].converged);
    EXPECT_LE(result[0].iterations, 20);
    EXPECT_LT(error(y, expected), 1e-6);
  }
}

TEST(BemCoupling, BlocksThatAnOperatorCannotFill) {
  // The assembly of an operator leaves the sparse blocks that it does not reach, and refuses to add into one.
  const auto mesh = test::sphere<double>(1, 1);
  const FunctionSpace<double, 2, 3> p0(mesh, Family::DG, 0), p1(mesh, Family::Lagrange, 1);
  const auto fluid = [](int id) { return Medium<double>::acoustic(id, 1, 1, 1); };
  const BemModel<double, 3, Medium<double>> model({fluid(0), fluid(1)}, {{&mesh, 1, 0}});
  auto op = boundary_operator<double>(model, {{&p1}, {&p0}});
  op.add(1, val, 1, val, Side::outside, laplace());
  const Index m = p1.num_dofs(), n = p0.num_dofs();
  BlockMatrix<double> A({m, n}, {m, n});
  Eigen::SparseMatrix<double> identity(m, m);
  identity.setIdentity();
  A.put(0, 0, std::move(identity));
  assemble(op, A, {Format::hierarchical});
  EXPECT_EQ(A.format(0, 0), Format::sparse);
  EXPECT_EQ(A.sparse(0, 0).nonZeros(), m);
  EXPECT_EQ(A.format(1, 1), Format::hierarchical);
  A.put(1, 1, Eigen::SparseMatrix<double>(n, n));
  EXPECT_THROW(assemble(op, A, {Format::hierarchical}), std::invalid_argument);
  EXPECT_THROW(assemble(op, A, {Format::sparse}), std::invalid_argument);
  A.put(1, 1, std::shared_ptr<const MatrixGenerator<double>>());
  EXPECT_THROW(assemble(op, A, {Format::sparse}), std::invalid_argument);
}

}  // namespace
}  // namespace fe
