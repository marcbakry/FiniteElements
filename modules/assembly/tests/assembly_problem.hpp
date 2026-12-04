#pragma once
// The system shared by the tests of the storages and of the constraints (module 5): a non-symmetric form on a product,
// with couplings across the interior facets, and a linear form of two columns.

#include <type_traits>

#include "assembly_test_helpers.hpp"

namespace fe::test {

/// i in the complex types, 0.5 in the real ones.
template <class S>
S unit() {
  if constexpr (std::is_same_v<S, Real<S>>)
    return S(0.5);
  else
    return S(0, 1);
}

/// A non-symmetric form on a product of a P2 velocity (2 copies) and a DG1 pressure, numbered by node: a viscous term, a
/// convection with a varying velocity, the coupling with the pressure, and a penalty on the jumps of the pressure (its
/// couplings across the interior facets enter the pattern).
template <class S>
struct Problem {
  using T = Real<S>;
  Mesh<T, 2> mesh;
  FunctionSpace<T, 2> p2, dg;
  ProductSpace<T, 2> product;
  BilinearForm<S, ProductSpace<T, 2>, ProductSpace<T, 2>> a;
  LinearForm<S, ProductSpace<T, 2>> l;

  explicit Problem(int n = 2)
      : mesh(bent(triangle_grid<T>(n, n, 2))),
        p2(mesh, Family::Lagrange, 2),
        dg(mesh, Family::DG, 1),
        product({{&p2, 2}, {&dg, 1}}, Numbering::by_node),
        a(product, product, 4),
        l(product, 4, 2) {
    a.add(0, Operator::grad, 0, Operator::grad, mesh, S(1) + unit<S>())
        .add(0, Operator::value, 0, Operator::grad, mesh, material_rows<S, 2>(varying_matrix<S, 2>(2, 4)))
        .add(0, Operator::div, 1, Operator::value, mesh, S(-1))
        .add(1, Operator::value, 0, Operator::div, mesh, S(1));
    a.add_interior([](const auto& c, MatrixOut<S> local) {
      const auto& p = c.test.field(1);
      const auto& q = c.test_across->field(1);
      const int first = c.test.row(1);
      const int across = c.test.size() + c.test_across->row(1);
      const auto phi = p.bf();
      const auto psi = q.bf();
      const auto w = p.weights();
      for (int k = 0; k < p.num_points(); ++k) {
        const Matrix<S> u = phi[k].col(0).template cast<S>();
        const Matrix<S> v = psi[k].col(0).template cast<S>();
        local.block(first, first, u.rows(), u.rows()) += S(w(k)) * u * u.transpose();
        local.block(first, across, u.rows(), v.rows()) -= S(w(k)) * u * v.transpose();
        local.block(across, first, v.rows(), u.rows()) -= S(w(k)) * v * u.transpose();
        local.block(across, across, v.rows(), v.rows()) += S(w(k)) * v * v.transpose();
      }
    });
    l.add(0, Operator::value, mesh, material_rows<S, 2>(varying_matrix<S, 2>(2, 1)), {}, 0)
        .add(1, Operator::value, mesh, unit<S>(), {}, 1);
    l.add_boundary(reference_load<S, 2>(0, Operator::value, varying_matrix<S, 2>(2, 1, 3), 1));
  }
  static Mesh<T, 2> bent(Mesh<T, 2> m) {
    fe::test::bend(m);
    return m;
  }
};

}  // namespace fe::test
