#pragma once
// Checks shared by the tests of the elements of module 1.

#include <gtest/gtest.h>

#include <Eigen/Dense>

#include <array>
#include <cmath>
#include <set>
#include <string>
#include <type_traits>
#include <vector>

#include "fe/elements/derivative_matrix.hpp"
#include "fe/elements/scalar_element.hpp"
#include "fe/elements/vector_elements.hpp"
#include "fe/reference/orientation.hpp"
#include "fe/reference/quadrature.hpp"
#include "fe_test_helpers.hpp"

namespace fe::test {

/// Tolerance of the element tests, growing with the order.
template <class T>
T element_tolerance(int order) {
  return std::is_same_v<T, float> ? T(2e-3) * T(1 + order) : T(1e-10) * T(1 + order * order);
}

/// Points inside a reference element (those of a quadrature rule), Dim x n.
template <class T, int Dim>
PointMatrix<T, Dim> sample_points(Shape shape) {
  return quadrature<T, Dim>(shape, 5).points();
}

/// Monomials x^a y^b z^c of total degree <= p (dimension dim).
inline std::vector<std::array<int, 3>> total_degree_monomials(int dim, int p) {
  std::vector<std::array<int, 3>> m;
  for (int c = 0; c <= (dim >= 3 ? p : 0); ++c)
    for (int b = 0; b <= (dim >= 2 ? p - c : 0); ++b)
      for (int a = 0; a <= (dim >= 1 ? p - b - c : 0); ++a) m.push_back({a, b, c});
  return m;
}

/// Monomials of the serendipity space S_p: superlinear degree (degree in the variables of exponent >= 2) <= p.
inline std::vector<std::array<int, 3>> serendipity_monomials(int dim, int p) {
  std::vector<std::array<int, 3>> m;
  for (const auto& e : total_degree_monomials(dim, p + dim)) {
    int superlinear = 0;
    for (int v : e)
      if (v >= 2) superlinear += v;
    if (superlinear <= p) m.push_back(e);
  }
  return m;
}

/// Monomials of the prism space: x^a y^b z^c with a + b <= p and c <= p.
inline std::vector<std::array<int, 3>> prism_monomials(int p) {
  std::vector<std::array<int, 3>> m;
  for (int c = 0; c <= p; ++c)
    for (int b = 0; b <= p; ++b)
      for (int a = 0; a + b <= p; ++a) m.push_back({a, b, c});
  return m;
}

/// Monomials with degree <= p[d] in direction d.
inline std::vector<std::array<int, 3>> tensor_monomials(int dim, std::array<int, 3> p) {
  for (int d = dim; d < 3; ++d) p[static_cast<std::size_t>(d)] = 0;
  std::vector<std::array<int, 3>> m;
  for (int c = 0; c <= p[2]; ++c)
    for (int b = 0; b <= p[1]; ++b)
      for (int a = 0; a <= p[0]; ++a) m.push_back({a, b, c});
  return m;
}

template <class T, int Dim>
T monomial(const Eigen::Matrix<T, Dim, 1>& x, const std::array<int, 3>& m) {
  T v = T(1);
  for (int d = 0; d < Dim; ++d) v *= std::pow(x(d), T(m[static_cast<std::size_t>(d)]));
  return v;
}

/// Every DOF is owned by exactly one sub-entity.
template <class Element>
void check_entity_dofs(const Element& e, int dim) {
  std::vector<int> count(static_cast<std::size_t>(e.size()), 0);
  for (int d = 0; d <= dim; ++d) {
    int n = 0;
    while (true) {
      bool exists = true;
      try {
        for (int i : e.entity_dofs(d, n)) ++count[static_cast<std::size_t>(i)];
      } catch (const std::invalid_argument&) {
        exists = false;
      }
      if (!exists) break;
      ++n;
    }
  }
  for (int c : count) EXPECT_EQ(c, 1);
}

/// The DOFs of the basis functions are the identity.
template <class T, class Element>
void check_duality(const Element& e, int order) {
  const Matrix<T> values = e.bf(e.interpolation_points());
  const Matrix<T> dofs = e.interpolation_matrix() * values.transpose();
  const T error = (dofs - Matrix<T>::Identity(e.size(), e.size())).cwiseAbs().maxCoeff();
  EXPECT_LT(error, element_tolerance<T>(order)) << "duality error " << error;
}

/// Gradient, partial derivatives, Hessian and Laplacian are consistent, and match finite differences (double).
template <class T, int Dim>
void check_scalar_derivatives(const ScalarElement<T, Dim>& e, int order) {
  if constexpr (Dim > 0) {
    const PointMatrix<T, Dim> x = sample_points<T, Dim>(e.shape());
    const Eigen::Index n = x.cols();
    const Matrix<T> v = e.bf(x), g = e.grad_bf(x), h = e.hessian_bf(x), lap = e.laplacian_bf(x);
    for (int a = 0; a < Dim; ++a) {
      const Matrix<T> pa = e.partial_bf(a, x);
      for (Eigen::Index q = 0; q < n; ++q) EXPECT_EQ((pa.col(q) - g.col(Dim * q + a)).cwiseAbs().maxCoeff(), T(0));
    }
    const T scale = std::max(T(1), h.cwiseAbs().maxCoeff());
    for (Eigen::Index q = 0; q < n; ++q) {
      Vector<T> trace = Vector<T>::Zero(e.size());
      for (int a = 0; a < Dim; ++a) {
        trace += h.col(Dim * Dim * q + Dim * a + a);
        for (int b = 0; b < Dim; ++b)
          EXPECT_LE((h.col(Dim * Dim * q + Dim * a + b) - h.col(Dim * Dim * q + Dim * b + a)).cwiseAbs().maxCoeff(),
                    element_tolerance<T>(order) * scale);
      }
      EXPECT_LE((trace - lap.col(q)).cwiseAbs().maxCoeff(), element_tolerance<T>(order) * scale);
    }
    if constexpr (std::is_same_v<T, double>) {
      const T step = 1e-6;
      const T gscale = std::max(T(1), g.cwiseAbs().maxCoeff());
      for (int a = 0; a < Dim; ++a) {
        PointMatrix<T, Dim> plus = x, minus = x;
        plus.row(a).array() += step;
        minus.row(a).array() -= step;
        const Matrix<T> dv = (e.bf(plus) - e.bf(minus)) / (2 * step);
        const Matrix<T> dg = (e.grad_bf(plus) - e.grad_bf(minus)) / (2 * step);
        for (Eigen::Index q = 0; q < n; ++q) {
          EXPECT_LE((dv.col(q) - g.col(Dim * q + a)).cwiseAbs().maxCoeff(), 1e-6 * gscale) << "gradient " << a;
          for (int b = 0; b < Dim; ++b)
            EXPECT_LE((dg.col(Dim * q + b) - h.col(Dim * Dim * q + Dim * a + b)).cwiseAbs().maxCoeff(), 1e-4 * scale)
                << "hessian " << a << " " << b;
        }
      }
    }
    (void)v;
  }
}

/// Interpolating a polynomial of the space gives it back.
template <class T, int Dim>
void check_reproduction(const ScalarElement<T, Dim>& e, const std::vector<std::array<int, 3>>& monomials, int order) {
  const PointMatrix<T, Dim>& X = e.interpolation_points();
  const PointMatrix<T, Dim> x = sample_points<T, Dim>(e.shape());
  const Matrix<T> phi = e.bf(x);
  for (const auto& m : monomials) {
    Vector<T> f(X.cols());
    for (Eigen::Index q = 0; q < X.cols(); ++q) f(q) = monomial<T, Dim>(X.col(q), m);
    const Vector<T> dofs = e.interpolation_matrix() * f;
    const Vector<T> u = phi.transpose() * dofs;
    for (Eigen::Index q = 0; q < x.cols(); ++q)
      EXPECT_NEAR(u(q), (monomial<T, Dim>(x.col(q), m)), element_tolerance<T>(order))
          << "monomial " << m[0] << " " << m[1] << " " << m[2];
  }
}

/// The restriction of the basis to each sub-entity of dimension EDim is the basis of the trace element on the
/// selected DOFs, and zero elsewhere.
template <class T, int Dim, int EDim>
void check_scalar_traces(const ScalarElement<T, Dim>& e, int order) {
  if constexpr (EDim < Dim) {
    const auto& reference = reference_element<T, Dim>(e.shape());
    for (int i = 0; i < reference.num_entities(EDim); ++i) {
      SCOPED_TRACE("trace on sub-entity " + std::to_string(EDim) + " " + std::to_string(i));
      const Trace& trace = e.trace(EDim, i);
      const ScalarElement<T, EDim> element(trace.element);
      ASSERT_EQ(static_cast<int>(trace.dofs.size()), element.size());
      const auto& map = reference.template entity_map<EDim>(i);
      const PointMatrix<T, EDim> xi = sample_points<T, EDim>(element.shape());
      PointMatrix<T, Dim> x(Dim, xi.cols());
      for (Eigen::Index q = 0; q < xi.cols(); ++q) {
        x.col(q) = map.origin;
        if constexpr (EDim > 0) x.col(q) += map.jacobian * xi.col(q);
      }
      Matrix<T> volume = e.bf(x);
      const Matrix<T> restricted = element.bf(xi);
      for (int k = 0; k < element.size(); ++k) {
        EXPECT_LT((volume.row(trace.dofs[static_cast<std::size_t>(k)]) - restricted.row(k)).cwiseAbs().maxCoeff(),
                  element_tolerance<T>(order));
        volume.row(trace.dofs[static_cast<std::size_t>(k)]).setZero();
      }
      EXPECT_LT(volume.cwiseAbs().maxCoeff(), element_tolerance<T>(order));
    }
    check_scalar_traces<T, Dim, EDim + 1>(e, order);
  }
}

/// Lagrange: after the transformation of orientation o, the owned functions of a sub-entity are 1 at the nodes of
/// the trace element taken in the canonical orientation.
template <class T, int Dim, int EDim>
void check_lagrange_transformations(const ScalarElement<T, Dim>& e, int order) {
  if constexpr (EDim >= 1 && EDim < Dim) {
    const auto& reference = reference_element<T, Dim>(e.shape());
    for (int i = 0; i < reference.num_entities(EDim); ++i) {
      const Indices owned = e.entity_dofs(EDim, i);
      if (owned.size() == 0) continue;
      const ScalarElement<T, EDim> trace(e.trace(EDim, i).element);
      const Indices interior = trace.entity_dofs(EDim, 0);
      ASSERT_EQ(interior.size(), owned.size());
      const Shape shape = reference.entity_shape(EDim, i);
      const auto& map = reference.template entity_map<EDim>(i);
      for (int o = 0; o < num_orientations(shape); ++o) {
        const auto& orientation = orientation_map<T, EDim>(shape, o);
        if (!trace.orders().isotropic() && orientation.jacobian(0, 0) == T(0)) {
          EXPECT_THROW(e.dof_transformation(EDim, i, o), std::invalid_argument);
          continue;
        }
        const Eigen::Matrix<T, EDim, EDim> inverse = orientation.jacobian.inverse();
        PointMatrix<T, Dim> x(Dim, owned.size());
        for (int a = 0; a < owned.size(); ++a) {
          const Eigen::Matrix<T, EDim, 1> eta = trace.dof_points().col(interior[a]);
          const Eigen::Matrix<T, EDim, 1> xi = inverse * (eta - orientation.origin);
          x.col(a) = map.origin + map.jacobian * xi;
        }
        const Matrix<T> values = e.bf(x);
        Matrix<T> owned_values(owned.size(), owned.size());
        for (int b = 0; b < owned.size(); ++b) owned_values.row(b) = values.row(owned[b]);
        const Matrix<T> transformed = e.dof_transformation(EDim, i, o) * owned_values;
        EXPECT_TRUE(near_identity(transformed, element_tolerance<T>(order)))
            << "sub-entity " << i << ", orientation " << o << ", error "
            << (transformed - Matrix<T>::Identity(owned.size(), owned.size())).cwiseAbs().maxCoeff() << ", "
            << detail::name(e.family()) << " order " << order;
      }
    }
    check_lagrange_transformations<T, Dim, EDim + 1>(e, order);
  }
}

/// lexicographic_order() is a permutation that sorts the DOF points with the first coordinate fastest.
template <class T, int Dim>
void check_lexicographic(const ScalarElement<T, Dim>& e) {
  const Indices order = e.lexicographic_order();
  if (order.size() == 0 || e.family() == Family::DG) return;  // DG: modal basis, every DOF at the centroid
  ASSERT_EQ(order.size(), e.size());
  std::set<int> seen(order.begin(), order.end());
  EXPECT_EQ(static_cast<int>(seen.size()), e.size());
  for (int l = 1; l < order.size(); ++l) {
    const auto a = e.dof_points().col(order[l - 1]), b = e.dof_points().col(order[l]);
    bool before = false;
    for (int d = Dim - 1; d >= 0; --d)
      if (a(d) != b(d)) {
        before = a(d) < b(d);
        break;
      }
    EXPECT_TRUE(before) << "lexicographic position " << l;
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Vector elements
// ---------------------------------------------------------------------------------------------------------------

/// Vector monomials e_c x^a y^b z^c of total degree <= p (simplices) or of degree <= p[d] in each direction.
inline std::vector<std::array<int, 4>> vector_monomials(int dim, const std::vector<std::array<int, 3>>& scalar) {
  std::vector<std::array<int, 4>> m;
  for (int c = 0; c < dim; ++c)
    for (const auto& s : scalar) m.push_back({s[0], s[1], s[2], c});
  return m;
}

/// Divergence or curl against finite differences of the values (double).
template <class T, int Dim, class Element>
void check_vector_derivatives(const Element& e, int order) {
  if constexpr (std::is_same_v<T, double>) {
    const PointMatrix<T, Dim> x = sample_points<T, Dim>(e.shape());
    const Eigen::Index n = x.cols();
    constexpr bool hdiv = std::is_same_v<Element, HdivElement<T, Dim>>;
    Matrix<T> d;
    if constexpr (hdiv)
      d = e.div_bf(x);
    else
      d = e.curl_bf(x);
    const T step = 1e-6;
    std::array<Matrix<T>, 3> derivative;  // derivative[a](i, Dim q + c) = d u_c / d x_a
    for (int a = 0; a < Dim; ++a) {
      PointMatrix<T, Dim> plus = x, minus = x;
      plus.row(a).array() += step;
      minus.row(a).array() -= step;
      derivative[static_cast<std::size_t>(a)] = (e.bf(plus) - e.bf(minus)) / (2 * step);
    }
    const T scale = std::max(T(1), d.cwiseAbs().maxCoeff());
    for (Eigen::Index q = 0; q < n; ++q) {
      const auto du = [&](int a, int c) { return derivative[static_cast<std::size_t>(a)].col(Dim * q + c); };
      if (hdiv) {
        Vector<T> div = Vector<T>::Zero(e.size());
        for (int a = 0; a < Dim; ++a) div += du(a, a);
        EXPECT_LE((div - d.col(q)).cwiseAbs().maxCoeff(), 1e-6 * scale) << "divergence";
      } else if constexpr (Dim == 2) {
        EXPECT_LE((du(0, 1) - du(1, 0) - d.col(q)).cwiseAbs().maxCoeff(), 1e-6 * scale) << "curl";
      } else {
        EXPECT_LE((du(1, 2) - du(2, 1) - d.col(3 * q)).cwiseAbs().maxCoeff(), 1e-6 * scale) << "curl x";
        EXPECT_LE((du(2, 0) - du(0, 2) - d.col(3 * q + 1)).cwiseAbs().maxCoeff(), 1e-6 * scale) << "curl y";
        EXPECT_LE((du(0, 1) - du(1, 0) - d.col(3 * q + 2)).cwiseAbs().maxCoeff(), 1e-6 * scale) << "curl z";
      }
    }
  }
  (void)order;
}

/// Interpolating a vector polynomial of the space gives it back.
template <class T, int Dim, class Element>
void check_vector_reproduction(const Element& e, const std::vector<std::array<int, 4>>& monomials, int order) {
  const PointMatrix<T, Dim>& X = e.interpolation_points();
  const PointMatrix<T, Dim> x = sample_points<T, Dim>(e.shape());
  const Matrix<T> phi = e.bf(x);
  for (const auto& m : monomials) {
    const std::array<int, 3> s{m[0], m[1], m[2]};
    Vector<T> f = Vector<T>::Zero(Dim * X.cols());
    for (Eigen::Index q = 0; q < X.cols(); ++q) f(Dim * q + m[3]) = monomial<T, Dim>(X.col(q), s);
    const Vector<T> dofs = e.interpolation_matrix() * f;
    const Vector<T> u = phi.transpose() * dofs;
    for (Eigen::Index q = 0; q < x.cols(); ++q)
      for (int c = 0; c < Dim; ++c) {
        const T expected = c == m[3] ? monomial<T, Dim>(x.col(q), s) : T(0);
        EXPECT_NEAR(u(Dim * q + c), expected, element_tolerance<T>(order))
            << "monomial " << m[0] << " " << m[1] << " " << m[2] << " in component " << m[3];
      }
  }
}

/// Interpolating a vector field of the space, given as a function of the point, gives it back.
template <class T, int Dim, class Element, class Field>
void check_field_reproduction(const Element& e, const Field& field, int order) {
  using Point = Eigen::Matrix<T, Dim, 1>;
  const PointMatrix<T, Dim>& X = e.interpolation_points();
  const PointMatrix<T, Dim> x = sample_points<T, Dim>(e.shape());
  Vector<T> f(Dim * X.cols());
  for (Eigen::Index q = 0; q < X.cols(); ++q) f.template segment<Dim>(Dim * q) = field(Point(X.col(q)));
  const Vector<T> u = e.bf(x).transpose() * (e.interpolation_matrix() * f);
  for (Eigen::Index q = 0; q < x.cols(); ++q) {
    const Point expected = field(Point(x.col(q)));
    for (int c = 0; c < Dim; ++c) EXPECT_NEAR(u(Dim * q + c), expected(c), element_tolerance<T>(order)) << "component " << c;
  }
}

/// Trace of the volume functions on sub-entity (EDim, i) at reference points xi of the sub-entity: normal component
/// (H(div) facets), tangential component (H(curl) edges), or tangential field pulled back (H(curl) faces).
template <class T, int Dim, int EDim, class Element>
Matrix<T> vector_trace(const Element& e, int i, const PointMatrix<T, EDim>& xi, bool scalar_trace) {
  const auto& reference = reference_element<T, Dim>(e.shape());
  const auto& map = reference.template entity_map<EDim>(i);
  PointMatrix<T, Dim> x(Dim, xi.cols());
  for (Eigen::Index q = 0; q < xi.cols(); ++q) x.col(q) = map.origin + map.jacobian * xi.col(q);
  const Matrix<T> u = e.bf(x);
  if (scalar_trace) {
    Eigen::Matrix<T, Dim, 1> direction;
    if (detail::is_hdiv(e.family()))
      direction = reference.facet_normal(i);
    else
      direction = map.jacobian.col(0);
    Matrix<T> g(e.size(), xi.cols());
    for (Eigen::Index q = 0; q < xi.cols(); ++q) g.col(q) = u.middleCols(Dim * q, Dim) * direction;
    return g;
  }
  Matrix<T> h(e.size(), EDim * xi.cols());
  for (Eigen::Index q = 0; q < xi.cols(); ++q) h.middleCols(EDim * q, EDim) = u.middleCols(Dim * q, Dim) * map.jacobian;
  return h;
}

/// The trace of the volume basis is the trace element's basis on the selected DOFs and zero elsewhere.
template <class T, int Dim, int EDim, class Element>
void check_vector_traces(const Element& e, int order) {
  if constexpr (EDim >= 1 && EDim < Dim) {
    const auto& reference = reference_element<T, Dim>(e.shape());
    const bool hdiv = detail::is_hdiv(e.family());
    if (!(hdiv && EDim != Dim - 1)) {
      for (int i = 0; i < reference.num_entities(EDim); ++i) {
        SCOPED_TRACE("trace on sub-entity " + std::to_string(EDim) + " " + std::to_string(i));
        const Trace& trace = e.trace(EDim, i);
        const bool scalar = detail::is_scalar(trace.element.family);
        const PointMatrix<T, EDim> xi = sample_points<T, EDim>(trace.element.shape);
        Matrix<T> volume = vector_trace<T, Dim, EDim>(e, i, xi, scalar);
        Matrix<T> restricted;
        if (scalar) {
          restricted = ScalarElement<T, EDim>(trace.element).bf(xi);
        } else if constexpr (EDim >= 2) {
          restricted = HcurlElement<T, EDim>(trace.element).bf(xi);
        }
        ASSERT_EQ(restricted.rows(), static_cast<Eigen::Index>(trace.dofs.size()));
        for (std::size_t k = 0; k < trace.dofs.size(); ++k) {
          EXPECT_LT((volume.row(trace.dofs[k]) - restricted.row(static_cast<Eigen::Index>(k))).cwiseAbs().maxCoeff(),
                    element_tolerance<T>(order));
          volume.row(trace.dofs[k]).setZero();
        }
        EXPECT_LT(volume.cwiseAbs().maxCoeff(), element_tolerance<T>(order));
      }
    } else {
      EXPECT_THROW(e.trace(EDim, 0), std::invalid_argument);
    }
    check_vector_traces<T, Dim, EDim + 1>(e, order);
  }
}

/// After the transformation of orientation o, the owned functions of a sub-entity are dual to the DOFs of the trace
/// element taken in the canonical orientation (computed here from the public evaluation functions).
template <class T, int Dim, int EDim, class Element>
void check_vector_transformations(const Element& e, int order) {
  if constexpr (EDim >= 1 && EDim < Dim) {
    const auto& reference = reference_element<T, Dim>(e.shape());
    for (int i = 0; i < reference.num_entities(EDim); ++i) {
      const Indices owned = e.entity_dofs(EDim, i);
      if (owned.size() == 0) continue;
      const Trace& trace = e.trace(EDim, i);
      const bool scalar = detail::is_scalar(trace.element.family);
      PointMatrix<T, EDim> X;
      Matrix<T> I;
      Indices interior;
      if (scalar) {
        const ScalarElement<T, EDim> te(trace.element);
        X = te.interpolation_points();
        I = te.interpolation_matrix();
        interior = te.entity_dofs(EDim, 0);
      } else if constexpr (EDim >= 2) {
        const HcurlElement<T, EDim> te(trace.element);
        X = te.interpolation_points();
        I = te.interpolation_matrix();
        interior = te.entity_dofs(EDim, 0);
      }
      ASSERT_EQ(interior.size(), owned.size());
      const Shape shape = reference.entity_shape(EDim, i);
      for (int o = 0; o < num_orientations(shape); ++o) {
        const auto& orientation = orientation_map<T, EDim>(shape, o);
        if (!trace.element.orders.isotropic() && orientation.jacobian(0, 0) == T(0)) {
          EXPECT_THROW(e.dof_transformation(EDim, i, o), std::invalid_argument);
          continue;
        }
        const Eigen::Matrix<T, EDim, EDim> g = orientation.jacobian.inverse();
        const Eigen::Matrix<T, EDim, 1> shift = g * orientation.origin;
        PointMatrix<T, EDim> y(EDim, X.cols());
        for (Eigen::Index q = 0; q < X.cols(); ++q) y.col(q) = g * X.col(q) - shift;
        Matrix<T> values;
        if constexpr (std::is_same_v<Element, ScalarElement<T, Dim>>) {
          const auto& map = reference.template entity_map<EDim>(i);
          PointMatrix<T, Dim> x(Dim, y.cols());
          for (Eigen::Index q = 0; q < y.cols(); ++q) x.col(q) = map.origin + map.jacobian * y.col(q);
          values = e.bf(x);
        } else {
          values = vector_trace<T, Dim, EDim>(e, i, y, scalar);
          if (scalar) {
            values *= g.determinant();
          } else {
            for (Eigen::Index q = 0; q < y.cols(); ++q) values.middleCols(EDim * q, EDim) = (values.middleCols(EDim * q, EDim) * g).eval();
          }
        }
        Matrix<T> c(owned.size(), owned.size());  // canonical DOF a of owned function b
        for (int a = 0; a < owned.size(); ++a)
          for (int b = 0; b < owned.size(); ++b) c(a, b) = I.row(interior[a]).dot(values.row(owned[b]));
        const Matrix<T> product = e.dof_transformation(EDim, i, o) * c.transpose();
        EXPECT_TRUE(near_identity(product, element_tolerance<T>(order)))
            << "sub-entity " << EDim << " " << i << ", orientation " << o << ", error "
            << (product - Matrix<T>::Identity(owned.size(), owned.size())).cwiseAbs().maxCoeff();
      }
    }
    check_vector_transformations<T, Dim, EDim + 1>(e, order);
  }
}

/// The DOFs of a facet (H(div)) or an edge (H(curl)) have the scaled facet normal or edge vector as direction.
template <class T, int Dim, class Element>
void check_directions(const Element& e) {
  const auto& reference = reference_element<T, Dim>(e.shape());
  const bool hdiv = detail::is_hdiv(e.family());
  const int d = hdiv ? Dim - 1 : 1;
  for (int i = 0; i < reference.num_entities(d); ++i) {
    Eigen::Matrix<T, Dim, 1> expected;
    if constexpr (Dim >= 2) {
      if (hdiv)
        expected = reference.facet_normal(i);
      else
        expected = reference.template entity_map<1>(i).jacobian.col(0);
    }
    for (int dof : e.entity_dofs(d, i)) EXPECT_LT((e.dof_directions().col(dof) - expected).norm(), tolerance<T>()) << "DOF " << dof;
  }
}

/// All the checks of a vector element.
template <class T, int Dim, class Element>
void check_vector_element(const Element& e, const std::vector<std::array<int, 4>>& monomials, int order) {
  check_entity_dofs(e, Dim);
  check_duality<T>(e, order);
  check_vector_derivatives<T, Dim>(e, order);
  check_vector_reproduction<T, Dim>(e, monomials, order);
  check_vector_traces<T, Dim, 1>(e, order);
  check_vector_transformations<T, Dim, 1>(e, order);
  check_directions<T, Dim>(e);
  EXPECT_EQ(e.value_size(), Dim);
}

template <class T, int Dim>
void check_scalar_element(const ScalarElement<T, Dim>& e, const std::vector<std::array<int, 3>>& monomials, int order);

/// DG (modal): orthonormal for the mean value, interior DOFs only, no trace.
template <class T, int Dim>
void check_dg(Shape shape, Orders orders, PolynomialSpace space, int expected_size,
              const std::vector<std::array<int, 3>>& monomials) {
  const ScalarElement<T, Dim> e(Family::DG, shape, orders, {NodeFamily::standard, space});
  ASSERT_EQ(e.size(), expected_size);
  const int p = std::max({orders[0], orders.size() > 1 ? orders[1] : 0, orders.size() > 2 ? orders[2] : 0});
  const auto& rule = quadrature<T, Dim>(shape, 2 * p + 2);
  const Matrix<T> phi = e.bf(rule.points());
  const Matrix<T> mean = phi * rule.weights().asDiagonal() * phi.transpose() / reference_element<T, Dim>(shape).measure();
  EXPECT_TRUE(near_identity(mean, element_tolerance<T>(p)));
  for (int i = 0; i < e.size(); ++i) EXPECT_EQ(e.entity_dofs(Dim, 0)[i], i);
  if constexpr (Dim > 0) EXPECT_THROW(e.trace(0, 0), std::invalid_argument);
  check_scalar_element<T, Dim>(e, monomials, p);
}

/// DG_points: interior DOFs only, points inside the element (strictly for the open families).
template <class T, int Dim>
void check_dg_points(Shape shape, Orders orders, NodeFamily nodes, int expected_size,
                     const std::vector<std::array<int, 3>>& monomials, PolynomialSpace space = PolynomialSpace::tensor) {
  const ScalarElement<T, Dim> e(Family::DG_points, shape, orders, {nodes, space});
  ASSERT_EQ(e.size(), expected_size);
  const int p = std::max({orders[0], orders.size() > 1 ? orders[1] : 0, orders.size() > 2 ? orders[2] : 0});
  check_scalar_element<T, Dim>(e, monomials, p);
  EXPECT_EQ(e.entity_dofs(Dim, 0).size(), e.size());
  const auto& reference = reference_element<T, Dim>(shape);
  for (int i = 0; i < e.size(); ++i) {
    EXPECT_TRUE(reference.contains(e.dof_points().col(i), tolerance<T>()));
    if (nodes == NodeFamily::equispaced_open || nodes == NodeFamily::gauss)
      EXPECT_TRUE(reference.contains(e.dof_points().col(i), T(-1e-3)));  // at least 1e-3 inside
  }
}

/// All the checks of a scalar element.
template <class T, int Dim>
void check_scalar_element(const ScalarElement<T, Dim>& e, const std::vector<std::array<int, 3>>& monomials, int order) {
  check_entity_dofs(e, Dim);
  check_duality<T>(e, order);
  check_scalar_derivatives<T, Dim>(e, order);
  check_reproduction<T, Dim>(e, monomials, order);
  check_lexicographic<T, Dim>(e);
  if (e.family() != Family::DG) {
    // Lagrange bases are partitions of unity
    const Matrix<T> phi = e.bf(sample_points<T, Dim>(e.shape()));
    for (Eigen::Index q = 0; q < phi.cols(); ++q) EXPECT_NEAR(phi.col(q).sum(), T(1), element_tolerance<T>(order));
  }
  if (detail::is_h1(e.family())) {
    check_scalar_traces<T, Dim, 0>(e, order);
    check_lagrange_transformations<T, Dim, 1>(e, order);
  }
}

}  // namespace fe::test
