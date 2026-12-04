#pragma once
// Helpers of the tests of module 5: an implementation of the operators of the forms point by point, written apart from
// the module (index loops, a Levi-Civita symbol, Voigt pairs), the kernel that integrates a term with it, and
// comparisons of matrices.

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <complex>
#include <functional>
#include <type_traits>
#include <vector>

#include "fe/assembly/assemble.hpp"
#include "fe/assembly/forms.hpp"
#include "fe_test_helpers.hpp"
#include "space_constraints_test_helpers.hpp"
#include "space_test_helpers.hpp"
#include "test_meshes.hpp"

namespace fe::test {

/// The real type of a scalar (RealOf of the helpers of module 4).
template <class S>
using Real = RealOf<S>;

/// Tolerance of a comparison of matrices whose entries are about 1: 1e-4 in float, 1e-11 in double.
template <class S>
double matrix_tolerance() {
  return std::is_same_v<Real<S>, float> ? 1e-4 : 1e-11;
}

/// max |a - b| / max(1, max |b|).
template <class A, class B>
double relative_difference(const A& a, const B& b) {
  EXPECT_EQ(a.rows(), b.rows());
  EXPECT_EQ(a.cols(), b.cols());
  if (a.rows() != b.rows() || a.cols() != b.cols()) return 1e30;
  const double scale = std::max(1.0, double(b.cwiseAbs().maxCoeff()));
  return double((a - b).cwiseAbs().maxCoeff()) / scale;
}

// --- the operators, point by point ---

/// The values of a field: a plain space is field 0.
template <class T, int Dim, int SpaceDim>
const CellValues<T, Dim, SpaceDim>& field_values(const CellValues<T, Dim, SpaceDim>& v, int) {
  return v;
}
template <class T, int Dim, int SpaceDim>
const CellValues<T, Dim, SpaceDim>& field_values(const ProductValues<T, Dim, SpaceDim>& v, int field) {
  return v.field(field);
}
template <class T, int Dim, int SpaceDim>
int field_row(const CellValues<T, Dim, SpaceDim>&, int) {
  return 0;
}
template <class T, int Dim, int SpaceDim>
int field_row(const ProductValues<T, Dim, SpaceDim>& v, int field) {
  return v.row(field, 0);
}
template <class T, int Dim, int SpaceDim>
int field_copies(const CellValues<T, Dim, SpaceDim>&, int) {
  return 1;
}
template <class T, int Dim, int SpaceDim>
int field_copies(const ProductValues<T, Dim, SpaceDim>& v, int field) {
  return v.product().copies(field);
}

inline int levi_civita(int i, int j, int k) {
  if (i == j || j == k || i == k) return 0;
  return ((j - i + 3) % 3 == 1) ? 1 : -1;
}

/// The pairs (a, b) of the Voigt components: xx, yy, xy in 2D; xx, yy, zz, yz, xz, xy in 3D.
inline std::vector<std::array<int, 2>> voigt_pairs(int space_dim) {
  if (space_dim == 1) return {{0, 0}};
  if (space_dim == 2) return {{0, 0}, {1, 1}, {0, 1}};
  return {{0, 0}, {1, 1}, {2, 2}, {1, 2}, {0, 2}, {0, 1}};
}

/// The operator on a field of `copies` copies at point q: (copies v.size()) x a, copy c of function i in row
/// c v.size() + i. A scalar space with SpaceDim copies is a vector field for div, curl, symmetric_gradient,
/// normal_component and tangential_component.
template <class T, int Dim, int SpaceDim>
Matrix<T> reference_operator(const CellValues<T, Dim, SpaceDim>& v, Operator op, int copies, int q) {
  const int s = v.size();
  const bool scalar = v.space().value_size() == 1;
  const bool whole = scalar && copies == SpaceDim &&
                     (op == Operator::div || op == Operator::curl || op == Operator::symmetric_gradient ||
                      op == Operator::normal_component || op == Operator::tangential_component);
  if (whole) {
    const auto at = [&](int c, int i) { return c * s + i; };
    if (op == Operator::normal_component || op == Operator::tangential_component) {
      const auto phi = v.bf()[q];
      const auto n = v.normals().col(q);
      const int a = op == Operator::normal_component ? 1 : SpaceDim;
      Matrix<T> out = Matrix<T>::Zero(copies * s, a);
      for (int c = 0; c < SpaceDim; ++c)
        for (int i = 0; i < s; ++i) {
          if (op == Operator::normal_component)
            out(at(c, i), 0) = phi(i, 0) * n(c);
          else
            for (int d = 0; d < SpaceDim; ++d) out(at(c, i), d) = phi(i, 0) * (T(c == d) - n(c) * n(d));
        }
      return out;
    }
    const auto g = v.grad_bf()[q];  // s x SpaceDim
    if (op == Operator::div) {
      Matrix<T> out = Matrix<T>::Zero(copies * s, 1);
      for (int c = 0; c < SpaceDim; ++c)
        for (int i = 0; i < s; ++i) out(at(c, i), 0) = g(i, c);
      return out;
    }
    if (op == Operator::curl) {
      if (SpaceDim == 2) {
        Matrix<T> out = Matrix<T>::Zero(copies * s, 1);
        for (int i = 0; i < s; ++i) {
          out(at(1, i), 0) = g(i, 0);
          out(at(0, i), 0) = -g(i, 1);
        }
        return out;
      }
      Matrix<T> out = Matrix<T>::Zero(copies * s, 3);
      for (int k = 0; k < 3; ++k)
        for (int a = 0; a < 3; ++a)
          for (int c = 0; c < 3; ++c)
            for (int i = 0; i < s; ++i) out(at(c, i), k) += T(levi_civita(k, a, c)) * g(i, a);
      return out;
    }
    const std::vector<std::array<int, 2>> pairs = voigt_pairs(SpaceDim);
    Matrix<T> out = Matrix<T>::Zero(copies * s, static_cast<Index>(pairs.size()));
    for (std::size_t m = 0; m < pairs.size(); ++m) {
      const int a = pairs[m][0];
      const int b = pairs[m][1];
      for (int i = 0; i < s; ++i) {
        out(at(a, i), static_cast<Index>(m)) += g(i, b);
        if (a != b) out(at(b, i), static_cast<Index>(m)) += g(i, a);
      }
    }
    return out;
  }
  Matrix<T> one;
  switch (op) {
    case Operator::value:
      one = v.bf()[q];
      break;
    case Operator::grad:
      one = v.grad_bf()[q];
      break;
    case Operator::div:
      one = v.div_bf()[q];
      break;
    case Operator::curl:
      one = v.curl_bf()[q];
      break;
    case Operator::curlS:
      one = v.curlS_bf()[q];
      break;
    case Operator::hessian:
      one = v.hessian_bf()[q];
      break;
    case Operator::laplacian:
      one = v.laplacian_bf()[q];
      break;
    case Operator::normal_derivative:
      one = v.grad_bf()[q] * v.normals().col(q);
      break;
    case Operator::normal_component:
      one = v.bf()[q] * v.normals().col(q);
      break;
    case Operator::tangential_component: {
      const Matrix<T> phi = v.bf()[q];
      const Vector<T> n = v.normals().col(q);
      one = phi - (phi * n) * n.transpose();
      break;
    }
    case Operator::symmetric_gradient:
      ADD_FAILURE() << "symmetric_gradient needs a vector field";
      break;
  }
  const Index c1 = one.cols();
  Matrix<T> out = Matrix<T>::Zero(copies * s, copies * c1);
  for (int c = 0; c < copies; ++c) out.block(c * s, c * c1, s, c1) = one;
  return out;
}

/// A material given as the a x b matrix at a point x.
template <class S, int SpaceDim>
using PointMaterial = std::function<Matrix<S>(const Eigen::Matrix<Real<S>, SpaceDim, 1>&)>;

/// A kernel of a bilinear form that integrates (A_test v)^T K (A_trial u) between two fields with reference_operator.
template <class S, int SpaceDim>
auto reference_kernel(int test_field, Operator test_op, int trial_field, Operator trial_op,
                      PointMaterial<S, SpaceDim> k) {
  return [=](const auto& c, MatrixOut<S> local) {
    const auto& vt = field_values(c.test, test_field);
    const auto& vs = field_values(c.trial, trial_field);
    const int ct = field_copies(c.test, test_field);
    const int cs = field_copies(c.trial, trial_field);
    const auto w = vt.weights();
    const auto x = vt.points();
    for (int q = 0; q < vt.num_points(); ++q) {
      const Matrix<S> bt = reference_operator(vt, test_op, ct, q).template cast<S>();
      const Matrix<S> bs = reference_operator(vs, trial_op, cs, q).template cast<S>();
      const Eigen::Matrix<Real<S>, SpaceDim, 1> point = x.col(q);
      local.block(field_row(c.test, test_field), field_row(c.trial, trial_field), bt.rows(), bs.rows()) +=
          S(w(q)) * bt * k(point) * bs.transpose();
    }
  };
}

/// A kernel of a linear form that integrates (A_test v)^T f on a field, into column `column`.
template <class S, int SpaceDim>
auto reference_load(int test_field, Operator test_op, PointMaterial<S, SpaceDim> f, int column = 0) {
  return [=](const auto& c, MatrixOut<S> local) {
    const auto& vt = field_values(c.test, test_field);
    const int ct = field_copies(c.test, test_field);
    const auto w = vt.weights();
    const auto x = vt.points();
    for (int q = 0; q < vt.num_points(); ++q) {
      const Matrix<S> bt = reference_operator(vt, test_op, ct, q).template cast<S>();
      const Eigen::Matrix<Real<S>, SpaceDim, 1> point = x.col(q);
      local.block(field_row(c.test, test_field), column, bt.rows(), 1) += S(w(q)) * bt * f(point);
    }
  };
}

/// The material function of a form that gives the matrix of `k` at each point, in the rows that the form expects for
/// operators of a and b components (one row when a = b unless `full`).
template <class S, int SpaceDim>
auto material_rows(PointMaterial<S, SpaceDim> k) {
  return [k](PointsIn<Real<S>, SpaceDim> x, MatrixOut<S> values) {
    for (Index q = 0; q < x.cols(); ++q) {
      const Eigen::Matrix<Real<S>, SpaceDim, 1> point = x.col(q);
      const Matrix<S> m = k(point);
      if (values.rows() == 1)
        values(0, q) = m(0, 0);
      else
        values.col(q) = Eigen::Map<const Vector<S>>(m.data(), m.size());
    }
  };
}

/// A smooth function of the point, about 1, to make materials and data vary.
template <class T, int SpaceDim>
T bump(const Eigen::Matrix<T, SpaceDim, 1>& x, int seed = 0) {
  T value = T(1) + T(0.1) * T(seed);
  for (int a = 0; a < SpaceDim; ++a) value += T(0.3 + 0.1 * a + 0.05 * seed) * std::sin(T(1 + a + seed) * x(a));
  return value;
}

/// A non-symmetric a x b matrix varying with the point (complex when S is).
template <class S, int SpaceDim>
PointMaterial<S, SpaceDim> varying_matrix(int a, int b, int seed = 0) {
  return [=](const Eigen::Matrix<Real<S>, SpaceDim, 1>& x) {
    Matrix<S> m(a, b);
    for (int i = 0; i < a; ++i)
      for (int j = 0; j < b; ++j) {
        const Real<S> base = bump<Real<S>, SpaceDim>(x, seed + i + 2 * j) * Real<S>(i == j ? 1.0 : 0.3 / (1 + i + j));
        if constexpr (std::is_same_v<S, Real<S>>)
          m(i, j) = base;
        else
          m(i, j) = S(base, Real<S>(0.2) * Real<S>(i - j + 1));
      }
    return m;
  };
}

/// A scalar varying with the point, as a 1 x 1 matrix (complex when S is).
template <class S, int SpaceDim>
PointMaterial<S, SpaceDim> varying_scalar(int seed = 0) {
  return varying_matrix<S, SpaceDim>(1, 1, seed);
}

/// The matrix of a bilinear form, or the right sides of a linear form, assembled into a dense matrix.
template <class S, class A, class B>
Matrix<S> dense(const BilinearForm<S, A, B>& form, const AssemblyOptions& options = {}) {
  Matrix<S> m;
  assemble(form, m, options);
  return m;
}
template <class S, class A>
Matrix<S> dense(const LinearForm<S, A>& form, const AssemblyOptions& options = {}) {
  Matrix<S> m;
  assemble(form, m, options);
  return m;
}

}  // namespace fe::test
