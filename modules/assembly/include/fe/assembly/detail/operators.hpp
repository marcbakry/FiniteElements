#pragma once
/// \file
/// The operators of the forms on the values of a cell, and the local integrals of the operator terms, built as products
/// of whole blocks: B_test (W K) B_trial^T, with point q of an operator of a components in the columns a q to
/// a q + a - 1 of its block.

#include <type_traits>

#include "fe/assembly/detail/form_terms.hpp"

namespace fe {
namespace detail {

/// The geometry of the points where the terms are integrated: the cells of the mesh of the spaces, or of a derived
/// mesh. Views on buffers that stay valid while the terms of a cell are computed.
template <class T, int SpaceDim>
struct TermGeometry {
  Index cell = -1;             ///< the cell of the integration mesh, passed to the material functions
  int n = 0;                   ///< points
  const T* weights = nullptr;  ///< n integration weights (rule weight times the measure)
  const T* points = nullptr;   ///< SpaceDim x n
  const T* normals = nullptr;  ///< SpaceDim x n unit normals, when the terms need them

  VectorView<T> w() const { return VectorView<T>(weights, n); }
  MatrixView<T> x() const {
    FE_ASSERT(points != nullptr);
    return MatrixView<T>(points, SpaceDim, n);
  }
  MatrixView<T> normal() const {
    FE_ASSERT(normals != nullptr);
    return MatrixView<T>(normals, SpaceDim, n);
  }
};

/// Work buffers of the operator terms: one set per thread.
template <class Scalar, class T>
struct TermBuffers {
  Matrix<T> copy_test, copy_trial;  ///< per-copy blocks that CellValues does not hold (normal operators)
  Matrix<T> test, trial;            ///< blocks of a whole field
  Matrix<T> scaled;                 ///< a trial block times the weights
  Matrix<Scalar> y;                 ///< a trial block times the weights and K
  Matrix<Scalar> k;                 ///< values of a material function or a datum
  Matrix<Scalar> product;           ///< the local block of one copy
  Matrix<Scalar> datum;             ///< a datum times the weights
  Matrix<T> real, imag;             ///< parts of a product of a real block and a complex one
  Matrix<Scalar> at_points;         ///< products: the trial operator applied to the local columns, at the points
  Matrix<Scalar> weighted;          ///< products: the same times the weights and K
};

/// out += a * y^T, a real (T) and y of type Scalar.
template <class Scalar, class T, class Out, class A, class Y>
void add_product(Out&& out, const A& a, const Y& y, TermBuffers<Scalar, T>& b) {
  if constexpr (std::is_same_v<Scalar, T>) {
    out.noalias() += a * y.transpose();
  } else {
    b.real.noalias() = a * y.real().transpose();
    b.imag.noalias() = a * y.imag().transpose();
    out.real() += b.real;
    out.imag() += b.imag;
  }
}

/// The operator on one copy of a field: v.size() rows, c1 n columns. A view on the buffers of CellValues, or on
/// `scratch` for the normal operators. on: the values live on the integration mesh (curlS from CellValues), and not
/// on a mesh it derives from (curlS from the gradient and the normal of the integration cells).
template <class T, int Dim, int SpaceDim>
MatrixView<T> copy_block(const CellValues<T, Dim, SpaceDim>& v, Operator op, int c1, Matrix<T>& scratch,
                         const TermGeometry<T, SpaceDim>& g, bool on) {
  const int s = v.size();
  const int n = v.num_points();
  switch (op) {
    case Operator::value:
      return v.bf().matrix();
    case Operator::grad:
      return v.grad_bf().matrix();
    case Operator::div:
      return v.div_bf().matrix();
    case Operator::curl:
      return v.curl_bf().matrix();
    case Operator::curlS: {
      if (on) return v.curlS_bf().matrix();
      // grad v x n: the surface curl of the trace, the normal derivative dropping out of the cross product.
      const MatrixView<T> grad = v.grad_bf().matrix();
      const MatrixView<T> normals = g.normal();
      scratch.resize(s, c1 * n);
      for (int q = 0; q < n; ++q) {
        const auto d = [&](int a) { return grad.col(SpaceDim * q + a); };
        if constexpr (SpaceDim == 3) {
          scratch.col(3 * q) = d(1) * normals(2, q) - d(2) * normals(1, q);
          scratch.col(3 * q + 1) = d(2) * normals(0, q) - d(0) * normals(2, q);
          scratch.col(3 * q + 2) = d(0) * normals(1, q) - d(1) * normals(0, q);
        } else if constexpr (SpaceDim == 2) {
          scratch.col(q) = d(0) * normals(1, q) - d(1) * normals(0, q);
        }
      }
      break;
    }
    case Operator::hessian:
      return v.hessian_bf().matrix();
    case Operator::laplacian:
      return v.laplacian_bf().matrix();
    case Operator::normal_derivative: {
      const auto grad = v.grad_bf();
      const MatrixView<T> normals = g.normal();
      scratch.resize(s, n);
      for (int q = 0; q < n; ++q) scratch.col(q).noalias() = grad[q] * normals.col(q);
      break;
    }
    case Operator::normal_component: {
      const auto values = v.bf();
      const MatrixView<T> normals = g.normal();
      scratch.resize(s, n);
      for (int q = 0; q < n; ++q) scratch.col(q).noalias() = values[q] * normals.col(q);
      break;
    }
    case Operator::tangential_component: {
      const auto values = v.bf();
      const MatrixView<T> normals = g.normal();
      scratch.resize(s, SpaceDim * n);
      for (int q = 0; q < n; ++q) {
        auto block = scratch.middleCols(SpaceDim * q, SpaceDim);
        block = values[q];
        const Vector<T> along = values[q] * normals.col(q);
        block.noalias() -= along * normals.col(q).transpose();
      }
      break;
    }
    case Operator::symmetric_gradient:
      FE_ASSERT(false);  // a whole-field operator
      break;
  }
  FE_ASSERT(scratch.cols() == c1 * n);
  (void)c1;
  return MatrixView<T>(scratch.data(), scratch.rows(), scratch.cols());
}

/// A vector field operator (div, curl, symmetric_gradient, normal_component, tangential_component on a scalar space
/// with SpaceDim copies): SpaceDim v.size() rows, copy c of function i in row c v.size() + i; a n columns.
template <class T, int Dim, int SpaceDim>
void vector_field_block(const CellValues<T, Dim, SpaceDim>& v, Operator op, int a, Matrix<T>& block,
                        const TermGeometry<T, SpaceDim>& g) {
  const int s = v.size();
  const int n = v.num_points();
  block.setZero(SpaceDim * s, a * n);
  const auto rows = [s](int copy) { return copy * s; };
  if (op == Operator::normal_component || op == Operator::tangential_component) {
    const MatrixView<T> values = v.bf().matrix();  // s x n
    const MatrixView<T> normals = g.normal();
    for (int q = 0; q < n; ++q)
      for (int c = 0; c < SpaceDim; ++c) {
        if (op == Operator::normal_component) {
          block.block(rows(c), q, s, 1) = normals(c, q) * values.col(q);
        } else {
          for (int d = 0; d < SpaceDim; ++d) {
            const T factor = (c == d ? T(1) : T(0)) - normals(c, q) * normals(d, q);
            block.block(rows(c), SpaceDim * q + d, s, 1) = factor * values.col(q);
          }
        }
      }
    return;
  }
  const MatrixView<T> grad = v.grad_bf().matrix();  // s x (SpaceDim n): d phi / dx_d of point q in column SpaceDim q + d
  const auto derivative = [&grad, s](int q, int d) { return grad.block(0, SpaceDim * q + d, s, 1); };
  for (int q = 0; q < n; ++q) {
    const auto put = [&](int copy, int component, int d, T sign) {
      block.block(rows(copy), a * q + component, s, 1) += sign * derivative(q, d);
    };
    switch (op) {
      case Operator::div:
        for (int c = 0; c < SpaceDim; ++c) put(c, 0, c, T(1));
        break;
      case Operator::curl:
        if constexpr (SpaceDim == 2) {
          put(1, 0, 0, T(1));  // d u_y / dx
          put(0, 0, 1, T(-1));  // - d u_x / dy
        } else if constexpr (SpaceDim == 3) {
          put(2, 0, 1, T(1));  // d u_z / dy - d u_y / dz
          put(1, 0, 2, T(-1));
          put(0, 1, 2, T(1));  // d u_x / dz - d u_z / dx
          put(2, 1, 0, T(-1));
          put(1, 2, 0, T(1));  // d u_y / dx - d u_x / dy
          put(0, 2, 1, T(-1));
        }
        break;
      case Operator::symmetric_gradient:
        for (int c = 0; c < SpaceDim; ++c) put(c, c, c, T(1));
        if constexpr (SpaceDim == 2) {
          put(0, 2, 1, T(1));  // xy: d u_x / dy + d u_y / dx
          put(1, 2, 0, T(1));
        } else if constexpr (SpaceDim == 3) {
          put(1, 3, 2, T(1));  // yz: d u_y / dz + d u_z / dy
          put(2, 3, 1, T(1));
          put(0, 4, 2, T(1));  // xz: d u_x / dz + d u_z / dx
          put(2, 4, 0, T(1));
          put(0, 5, 1, T(1));  // xy: d u_x / dy + d u_y / dx
          put(1, 5, 0, T(1));
        }
        break;
      default:
        FE_ASSERT(false);
        break;
    }
  }
}

/// The operator on a whole field of `copies` copies: copies v.size() rows (copy after copy), shape.components n
/// columns. A view on the buffers of CellValues for one copy, on `block` otherwise.
template <class T, int Dim, int SpaceDim>
MatrixView<T> field_block(const CellValues<T, Dim, SpaceDim>& v, Operator op, const OperatorShape& shape, int copies,
                          Matrix<T>& scratch, Matrix<T>& block, const TermGeometry<T, SpaceDim>& g, bool on) {
  if (!shape.per_copy) {
    vector_field_block(v, op, shape.components, block, g);
    return MatrixView<T>(block.data(), block.rows(), block.cols());
  }
  const int c1 = shape.copy_components;
  const MatrixView<T> one = copy_block(v, op, c1, scratch, g, on);
  if (copies == 1) return one;
  const int s = v.size();
  const int n = v.num_points();
  const int a = shape.components;
  block.setZero(copies * s, a * n);
  for (int c = 0; c < copies; ++c)
    for (int q = 0; q < n; ++q) block.block(c * s, a * q + c * c1, s, c1) = one.block(0, c1 * q, s, c1);
  return MatrixView<T>(block.data(), block.rows(), block.cols());
}

/// Values of a material function at the points of a cell: rows x n, set to zero before the call.
template <class Scalar, class T, int SpaceDim>
void evaluate(const Material<Scalar, T, SpaceDim>& m, const TermGeometry<T, SpaceDim>& g, int rows,
              Matrix<Scalar>& out) {
  out.setZero(rows, g.n);
  const PointsIn<T, SpaceDim> x(g.x());
  m.function(g.cell, x, MatrixOut<Scalar>(out));
}

/// Adds the integral of (A_test v)^T K (A_trial u) to `out`, the local block of the two fields (copies_t vt.size()
/// rows, copies_s vs.size() columns). vt and vs are placed on the points of g; on_t and on_s tell whether they live on
/// the integration mesh (see copy_block).
template <class Scalar, class T, int Dt, int Ds, int SpaceDim, class Out>
void add_bilinear_term(Operator test_op, const OperatorShape& ts, const CellValues<T, Dt, SpaceDim>& vt, int copies_t,
                       Operator trial_op, const OperatorShape& ss, const CellValues<T, Ds, SpaceDim>& vs,
                       int copies_s, const Material<Scalar, T, SpaceDim>& k, const TermGeometry<T, SpaceDim>& g,
                       bool on_t, bool on_s, Out&& out, TermBuffers<Scalar, T>& b) {
  using Kind = typename Material<Scalar, T, SpaceDim>::Kind;
  const int n = g.n;
  FE_ASSERT(vt.num_points() == n && vs.num_points() == n);
  const VectorView<T> w = g.w();
  const int a = ts.components;
  const int bb = ss.components;
  const bool scalar_k = k.kind == Kind::constant || (k.kind == Kind::function && k.rows(a, bb) == 1);
  if (k.kind == Kind::function || k.kind == Kind::tensor) evaluate(k, g, k.rows(a, bb), b.k);

  // Both operators applied copy by copy, with a scalar K: one product per pair of spaces, added to every copy.
  if (ts.per_copy && ss.per_copy && copies_t == copies_s && ts.copy_components == ss.copy_components && scalar_k) {
    const int c1 = ts.copy_components;
    const MatrixView<T> bt = copy_block(vt, test_op, c1, b.copy_test, g, on_t);
    const MatrixView<T> bs = copy_block(vs, trial_op, c1, b.copy_trial, g, on_s);
    const int st = vt.size();
    const int sv = vs.size();
    b.product.setZero(st, sv);
    if (k.kind == Kind::constant) {
      b.scaled = bs;
      for (int q = 0; q < n; ++q) b.scaled.middleCols(c1 * q, c1) *= w(q);
      b.real.noalias() = bt * b.scaled.transpose();
      b.product = k.value * b.real.template cast<Scalar>();
    } else {
      b.y = bs.template cast<Scalar>();
      for (int q = 0; q < n; ++q) b.y.middleCols(c1 * q, c1) *= w(q) * b.k(0, q);
      add_product(b.product, bt, b.y, b);
    }
    for (int c = 0; c < copies_t; ++c) out.block(c * st, c * sv, st, sv) += b.product;
    return;
  }

  // In general: Y = the trial block times K^T and the weights, point by point, then B_test Y^T.
  const MatrixView<T> bt = field_block(vt, test_op, ts, copies_t, b.copy_test, b.test, g, on_t);
  const MatrixView<T> bs = field_block(vs, trial_op, ss, copies_s, b.copy_trial, b.trial, g, on_s);
  b.y.resize(bs.rows(), a * n);
  for (int q = 0; q < n; ++q) {
    auto y = b.y.middleCols(a * q, a);
    const auto trial = bs.middleCols(bb * q, bb).template cast<Scalar>();
    switch (k.kind) {
      case Kind::constant:
        y = (w(q) * k.value) * trial;
        break;
      case Kind::matrix:
        y.noalias() = w(q) * trial * k.matrix.transpose();
        break;
      case Kind::function:
      case Kind::tensor:
        if (scalar_k) {
          y = (w(q) * b.k(0, q)) * trial;
        } else {
          const Eigen::Map<const Matrix<Scalar>> kq(b.k.col(q).data(), a, bb);
          y.noalias() = w(q) * trial * kq.transpose();
        }
        break;
    }
  }
  add_product(out, bt, b.y, b);
}

/// at = bs^T in, bs real (T) and in of type Scalar.
template <class Scalar, class T, class In>
void transposed_product(const MatrixView<T>& bs, const In& in, Matrix<Scalar>& at, TermBuffers<Scalar, T>& b) {
  if constexpr (std::is_same_v<Scalar, T>) {
    at.noalias() = bs.transpose() * in;
  } else {
    b.real.noalias() = bs.transpose() * in.real();
    b.imag.noalias() = bs.transpose() * in.imag();
    at.resize(b.real.rows(), b.real.cols());
    at.real() = b.real;
    at.imag() = b.imag;
  }
}

/// out += bt y, bt real (T) and y of type Scalar.
template <class Scalar, class T, class Out>
void add_left_product(Out&& out, const MatrixView<T>& bt, const Matrix<Scalar>& y, TermBuffers<Scalar, T>& b) {
  if constexpr (std::is_same_v<Scalar, T>) {
    out.noalias() += bt * y;
  } else {
    b.real.noalias() = bt * y.real();
    b.imag.noalias() = bt * y.imag();
    out.real() += b.real;
    out.imag() += b.imag;
  }
}

/// Adds to `out` (copies_t vt.size() rows) the product of the local block of the term of add_bilinear_term with `in`
/// (copies_s vs.size() rows, as many columns as `out`), without forming the block: the trial operator applied to `in`
/// at the points, times the weight and K at each point, then the test operator.
template <class Scalar, class T, int Dt, int Ds, int SpaceDim, class In, class Out>
void apply_bilinear_term(Operator test_op, const OperatorShape& ts, const CellValues<T, Dt, SpaceDim>& vt,
                         int copies_t, Operator trial_op, const OperatorShape& ss,
                         const CellValues<T, Ds, SpaceDim>& vs, int copies_s, const Material<Scalar, T, SpaceDim>& k,
                         const TermGeometry<T, SpaceDim>& g, bool on_t, bool on_s, const In& in, Out&& out,
                         TermBuffers<Scalar, T>& b) {
  using Kind = typename Material<Scalar, T, SpaceDim>::Kind;
  const int n = g.n;
  FE_ASSERT(vt.num_points() == n && vs.num_points() == n);
  FE_ASSERT(in.cols() == out.cols());
  const VectorView<T> w = g.w();
  const int a = ts.components;
  const int bb = ss.components;
  const bool scalar_k = k.kind == Kind::constant || (k.kind == Kind::function && k.rows(a, bb) == 1);
  if (k.kind == Kind::function || k.kind == Kind::tensor) evaluate(k, g, k.rows(a, bb), b.k);
  const auto factor = [&](int q) -> Scalar { return k.kind == Kind::constant ? w(q) * k.value : w(q) * b.k(0, q); };

  // Both operators applied copy by copy, with a scalar K: the operators of one copy, applied to every copy.
  if (ts.per_copy && ss.per_copy && copies_t == copies_s && ts.copy_components == ss.copy_components && scalar_k) {
    const int c1 = ts.copy_components;
    const MatrixView<T> bt = copy_block(vt, test_op, c1, b.copy_test, g, on_t);
    const MatrixView<T> bs = copy_block(vs, trial_op, c1, b.copy_trial, g, on_s);
    const Index st = vt.size();
    const Index sv = vs.size();
    for (int c = 0; c < copies_t; ++c) {
      transposed_product(bs, in.middleRows(c * sv, sv), b.at_points, b);
      for (int q = 0; q < n; ++q) b.at_points.middleRows(static_cast<Index>(c1) * q, c1) *= factor(q);
      add_left_product(out.middleRows(c * st, st), bt, b.at_points, b);
    }
    return;
  }

  // In general: the trial operator at the points (component l at point q in row bb q + l), times the weight and K
  // (a rows per point), then the test operator.
  const MatrixView<T> bs = field_block(vs, trial_op, ss, copies_s, b.copy_trial, b.trial, g, on_s);
  FE_ASSERT(bs.rows() == in.rows());
  transposed_product(bs, in, b.at_points, b);
  b.weighted.resize(static_cast<Index>(a) * n, in.cols());
  for (int q = 0; q < n; ++q) {
    const auto u = b.at_points.middleRows(static_cast<Index>(bb) * q, bb);
    auto d = b.weighted.middleRows(static_cast<Index>(a) * q, a);
    if (scalar_k) {
      d = factor(q) * u;
    } else if (k.kind == Kind::matrix) {
      d.noalias() = (Scalar(w(q)) * k.matrix) * u;
    } else {
      const Eigen::Map<const Matrix<Scalar>> kq(b.k.col(q).data(), a, bb);
      d.noalias() = (Scalar(w(q)) * kq) * u;
    }
  }
  const MatrixView<T> bt = field_block(vt, test_op, ts, copies_t, b.copy_test, b.test, g, on_t);
  FE_ASSERT(bt.rows() == out.rows());
  add_left_product(out, bt, b.weighted, b);
}

/// Adds the integral of (A_test v)^T f to `out`, the local rows of the field (one column).
template <class Scalar, class T, int Dim, int SpaceDim, class Out>
void add_linear_term(Operator test_op, const OperatorShape& ts, const CellValues<T, Dim, SpaceDim>& vt, int copies_t,
                     const Material<Scalar, T, SpaceDim>& f, const TermGeometry<T, SpaceDim>& g, bool on, Out&& out,
                     TermBuffers<Scalar, T>& b) {
  using Kind = typename Material<Scalar, T, SpaceDim>::Kind;
  const int n = g.n;
  FE_ASSERT(vt.num_points() == n);
  const VectorView<T> w = g.w();
  const int a = ts.components;
  const MatrixView<T> bt = field_block(vt, test_op, ts, copies_t, b.copy_test, b.test, g, on);
  if (f.kind == Kind::function) evaluate(f, g, a, b.k);
  b.datum.resize(a * n, 1);
  for (int q = 0; q < n; ++q) {
    auto d = b.datum.block(a * q, 0, a, 1);
    switch (f.kind) {
      case Kind::constant:
        d(0, 0) = w(q) * f.value;
        break;
      case Kind::matrix:
        d = w(q) * f.matrix;
        break;
      case Kind::function:
      case Kind::tensor:
        d = w(q) * b.k.col(q);
        break;
    }
  }
  if constexpr (std::is_same_v<Scalar, T>) {
    out.noalias() += bt * b.datum;
  } else {
    b.real.noalias() = bt * b.datum.real();
    b.imag.noalias() = bt * b.datum.imag();
    out.real() += b.real;
    out.imag() += b.imag;
  }
}

}  // namespace detail
}  // namespace fe
