#pragma once
/// \file
/// Internal: closed-form basis functions ("kernels") of the elements, and their description.
///
/// A kernel is built from a KernelSpec (plain long double data), so that the same functions can be evaluated in
/// long double (construction of the elements) and in the working type T.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

#include "fe/reference/polynomials.hpp"
#include "fe/reference/shape.hpp"
#include "fe/reference/types.hpp"

namespace fe::detail {

/// Quantities that kernels evaluate.
enum class Quantity : std::uint8_t { value, gradient, partial, hessian, laplacian, divergence, curl };

/// Description of the closed-form functions of an element.
struct KernelSpec {
  enum class Type : std::uint8_t {
    groups,       ///< products of Lagrange factors (Silvester or tensor), possibly times affine vector fields
    orthonormal,  ///< orthonormal polynomials of module 0 (DG)
    span          ///< orthonormal polynomials P_k (scalar) or P_k^Dim (vector) plus extra monomials or fields
                  ///< (serendipity, BDM and N2 on quadrangles and hexahedra)
  };

  /// Term coefficient * xi^exponents of component `component` of a polynomial vector field, in the coordinates
  /// xi = 2 x - 1 of the reference quadrangle or hexahedron.
  struct Monomial {
    int component = 0;
    long double coefficient = 0;
    std::array<int, 3> exponents{};
  };

  /// Functions of one group: Lagrange factors on a simplex lattice (Silvester) or a tensor grid.
  struct Group {
    bool silvester = true;
    // Silvester: s_v = scale * lambda_v - offsets[v]; factor prod_{l < j_v} (s_v - l) / (l + 1)
    int degree = 0;
    long double scale = 0;
    std::array<long double, 4> offsets{};
    // Silvester on the first simplex_dim coordinates only (0: all of them), times the 1D Lagrange factor on nodes[2]
    // of index indices[f][3] in z (prism).
    int simplex_dim = 0;
    // Tensor: 1D nodes per direction
    std::array<std::vector<long double>, 3> nodes;
    // Functions: multi-index (barycentric for Silvester, per direction for tensor) and output row
    std::vector<std::array<int, 4>> indices;
    std::vector<int> rows;
    // Vector kernels: affine field a + B x of each function (B row-major)
    std::vector<std::array<long double, 3>> field_a;
    std::vector<std::array<long double, 9>> field_b;
  };

  Type type = Type::groups;
  int size = 0;
  bool vector = false;
  std::vector<Group> groups;
  // orthonormal and span
  Shape shape = Shape::point;
  std::array<int, 3> degrees{};
  PolynomialSpace space = PolynomialSpace::total_degree;
  // span: the extra fields, after the Dim blocks of orthonormal polynomials
  std::vector<std::vector<Monomial>> extras;
};

/// Basis functions evaluated at points, with the layouts of the element classes.
template <class T, int Dim>
class Kernel {
 public:
  virtual ~Kernel() = default;
  /// Writes `quantity` (with `direction` for Quantity::partial) of every function at the points x into out.
  virtual void evaluate(Quantity quantity, int direction, PointsIn<T, Dim> x, MatrixOut<T> out) const = 0;
};

/// Derivative order needed for a quantity.
inline int derivative_order(Quantity q, bool vector) noexcept {
  switch (q) {
    case Quantity::value:
      return 0;
    case Quantity::gradient:
    case Quantity::partial:
    case Quantity::divergence:
    case Quantity::curl:
      return 1;
    default:
      return vector ? 1 : 2;
  }
}

/// Value and first two derivatives of a function of one variable.
template <class T>
struct Jet1 {
  T v, d1, d2;
};

template <class T>
Jet1<T> operator*(const Jet1<T>& a, const Jet1<T>& b) {
  return {a.v * b.v, a.d1 * b.v + a.v * b.d1, a.d2 * b.v + 2 * a.d1 * b.d1 + a.v * b.d2};
}

/// Lagrange basis on 1D nodes.
template <class T>
class Lagrange1D {
 public:
  Lagrange1D() = default;
  explicit Lagrange1D(const std::vector<long double>& nodes) {
    const std::size_t n = nodes.size();
    nodes_.resize(n);
    weights_.resize(n);
    for (std::size_t j = 0; j < n; ++j) {
      long double w = 1;
      for (std::size_t m = 0; m < n; ++m)
        if (m != j) w *= nodes[j] - nodes[m];
      nodes_[j] = static_cast<T>(nodes[j]);
      weights_[j] = static_cast<T>(1 / w);
    }
  }
  int size() const noexcept { return static_cast<int>(nodes_.size()); }

  /// Values of all the functions at x: Algorithm 1 of Smith-Pierce and Mazaheri (modified Lagrange, or first
  /// barycentric, formula), with any nodes: the product is formed around the nearest node, so that no division by a
  /// vanishing x - x_j occurs.
  void values(T x, T* out) const {
    const int n = size();
    int nearest = 0;
    for (int m = 1; m < n; ++m)
      if (std::abs(x - nodes_[m]) < std::abs(x - nodes_[nearest])) nearest = m;
    const T d = x - nodes_[nearest];
    T product = T(1);
    for (int m = 0; m < n; ++m)
      if (m != nearest) product *= x - nodes_[m];
    for (int j = 0; j < n; ++j)
      out[j] = j == nearest ? weights_[j] * product : weights_[j] * (product * d / (x - nodes_[j]));
  }

  /// Values and derivatives of all the functions at x: product rule on the factors x - x_m (prefix and suffix
  /// products), without divisions.
  void jets(T x, Jet1<T>* out) const {
    const int n = size();
    thread_local std::vector<Jet1<T>> prefix, suffix;
    prefix.resize(static_cast<std::size_t>(n) + 1);
    suffix.resize(static_cast<std::size_t>(n) + 1);
    prefix[0] = {T(1), T(0), T(0)};
    for (int m = 0; m < n; ++m) prefix[m + 1] = prefix[m] * Jet1<T>{x - nodes_[m], T(1), T(0)};
    suffix[n] = {T(1), T(0), T(0)};
    for (int m = n - 1; m >= 0; --m) suffix[m] = suffix[m + 1] * Jet1<T>{x - nodes_[m], T(1), T(0)};
    for (int j = 0; j < n; ++j) {
      const Jet1<T> p = prefix[j] * suffix[j + 1];
      out[j] = {weights_[j] * p.v, weights_[j] * p.d1, weights_[j] * p.d2};
    }
  }

 private:
  std::vector<T> nodes_, weights_;
};

/// Kernel made of groups of Lagrange products (scalar), possibly times affine fields (vector).
template <class T, int Dim>
class GroupKernel final : public Kernel<T, Dim> {
 public:
  using Point = Eigen::Matrix<T, Dim, 1>;

  explicit GroupKernel(const KernelSpec& spec) : size_(spec.size), vector_(spec.vector) {
    for (const KernelSpec::Group& g : spec.groups) {
      Group group;
      group.silvester = g.silvester;
      group.degree = g.degree;
      group.scale = static_cast<T>(g.scale);
      group.simplex_dim = g.simplex_dim > 0 ? g.simplex_dim : Dim;
      if (g.silvester && group.simplex_dim < Dim) group.lagrange[2] = Lagrange1D<T>(g.nodes[2]);
      for (int v = 0; v < 4; ++v) group.offsets[static_cast<std::size_t>(v)] = static_cast<T>(g.offsets[static_cast<std::size_t>(v)]);
      if (!g.silvester)
        for (int d = 0; d < Dim; ++d) group.lagrange[static_cast<std::size_t>(d)] = Lagrange1D<T>(g.nodes[static_cast<std::size_t>(d)]);
      group.indices = g.indices;
      group.rows = g.rows;
      if (vector_) {
        group.a.resize(g.rows.size());
        group.b.resize(g.rows.size());
        for (std::size_t f = 0; f < g.rows.size(); ++f) {
          for (int i = 0; i < Dim; ++i) {
            group.a[f](i) = static_cast<T>(g.field_a[f][static_cast<std::size_t>(i)]);
            for (int j = 0; j < Dim; ++j) group.b[f](i, j) = static_cast<T>(g.field_b[f][static_cast<std::size_t>(3 * i + j)]);
          }
        }
      }
      groups_.push_back(std::move(group));
    }
  }

  void evaluate(Quantity quantity, int direction, PointsIn<T, Dim> x, MatrixOut<T> out) const override {
    switch (derivative_order(quantity, vector_)) {
      case 0:
        run<0>(quantity, direction, x, out);
        break;
      case 1:
        run<1>(quantity, direction, x, out);
        break;
      default:
        run<2>(quantity, direction, x, out);
        break;
    }
  }

 private:
  struct Group {
    bool silvester = true;
    int degree = 0;
    T scale = T(0);
    std::array<T, 4> offsets{};
    int simplex_dim = Dim;
    std::array<Lagrange1D<T>, 3> lagrange;
    std::vector<std::array<int, 4>> indices;
    std::vector<int> rows;
    std::vector<Eigen::Matrix<T, Dim, 1>> a;
    std::vector<Eigen::Matrix<T, Dim, Dim>> b;
  };

  template <int O>
  using J = fe::detail::Jet<T, Dim, O>;

  template <int O>
  void run(Quantity quantity, int direction, PointsIn<T, Dim> x, MatrixOut<T>& out) const {
    for (Eigen::Index q = 0; q < x.cols(); ++q) {
      const Point point = x.col(q);
      for (const Group& g : groups_) {
        const auto emit = [&](std::size_t f, const J<O>& s) {
          this->template write<O>(quantity, direction, q, point, g, f, s, out);
        };
        if (g.silvester)
          silvester<O>(g, point, emit);
        else
          tensor<O>(g, point, emit);
      }
    }
  }

  /// Algorithm 2 of Smith-Pierce and Mazaheri: cumulative products of the Lagrange factors in each barycentric
  /// coordinate, then products across the coordinates; derivatives by the product rule and the chain rule. On the
  /// prism, the barycentric coordinates are those of the triangle in (x, y), and each function is multiplied by its
  /// 1D Lagrange factor in z.
  template <int O, class Write>
  static void silvester(const Group& g, const Point& x, const Write& write) {
    const int sd = g.simplex_dim;
    const int nv = sd + 1;
    const int K = g.degree;
    thread_local std::vector<T> P, D, E;  // nv x (K + 1): factor value and derivatives along s_v
    P.resize(static_cast<std::size_t>(nv * (K + 1)));
    D.resize(P.size());
    E.resize(P.size());
    thread_local std::vector<Jet1<T>> Z;  // 1D Lagrange factors in z (prism)
    if (sd < Dim) {
      const Lagrange1D<T>& basis = g.lagrange[2];
      Z.resize(static_cast<std::size_t>(basis.size()));
      if constexpr (O == 0) {
        thread_local std::vector<T> values;
        values.resize(Z.size());
        basis.values(x(Dim - 1), values.data());
        for (std::size_t i = 0; i < Z.size(); ++i) Z[i] = {values[i], T(0), T(0)};
      } else {
        basis.jets(x(Dim - 1), Z.data());
      }
    }
    std::array<T, 4> lambda{};
    lambda[0] = T(1);
    for (int i = 0; i < sd; ++i) {
      lambda[static_cast<std::size_t>(i + 1)] = x(i);
      lambda[0] -= x(i);
    }
    for (int v = 0; v < nv; ++v) {
      const T s = g.scale * lambda[static_cast<std::size_t>(v)] - g.offsets[static_cast<std::size_t>(v)];
      T* p = &P[static_cast<std::size_t>(v * (K + 1))];
      T* d = &D[static_cast<std::size_t>(v * (K + 1))];
      T* e = &E[static_cast<std::size_t>(v * (K + 1))];
      p[0] = T(1);
      d[0] = T(0);
      e[0] = T(0);
      for (int m = 0; m < K; ++m) {
        const T factor = (s - T(m)) / T(m + 1), inverse = T(1) / T(m + 1);
        p[m + 1] = p[m] * factor;
        if constexpr (O >= 1) d[m + 1] = d[m] * factor + p[m] * inverse;
        if constexpr (O >= 2) e[m + 1] = e[m] * factor + 2 * d[m] * inverse;
      }
    }
    // Chain rule: d s_v / d x_a = scale * d lambda_v / d x_a, with lambda_0 = 1 - sum x and lambda_{a+1} = x_a
    // (a < sd).
    const auto ds = [&g, sd](int v, int a) {
      if (a >= sd) return T(0);
      return v == 0 ? -g.scale : (v == a + 1 ? g.scale : T(0));
    };
    for (std::size_t f = 0; f < g.rows.size(); ++f) {
      const std::array<int, 4>& j = g.indices[f];
      std::array<T, 4> pv{}, dv{}, ev{};
      for (int v = 0; v < nv; ++v) {
        const std::size_t at = static_cast<std::size_t>(v * (K + 1) + j[static_cast<std::size_t>(v)]);
        pv[static_cast<std::size_t>(v)] = P[at];
        dv[static_cast<std::size_t>(v)] = D[at];
        ev[static_cast<std::size_t>(v)] = E[at];
      }
      J<O> s;
      s.v = T(1);
      for (int v = 0; v < nv; ++v) s.v *= pv[static_cast<std::size_t>(v)];
      if constexpr (O >= 1) {
        std::array<T, 4> gs{};  // derivative along s_v
        for (int v = 0; v < nv; ++v) {
          T prod = dv[static_cast<std::size_t>(v)];
          for (int w = 0; w < nv; ++w)
            if (w != v) prod *= pv[static_cast<std::size_t>(w)];
          gs[static_cast<std::size_t>(v)] = prod;
        }
        for (int a = 0; a < Dim; ++a) {
          T sum = T(0);
          for (int v = 0; v < nv; ++v) sum += ds(v, a) * gs[static_cast<std::size_t>(v)];
          s.g[static_cast<std::size_t>(a)] = sum;
        }
        if constexpr (O >= 2) {
          std::array<T, 16> hs{};
          for (int v = 0; v < nv; ++v)
            for (int w = 0; w < nv; ++w) {
              T prod = v == w ? ev[static_cast<std::size_t>(v)] : dv[static_cast<std::size_t>(v)] * dv[static_cast<std::size_t>(w)];
              for (int u = 0; u < nv; ++u)
                if (u != v && u != w) prod *= pv[static_cast<std::size_t>(u)];
              hs[static_cast<std::size_t>(nv * v + w)] = prod;
            }
          for (int a = 0; a < Dim; ++a)
            for (int b = 0; b < Dim; ++b) {
              T sum = T(0);
              for (int v = 0; v < nv; ++v)
                for (int w = 0; w < nv; ++w) sum += ds(v, a) * hs[static_cast<std::size_t>(nv * v + w)] * ds(w, b);
              s.h[static_cast<std::size_t>(Dim * a + b)] = sum;
            }
        }
      }
      if constexpr (Dim == 3) {
        if (sd < Dim) {
          const Jet1<T>& z = Z[static_cast<std::size_t>(j[3])];
          J<O> factor;
          factor.v = z.v;
          if constexpr (O >= 1) factor.g[2] = z.d1;
          if constexpr (O >= 2) factor.h[8] = z.d2;
          s = s * factor;
        }
      }
      write(f, s);
    }
  }

  /// Tensor products of 1D Lagrange bases.
  template <int O, class Write>
  static void tensor(const Group& g, const Point& x, const Write& write) {
    thread_local std::array<std::vector<Jet1<T>>, 3> L;
    for (int d = 0; d < Dim; ++d) {
      const Lagrange1D<T>& basis = g.lagrange[static_cast<std::size_t>(d)];
      auto& l = L[static_cast<std::size_t>(d)];
      l.resize(static_cast<std::size_t>(basis.size()));
      if constexpr (O == 0) {
        thread_local std::vector<T> values;
        values.resize(l.size());
        basis.values(x(d), values.data());
        for (std::size_t i = 0; i < l.size(); ++i) l[i] = {values[i], T(0), T(0)};
      } else {
        basis.jets(x(d), l.data());
      }
    }
    for (std::size_t f = 0; f < g.rows.size(); ++f) {
      const std::array<int, 4>& idx = g.indices[f];
      std::array<Jet1<T>, 3> factor{};
      for (int d = 0; d < Dim; ++d) factor[static_cast<std::size_t>(d)] = L[static_cast<std::size_t>(d)][static_cast<std::size_t>(idx[static_cast<std::size_t>(d)])];
      J<O> s;
      s.v = T(1);
      for (int d = 0; d < Dim; ++d) s.v *= factor[static_cast<std::size_t>(d)].v;
      if constexpr (O >= 1) {
        for (int a = 0; a < Dim; ++a) {
          T prod = factor[static_cast<std::size_t>(a)].d1;
          for (int d = 0; d < Dim; ++d)
            if (d != a) prod *= factor[static_cast<std::size_t>(d)].v;
          s.g[static_cast<std::size_t>(a)] = prod;
        }
        if constexpr (O >= 2)
          for (int a = 0; a < Dim; ++a)
            for (int b = 0; b < Dim; ++b) {
              T prod = a == b ? factor[static_cast<std::size_t>(a)].d2 : factor[static_cast<std::size_t>(a)].d1 * factor[static_cast<std::size_t>(b)].d1;
              for (int d = 0; d < Dim; ++d)
                if (d != a && d != b) prod *= factor[static_cast<std::size_t>(d)].v;
              s.h[static_cast<std::size_t>(Dim * a + b)] = prod;
            }
      }
      write(f, s);
    }
  }

  template <int O>
  void write(Quantity quantity, int direction, Eigen::Index q, const Point& x, const Group& g, std::size_t f,
             const J<O>& s, MatrixOut<T>& out) const {
    const int row = g.rows[f];
    if (!vector_) {
      switch (quantity) {
        case Quantity::value:
          out(row, q) = s.v;
          break;
        case Quantity::gradient:
          if constexpr (O >= 1)
            for (int a = 0; a < Dim; ++a) out(row, Dim * q + a) = s.g[static_cast<std::size_t>(a)];
          break;
        case Quantity::partial:
          if constexpr (O >= 1) out(row, q) = s.g[static_cast<std::size_t>(direction)];
          break;
        case Quantity::hessian:
          if constexpr (O >= 2)
            for (int a = 0; a < Dim * Dim; ++a) out(row, Dim * Dim * q + a) = s.h[static_cast<std::size_t>(a)];
          break;
        case Quantity::laplacian:
          if constexpr (O >= 2) {
            T sum = T(0);
            for (int a = 0; a < Dim; ++a) sum += s.h[static_cast<std::size_t>(Dim * a + a)];
            out(row, q) = sum;
          }
          break;
        default:
          break;
      }
      return;
    }
    const Eigen::Matrix<T, Dim, 1> field = g.a[f] + g.b[f] * x;
    switch (quantity) {
      case Quantity::value:
        for (int a = 0; a < Dim; ++a) out(row, Dim * q + a) = s.v * field(a);
        break;
      case Quantity::divergence:
        if constexpr (O >= 1) {
          T div = s.v * g.b[f].trace();
          for (int a = 0; a < Dim; ++a) div += s.g[static_cast<std::size_t>(a)] * field(a);
          out(row, q) = div;
        }
        break;
      case Quantity::curl:
        if constexpr (O >= 1) {
          const auto& B = g.b[f];
          if constexpr (Dim == 2) {
            out(row, q) = s.g[0] * field(1) - s.g[1] * field(0) + s.v * (B(1, 0) - B(0, 1));
          } else if constexpr (Dim == 3) {
            out(row, 3 * q + 0) = s.g[1] * field(2) - s.g[2] * field(1) + s.v * (B(2, 1) - B(1, 2));
            out(row, 3 * q + 1) = s.g[2] * field(0) - s.g[0] * field(2) + s.v * (B(0, 2) - B(2, 0));
            out(row, 3 * q + 2) = s.g[0] * field(1) - s.g[1] * field(0) + s.v * (B(1, 0) - B(0, 1));
          }
        }
        break;
      default:
        break;
    }
  }

  int size_;
  bool vector_;
  std::vector<Group> groups_;
};

/// Orthonormal polynomials of module 0 (DG modal basis).
template <class T, int Dim>
class OrthonormalKernel final : public Kernel<T, Dim> {
 public:
  explicit OrthonormalKernel(const KernelSpec& spec)
      : shape_(spec.shape), space_(spec.space), degrees_(orders(spec.degrees)), size_(spec.size) {}

  void evaluate(Quantity quantity, int direction, PointsIn<T, Dim> x, MatrixOut<T> out) const override {
    switch (quantity) {
      case Quantity::value:
        orthonormal_polynomials<T, Dim>(shape_, degrees_, space_, x, out, 0);
        break;
      case Quantity::gradient:
        orthonormal_polynomials<T, Dim>(shape_, degrees_, space_, x, out, 1);
        break;
      case Quantity::hessian:
        orthonormal_polynomials<T, Dim>(shape_, degrees_, space_, x, out, 2);
        break;
      case Quantity::partial:
      case Quantity::laplacian: {
        const bool partial = quantity == Quantity::partial;
        const Eigen::Index width = partial ? Dim : Dim * Dim;
        thread_local std::vector<T> buffer;
        buffer.resize(static_cast<std::size_t>(size_ * width * x.cols()));
        Eigen::Map<Matrix<T>> scratch(buffer.data(), size_, width * x.cols());
        orthonormal_polynomials<T, Dim>(shape_, degrees_, space_, x, scratch, partial ? 1 : 2);
        for (Eigen::Index q = 0; q < x.cols(); ++q) {
          if (partial) {
            out.col(q) = scratch.col(Dim * q + direction);
          } else {
            out.col(q).setZero();
            for (int a = 0; a < Dim; ++a) out.col(q) += scratch.col(Dim * Dim * q + Dim * a + a);
          }
        }
        break;
      }
      default:
        break;
    }
  }

 private:
  static Orders orders(const std::array<int, 3>& p) {
    if constexpr (Dim <= 1) return Orders(p[0]);
    else if constexpr (Dim == 2) return p[0] == p[1] ? Orders(p[0]) : Orders{p[0], p[1]};
    else return p[0] == p[1] && p[1] == p[2] ? Orders(p[0]) : Orders{p[0], p[1], p[2]};
  }

  Shape shape_;
  PolynomialSpace space_;
  Orders degrees_;
  int size_;
};

/// Spanning sets of the spaces without a closed-form basis on the quadrangle and the hexahedron, in the coordinates
/// xi = 2 x - 1 for the extra terms:
/// - scalar (serendipity): the orthonormal polynomials of P_k, then the extra monomials; values, gradients, partial
///   derivatives, Hessians and Laplacians;
/// - vector (BDM, N2): e_c times the orthonormal polynomials of P_k (component after component), then the extra
///   polynomial vector fields; values, divergences and curls.
template <class T, int Dim>
class SpanKernel final : public Kernel<T, Dim> {
 public:
  explicit SpanKernel(const KernelSpec& spec) : shape_(spec.shape), k_(spec.degrees[0]), vector_(spec.vector) {
    for (const std::vector<KernelSpec::Monomial>& field : spec.extras) {
      std::vector<Term> terms;
      for (const KernelSpec::Monomial& m : field) {
        terms.push_back(Term{m.component, static_cast<T>(m.coefficient), m.exponents});
        for (int d = 0; d < Dim; ++d) top_ = std::max(top_, m.exponents[static_cast<std::size_t>(d)]);
      }
      extras_.push_back(std::move(terms));
    }
  }

  void evaluate(Quantity quantity, int direction, PointsIn<T, Dim> x, MatrixOut<T> out) const override {
    if constexpr (Dim >= 2) {
      if (vector_)
        run(quantity, x, out);
      else
        run_scalar(quantity, direction, x, out);
    }
  }

 private:
  struct Term {
    int component;
    T coefficient;
    std::array<int, 3> exponents;
  };

  /// Scalar spanning set: P_k, then the extra monomials.
  void run_scalar(Quantity quantity, int direction, PointsIn<T, Dim> x, MatrixOut<T>& out) const {
    const int order = quantity == Quantity::value ? 0 : (quantity == Quantity::gradient || quantity == Quantity::partial ? 1 : 2);
    const int width = order == 0 ? 1 : (order == 1 ? Dim : Dim * Dim);
    const int m = orthonormal_size(shape_, k_, PolynomialSpace::total_degree);
    const Eigen::Index n = x.cols();
    thread_local std::vector<T> buffer;
    buffer.resize(static_cast<std::size_t>(m * width * n));
    Eigen::Map<Matrix<T>> p(buffer.data(), m, width * n);
    orthonormal_polynomials<T, Dim>(shape_, k_, PolynomialSpace::total_degree, x, p, order);
    thread_local std::vector<T> powers;  // powers[(top + 1) d + e] = xi_d^e
    powers.resize(static_cast<std::size_t>((top_ + 1) * Dim));
    const auto power = [&](int d, int e) { return e < 0 ? T(0) : powers[static_cast<std::size_t>((top_ + 1) * d + e)]; };
    // Derivative of a monomial along x_a then x_b (-1: none); d/dx = 2 d/dxi.
    const auto derivative = [&](const Term& t, int a, int b) {
      std::array<int, 3> e = t.exponents;
      T c = t.coefficient;
      for (int d : {a, b})
        if (d >= 0) {
          c *= T(2 * e[static_cast<std::size_t>(d)]);
          --e[static_cast<std::size_t>(d)];
        }
      if (c == T(0)) return T(0);
      for (int d = 0; d < Dim; ++d) c *= power(d, e[static_cast<std::size_t>(d)]);
      return c;
    };
    for (Eigen::Index q = 0; q < n; ++q) {
      for (int d = 0; d < Dim; ++d) {
        const T xi = 2 * x(d, q) - 1;
        T v = T(1);
        for (int e = 0; e <= top_; ++e, v *= xi) powers[static_cast<std::size_t>((top_ + 1) * d + e)] = v;
      }
      for (std::size_t f = 0; f <= extras_.size(); ++f) {
        // Row m + f is the extra monomial f; the loop's last pass copies the orthonormal polynomials.
        const bool polynomials = f == extras_.size();
        const auto at = [&](int a, int b) {
          if (polynomials) return T(0);
          T s = T(0);
          for (const Term& t : extras_[f]) s += derivative(t, a, b);
          return s;
        };
        const Eigen::Index row = m + static_cast<Eigen::Index>(f);
        switch (quantity) {
          case Quantity::value:
            if (polynomials)
              out.col(q).head(m) = p.col(q);
            else
              out(row, q) = at(-1, -1);
            break;
          case Quantity::gradient:
            for (int a = 0; a < Dim; ++a) {
              if (polynomials)
                out.col(Dim * q + a).head(m) = p.col(Dim * q + a);
              else
                out(row, Dim * q + a) = at(a, -1);
            }
            break;
          case Quantity::partial:
            if (polynomials)
              out.col(q).head(m) = p.col(Dim * q + direction);
            else
              out(row, q) = at(direction, -1);
            break;
          case Quantity::hessian:
            for (int a = 0; a < Dim; ++a)
              for (int b = 0; b < Dim; ++b) {
                const Eigen::Index c = Dim * Dim * q + Dim * a + b;
                if (polynomials)
                  out.col(c).head(m) = p.col(c);
                else
                  out(row, c) = at(a, b);
              }
            break;
          case Quantity::laplacian:
            if (polynomials) {
              out.col(q).head(m).setZero();
              for (int a = 0; a < Dim; ++a) out.col(q).head(m) += p.col(Dim * Dim * q + Dim * a + a);
            } else {
              T s = T(0);
              for (int a = 0; a < Dim; ++a) s += at(a, a);
              out(row, q) = s;
            }
            break;
          default:
            break;
        }
      }
    }
  }

  void run(Quantity quantity, PointsIn<T, Dim> x, MatrixOut<T>& out) const {
    const bool value = quantity == Quantity::value;
    const int m = orthonormal_size(shape_, k_, PolynomialSpace::total_degree);
    const Eigen::Index n = x.cols();
    thread_local std::vector<T> buffer;
    buffer.resize(static_cast<std::size_t>(m * (value ? 1 : Dim) * n));
    Eigen::Map<Matrix<T>> p(buffer.data(), m, (value ? 1 : Dim) * n);
    orthonormal_polynomials<T, Dim>(shape_, k_, PolynomialSpace::total_degree, x, p, value ? 0 : 1);
    out.setZero();
    thread_local std::vector<T> powers;  // powers[(top + 1) d + e] = xi_d^e
    powers.resize(static_cast<std::size_t>((top_ + 1) * Dim));
    for (Eigen::Index q = 0; q < n; ++q) {
      // e_c times the orthonormal polynomials.
      if (value) {
        for (int c = 0; c < Dim; ++c)
          for (int i = 0; i < m; ++i) out(c * m + i, Dim * q + c) = p(i, q);
      } else if (quantity == Quantity::divergence) {
        for (int c = 0; c < Dim; ++c)
          for (int i = 0; i < m; ++i) out(c * m + i, q) = p(i, Dim * q + c);
      } else if (quantity == Quantity::curl) {
        if constexpr (Dim == 2) {
          for (int i = 0; i < m; ++i) {
            out(i, q) = -p(i, 2 * q + 1);  // curl(phi e_x) = -d phi / dy
            out(m + i, q) = p(i, 2 * q);   // curl(phi e_y) = d phi / dx
          }
        } else if constexpr (Dim == 3) {
          for (int i = 0; i < m; ++i) {  // curl(phi e_c) = grad phi x e_c
            const T gx = p(i, 3 * q), gy = p(i, 3 * q + 1), gz = p(i, 3 * q + 2);
            out(i, 3 * q + 1) = gz;
            out(i, 3 * q + 2) = -gy;
            out(m + i, 3 * q) = -gz;
            out(m + i, 3 * q + 2) = gx;
            out(2 * m + i, 3 * q) = gy;
            out(2 * m + i, 3 * q + 1) = -gx;
          }
        }
      }
      // Extra fields: monomials in xi = 2 x - 1, so that d/dx = 2 d/dxi.
      for (int d = 0; d < Dim; ++d) {
        const T xi = 2 * x(d, q) - 1;
        T power = T(1);
        for (int e = 0; e <= top_; ++e, power *= xi) powers[static_cast<std::size_t>((top_ + 1) * d + e)] = power;
      }
      const auto monomial = [&](const std::array<int, 3>& e, int skip) {
        T v = T(1);
        for (int d = 0; d < Dim; ++d)
          if (d != skip) v *= powers[static_cast<std::size_t>((top_ + 1) * d + e[static_cast<std::size_t>(d)])];
        return v;
      };
      // d/dx_a of a term
      const auto derivative = [&](const Term& t, int a) {
        const int e = t.exponents[static_cast<std::size_t>(a)];
        if (e == 0) return T(0);
        return 2 * t.coefficient * T(e) * powers[static_cast<std::size_t>((top_ + 1) * a + e - 1)] * monomial(t.exponents, a);
      };
      for (std::size_t f = 0; f < extras_.size(); ++f) {
        const Eigen::Index row = Dim * m + static_cast<Eigen::Index>(f);
        for (const Term& t : extras_[f]) {
          const int c = t.component;
          if (value) {
            out(row, Dim * q + c) += t.coefficient * monomial(t.exponents, -1);
          } else if (quantity == Quantity::divergence) {
            out(row, q) += derivative(t, c);
          } else if (quantity == Quantity::curl) {
            if constexpr (Dim == 2) {
              out(row, q) += c == 1 ? derivative(t, 0) : -derivative(t, 1);
            } else if constexpr (Dim == 3) {
              // curl_j = sum_a eps_{j a c} d u_c / d x_a
              out(row, 3 * q + (c + 1) % 3) += derivative(t, (c + 2) % 3);
              out(row, 3 * q + (c + 2) % 3) -= derivative(t, (c + 1) % 3);
            }
          }
        }
      }
    }
  }

  Shape shape_;
  int k_;
  bool vector_;
  int top_ = 0;
  std::vector<std::vector<Term>> extras_;
};

template <class T, int Dim>
std::shared_ptr<const Kernel<T, Dim>> make_kernel(const KernelSpec& spec) {
  switch (spec.type) {
    case KernelSpec::Type::orthonormal:
      return std::make_shared<const OrthonormalKernel<T, Dim>>(spec);
    case KernelSpec::Type::span:
      return std::make_shared<const SpanKernel<T, Dim>>(spec);
    default:
      return std::make_shared<const GroupKernel<T, Dim>>(spec);
  }
}

}  // namespace fe::detail
