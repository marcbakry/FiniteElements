#pragma once
/// \file
/// Internal: definitions of the quadrature templates (included by quadrature.hpp).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <tuple>
#include <vector>

#include "fe/reference/detail/tables.hpp"
#include "fe/reference/detail/topology.hpp"
#include "fe/reference/polynomials.hpp"

namespace fe {

template <class T, int Dim>
const QuadratureRule<T, 1>& QuadratureRule<T, Dim>::factor(int d) const {
  if (d < 0 || d >= 3 || factors_[static_cast<std::size_t>(d)] == nullptr)
    detail::invalid_argument("QuadratureRule::factor: the rule on the " + std::string(detail::name(shape_)) +
                             " has no 1D factor in direction " + std::to_string(d));
  return *factors_[static_cast<std::size_t>(d)];
}

namespace detail {

/// Number of points of the 1D rule of a family that is exact up to `order`.
inline int line_points(QuadratureFamily family, int order) noexcept {
  return family == QuadratureFamily::gauss_legendre ? order / 2 + 1 : (order + 4) / 2;
}

/// Checks the orders of a rule on a shape and returns them per direction.
inline std::array<int, 3> rule_orders(Shape shape, const Orders& orders, QuadratureFamily family) {
  const int dim = dimension(shape);
  const std::string where = std::string("quadrature on the ") + name(shape) + ": ";
  if (family == QuadratureFamily::gauss_lobatto && !is_tensor(shape) && shape != Shape::point)
    invalid_argument(where + "Gauss-Lobatto rules only exist on the point, the line, the quadrangle and the hexahedron");
  if (orders.size() != 1 && orders.size() != dim) invalid_argument(where + "give one order, or one per direction");
  if (!orders.isotropic() && !is_tensor(shape))
    invalid_argument(where + "different orders per direction are only allowed on the line, the quadrangle and the "
                             "hexahedron");
  std::array<int, 3> p{orders[0], orders[0], orders[0]};
  for (int d = 0; d < dim; ++d) p[d] = orders[d];
  for (int d = 0; d < 3; ++d)
    if (p[d] < 0) invalid_argument(where + "negative order");
  return p;
}

/// 1D rule on [0, 1] in long double, for the weight (1 - x)^alpha: tabulated if possible, computed otherwise.
struct LongRule {
  std::vector<long double> points, weights;
};

inline LongRule long_line_rule(QuadratureFamily family, int n, int alpha = 0) {
  LongRule rule;
  if (alpha == 0) {
    const tables::LineRule* table =
        family == QuadratureFamily::gauss_legendre ? tables::gauss_legendre(n) : tables::gauss_lobatto(n);
    if (table != nullptr) {
      rule.points.assign(table->points, table->points + n);
      rule.weights.assign(table->weights, table->weights + n);
      return rule;
    }
  }
  Vector<long double> t, w;
  if (family == QuadratureFamily::gauss_legendre)
    gauss_jacobi<long double>(n, static_cast<long double>(alpha), 0.0L, t, w);
  else
    gauss_lobatto_jacobi<long double>(n, static_cast<long double>(alpha), 0.0L, t, w);
  // x = (1 + t) / 2 maps [-1, 1] onto [0, 1], and (1 - t)^alpha dt = 2^(alpha + 1) (1 - x)^alpha dx.
  const long double scale = std::ldexp(1.0L, -(alpha + 1));
  rule.points.resize(static_cast<std::size_t>(n));
  rule.weights.resize(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) {
    rule.points[static_cast<std::size_t>(i)] = (1 + t(i)) / 2;
    rule.weights[static_cast<std::size_t>(i)] = w(i) * scale;
  }
  return rule;
}

/// Distinct coordinate values of an orbit and the label of each barycentric coordinate, sorted so that
/// std::next_permutation enumerates the points of the orbit.
inline void orbit_pattern(const tables::Orbit& orbit, long double* values, int* labels) {
  using tables::OrbitType;
  const long double a = orbit.a, b = orbit.b, c = orbit.c;
  const auto set = [labels](std::initializer_list<int> list) { std::copy(list.begin(), list.end(), labels); };
  switch (orbit.type) {
    case OrbitType::s3:
      values[0] = 1.0L / 3.0L;
      set({0, 0, 0});
      break;
    case OrbitType::s21:
      values[0] = a;
      values[1] = 1 - 2 * a;
      set({0, 0, 1});
      break;
    case OrbitType::s111:
      values[0] = a;
      values[1] = b;
      values[2] = 1 - a - b;
      set({0, 1, 2});
      break;
    case OrbitType::s4:
      values[0] = 0.25L;
      set({0, 0, 0, 0});
      break;
    case OrbitType::s31:
      values[0] = a;
      values[1] = 1 - 3 * a;
      set({0, 0, 0, 1});
      break;
    case OrbitType::s22:
      values[0] = a;
      values[1] = 0.5L - a;
      set({0, 0, 1, 1});
      break;
    case OrbitType::s211:
      values[0] = a;
      values[1] = b;
      values[2] = 1 - 2 * a - b;
      set({0, 0, 1, 2});
      break;
    case OrbitType::s1111:
      values[0] = a;
      values[1] = b;
      values[2] = c;
      values[3] = 1 - a - b - c;
      set({0, 1, 2, 3});
      break;
  }
}

/// Builds the rules and owns them (one cache per T and Dim).
template <class T, int Dim>
struct QuadratureFactory {
  using Rule = QuadratureRule<T, Dim>;

  struct Key {
    Shape shape;
    QuadratureFamily family;
    std::array<int, 3> n;  // points per direction (tensor rules) or degree (simplex rules)
    Shape parent;
    int entity_dim;
    int index;
    std::uintptr_t base;  // address of the rule mapped onto a sub-entity
    bool operator<(const Key& o) const {
      return std::tie(shape, family, n, parent, entity_dim, index, base) <
             std::tie(o.shape, o.family, o.n, o.parent, o.entity_dim, o.index, o.base);
    }
  };

  struct Cache {
    std::mutex mutex;
    std::map<Key, std::unique_ptr<Rule>> rules;
  };

  static Cache& cache() {
    static Cache instance;
    return instance;
  }

  static std::unique_ptr<Rule> make() { return std::unique_ptr<Rule>(new Rule()); }

  /// Cached rule for a key, built by build() on first use.
  template <class Build>
  static const Rule& cached(const Key& key, Build build) {
    Cache& c = cache();
    std::lock_guard<std::mutex> lock(c.mutex);
    auto it = c.rules.find(key);
    if (it == c.rules.end()) it = c.rules.emplace(key, build()).first;
    return *it->second;
  }

  static Key key(Shape shape, QuadratureFamily family, std::array<int, 3> n) {
    return Key{shape, family, n, shape, -1, -1, 0};
  }

  static const Rule& rule(Shape shape, const std::array<int, 3>& p, QuadratureFamily family) {
    if constexpr (Dim == 0) {
      return cached(key(shape, family, {p[0], 0, 0}), [&] {
        std::unique_ptr<Rule> r = make();
        r->shape_ = shape;
        r->family_ = family;
        r->orders_ = p[0];
        r->points_.resize(0, 1);
        r->weights_ = Vector<T>::Ones(1);
        return r;
      });
    } else if constexpr (Dim == 1) {
      const int n = line_points(family, p[0]);
      return cached(key(shape, family, {n, 0, 0}), [&] { return line_rule(family, n); });
    } else {
      if (is_tensor(shape)) {
        std::array<const QuadratureRule<T, 1>*, 3> f{};
        std::array<int, 3> n{0, 0, 0};
        for (int d = 0; d < Dim; ++d) {
          f[static_cast<std::size_t>(d)] = &quadrature<T, 1>(Shape::line, p[static_cast<std::size_t>(d)], family);
          n[static_cast<std::size_t>(d)] = f[static_cast<std::size_t>(d)]->size();
        }
        return cached(key(shape, family, n), [&] { return tensor_rule(shape, family, f); });
      }
      if constexpr (Dim == 3) {
        if (shape == Shape::prism) {
          const QuadratureRule<T, 2>& triangle = quadrature<T, 2>(Shape::triangle, p[0], family);
          const QuadratureRule<T, 1>& line = quadrature<T, 1>(Shape::line, p[0], family);
          return cached(key(shape, family, {triangle.orders()[0], line.size(), 0}),
                        [&] { return prism_rule(triangle, line); });
        }
        if (shape == Shape::pyramid) {
          const int n = p[0] / 2 + 1;
          return cached(key(shape, family, {2 * n - 1, 0, 0}), [&] { return pyramid_rule(n); });
        }
      }
      const tables::SimplexRule* table = Dim == 2 ? tables::triangle(p[0]) : tables::tetrahedron(p[0]);
      if (table != nullptr)
        return cached(key(shape, family, {table->degree, 0, 0}), [&] { return table_rule(shape, *table); });
      const int n = p[0] / 2 + 1;
      return cached(key(shape, family, {2 * n - 1, 1, 0}), [&] { return collapsed_rule(shape, n); });
    }
  }

  /// Dim == 1: Gauss-Legendre or Gauss-Lobatto rule with n points.
  static std::unique_ptr<Rule> line_rule(QuadratureFamily family, int n) {
    const LongRule rule = long_line_rule(family, n);
    std::unique_ptr<Rule> r = make();
    r->shape_ = Shape::line;
    r->family_ = family;
    r->orders_ = family == QuadratureFamily::gauss_legendre ? 2 * n - 1 : 2 * n - 3;
    r->points_.resize(Dim, n);
    r->weights_.resize(n);
    for (int i = 0; i < n; ++i) {
      r->points_(0, i) = static_cast<T>(rule.points[static_cast<std::size_t>(i)]);
      r->weights_(i) = static_cast<T>(rule.weights[static_cast<std::size_t>(i)]);
    }
    if constexpr (Dim == 1) r->factors_[0] = r.get();
    return r;
  }

  /// Quadrangle, hexahedron: tensor product of 1D rules, the first direction varying fastest.
  static std::unique_ptr<Rule> tensor_rule(Shape shape, QuadratureFamily family,
                                           const std::array<const QuadratureRule<T, 1>*, 3>& f) {
    std::unique_ptr<Rule> r = make();
    r->shape_ = shape;
    r->family_ = family;
    r->factors_ = f;
    std::array<int, 3> size{1, 1, 1}, order{0, 0, 0};
    for (std::size_t d = 0; d < Dim; ++d) {
      size[d] = f[d]->size();
      order[d] = f[d]->orders()[0];
    }
    r->points_.resize(Dim, size[0] * size[1] * size[2]);
    r->weights_.resize(size[0] * size[1] * size[2]);
    int q = 0;
    for (int k = 0; k < size[2]; ++k)
      for (int j = 0; j < size[1]; ++j)
        for (int i = 0; i < size[0]; ++i, ++q) {
          const std::array<int, 3> index{i, j, k};
          T w = T(1);
          for (std::size_t d = 0; d < Dim; ++d) {
            r->points_(static_cast<Eigen::Index>(d), q) = f[d]->points()(0, index[d]);
            w *= f[d]->weights()(index[d]);
          }
          r->weights_(q) = w;
        }
    bool isotropic = true;
    for (std::size_t d = 1; d < Dim; ++d) isotropic = isotropic && f[d] == f[0];
    r->symmetric_ = isotropic;
    if (isotropic)
      r->orders_ = order[0];
    else if constexpr (Dim == 2)
      r->orders_ = Orders{order[0], order[1]};
    else
      r->orders_ = Orders{order[0], order[1], order[2]};
    return r;
  }

  /// Triangle, tetrahedron: tabulated symmetric rule, expanded orbit by orbit.
  static std::unique_ptr<Rule> table_rule(Shape shape, const tables::SimplexRule& table) {
    std::unique_ptr<Rule> r = make();
    r->shape_ = shape;
    r->family_ = QuadratureFamily::gauss_legendre;
    r->orders_ = table.degree;
    r->points_.resize(Dim, table.num_points);
    r->weights_.resize(table.num_points);
    const long double measure = detail::measure(shape);
    int q = 0;
    for (int o = 0; o < table.num_orbits; ++o) {
      long double values[4] = {0, 0, 0, 0};
      int labels[4] = {0, 0, 0, 0};
      orbit_pattern(table.orbits[o], values, labels);
      do {
        // lambda_0 = 1 - x - y (- z) and lambda_i = x_{i-1}
        for (int i = 0; i < Dim; ++i) r->points_(i, q) = static_cast<T>(values[labels[i + 1]]);
        r->weights_(q) = static_cast<T>(table.orbits[o].weight * measure);
        ++q;
      } while (std::next_permutation(labels, labels + Dim + 1));
    }
    FE_ASSERT(q == table.num_points);
    return r;
  }

  /// Triangle, tetrahedron above the tabulated orders: collapsed Gauss-Jacobi rule with n points per direction,
  /// exact up to 2n - 1.
  static std::unique_ptr<Rule> collapsed_rule(Shape shape, int n) {
    std::unique_ptr<Rule> r = make();
    r->shape_ = shape;
    r->family_ = QuadratureFamily::gauss_legendre;
    r->orders_ = 2 * n - 1;
    r->symmetric_ = false;
    // Direction d carries the weight (1 - x_d)^d of the collapsed coordinates.
    std::array<LongRule, 3> f;
    for (int d = 0; d < Dim; ++d) f[static_cast<std::size_t>(d)] = long_line_rule(QuadratureFamily::gauss_legendre, n, d);
    const int total = Dim == 2 ? n * n : n * n * n;
    r->points_.resize(Dim, total);
    r->weights_.resize(total);
    int q = 0;
    if constexpr (Dim == 2) {
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i, ++q) {
          const long double u = f[0].points[static_cast<std::size_t>(i)], v = f[1].points[static_cast<std::size_t>(j)];
          r->points_(0, q) = static_cast<T>(u * (1 - v));
          r->points_(1, q) = static_cast<T>(v);
          r->weights_(q) = static_cast<T>(f[0].weights[static_cast<std::size_t>(i)] * f[1].weights[static_cast<std::size_t>(j)]);
        }
    } else {
      for (int k = 0; k < n; ++k)
        for (int j = 0; j < n; ++j)
          for (int i = 0; i < n; ++i, ++q) {
            const long double u = f[0].points[static_cast<std::size_t>(i)], v = f[1].points[static_cast<std::size_t>(j)],
                              w = f[2].points[static_cast<std::size_t>(k)];
            r->points_(0, q) = static_cast<T>(u * (1 - v) * (1 - w));
            r->points_(1, q) = static_cast<T>(v * (1 - w));
            r->points_(2, q) = static_cast<T>(w);
            r->weights_(q) = static_cast<T>(f[0].weights[static_cast<std::size_t>(i)] * f[1].weights[static_cast<std::size_t>(j)] *
                                            f[2].weights[static_cast<std::size_t>(k)]);
          }
    }
    return r;
  }

  /// Prism: product of a triangle rule (fastest) and a line rule in z. Symmetric if the triangle rule is.
  static std::unique_ptr<Rule> prism_rule(const QuadratureRule<T, 2>& triangle, const QuadratureRule<T, 1>& line) {
    std::unique_ptr<Rule> r = make();
    r->shape_ = Shape::prism;
    r->family_ = QuadratureFamily::gauss_legendre;
    r->orders_ = std::min(triangle.orders()[0], line.orders()[0]);
    r->symmetric_ = triangle.symmetric();
    const int nt = triangle.size(), nl = line.size();
    r->points_.resize(Dim, nt * nl);
    r->weights_.resize(nt * nl);
    int q = 0;
    for (int k = 0; k < nl; ++k)
      for (int i = 0; i < nt; ++i, ++q) {
        r->points_(0, q) = triangle.points()(0, i);
        r->points_(1, q) = triangle.points()(1, i);
        r->points_(2, q) = line.points()(0, k);
        r->weights_(q) = triangle.weights()(i) * line.weights()(k);
      }
    return r;
  }

  /// Pyramid: collapsed rule with n points per direction, exact up to 2n - 1. Gauss-Legendre in u and v,
  /// Gauss-Jacobi for the weight (1 - w)^2 in w, and x = u (1 - w), y = v (1 - w), z = w. Not symmetric.
  static std::unique_ptr<Rule> pyramid_rule(int n) {
    std::unique_ptr<Rule> r = make();
    r->shape_ = Shape::pyramid;
    r->family_ = QuadratureFamily::gauss_legendre;
    r->orders_ = 2 * n - 1;
    r->symmetric_ = false;
    const LongRule base = long_line_rule(QuadratureFamily::gauss_legendre, n);
    const LongRule height = long_line_rule(QuadratureFamily::gauss_legendre, n, 2);
    r->points_.resize(Dim, n * n * n);
    r->weights_.resize(n * n * n);
    int q = 0;
    for (std::size_t k = 0; k < static_cast<std::size_t>(n); ++k)
      for (std::size_t j = 0; j < static_cast<std::size_t>(n); ++j)
        for (std::size_t i = 0; i < static_cast<std::size_t>(n); ++i, ++q) {
          const long double w = height.points[k];
          r->points_(0, q) = static_cast<T>(base.points[i] * (1 - w));
          r->points_(1, q) = static_cast<T>(base.points[j] * (1 - w));
          r->points_(2, q) = static_cast<T>(w);
          r->weights_(q) = static_cast<T>(base.weights[i] * base.weights[j] * height.weights[k]);
        }
    return r;
  }

  /// Rule on a sub-entity of dimension 0 to Dim - 1.
  static const Rule& entity_rule(const ReferenceElement<T, Dim>& element, int entity_dim, int index, const Orders& orders,
                                 QuadratureFamily family) {
    switch (entity_dim) {
      case 0:
        return entity_rule_of_dim<0>(element, index, orders, family);
      case 1:
        if constexpr (Dim > 1) return entity_rule_of_dim<1>(element, index, orders, family);
        break;
      case 2:
        if constexpr (Dim > 2) return entity_rule_of_dim<2>(element, index, orders, family);
        break;
      default:
        break;
    }
    invalid_argument("entity_quadrature: invalid sub-entity dimension " + std::to_string(entity_dim));
  }

  template <int EDim>
  static const Rule& entity_rule_of_dim(const ReferenceElement<T, Dim>& element, int index, const Orders& orders,
                                        QuadratureFamily family) {
    const Shape shape = element.entity_shape(EDim, index);
    const QuadratureRule<T, EDim>& base = quadrature<T, EDim>(shape, orders, family);
    const Key k{shape, family, {0, 0, 0}, element.shape(), EDim, index, reinterpret_cast<std::uintptr_t>(&base)};
    return cached(k, [&] {
      const AffineMap<T, Dim, EDim>& map = element.template entity_map<EDim>(index);
      std::unique_ptr<Rule> r = make();
      r->shape_ = shape;
      r->family_ = family;
      r->orders_ = base.orders();
      r->symmetric_ = base.symmetric();
      r->points_ = (map.jacobian * base.points()).colwise() + map.origin;
      T scale = T(1);
      if constexpr (EDim > 0) scale = std::sqrt((map.jacobian.transpose() * map.jacobian).determinant());
      r->weights_ = base.weights() * scale;
      if (is_tensor(shape))
        for (int d = 0; d < EDim; ++d) r->factors_[static_cast<std::size_t>(d)] = &base.factor(d);
      return r;
    });
  }
};

}  // namespace detail

template <class T, int Dim>
const QuadratureRule<T, Dim>& quadrature(Shape shape, Orders orders, QuadratureFamily family) {
  if (dimension(shape) != Dim)
    detail::invalid_argument("quadrature: the " + std::string(detail::name(shape)) + " does not have dimension " +
                             std::to_string(Dim));
  return detail::QuadratureFactory<T, Dim>::rule(shape, detail::rule_orders(shape, orders, family), family);
}

template <class T, int Dim>
const QuadratureRule<T, Dim>& entity_quadrature(Shape parent, int entity_dim, int index, Orders orders,
                                                QuadratureFamily family) {
  const ReferenceElement<T, Dim>& element = reference_element<T, Dim>(parent);
  if (entity_dim < 0 || entity_dim > Dim)
    detail::invalid_argument("entity_quadrature: the sub-entity dimension must be between 0 and " + std::to_string(Dim));
  if (index < 0 || index >= element.num_entities(entity_dim))
    detail::invalid_argument("entity_quadrature: the " + std::string(detail::name(parent)) + " has no sub-entity " +
                             std::to_string(index) + " of dimension " + std::to_string(entity_dim));
  if (entity_dim == Dim) return quadrature<T, Dim>(parent, orders, family);
  return detail::QuadratureFactory<T, Dim>::entity_rule(element, entity_dim, index, orders, family);
}

}  // namespace fe
