// Scalar families: Lagrange, DG (orthonormal modal) and DG_points (discontinuous Lagrange).

#include <algorithm>
#include <functional>

#include "builder.hpp"
#include "nodes.hpp"
#include "point_sets.hpp"

namespace fe::detail {
namespace {

bool is_simplex_cell(Shape shape) { return shape == Shape::triangle || shape == Shape::tetrahedron; }

/// Monomials of the serendipity space S_p beyond P_p: total degree in (p, p + Dim] and superlinear degree (degree in
/// the variables of exponent >= 2) at most p.
std::vector<std::vector<KernelSpec::Monomial>> serendipity_extras(int dim, int p) {
  std::vector<std::vector<KernelSpec::Monomial>> extras;
  for (int total = p + 1; total <= p + dim; ++total)
    for (int c = 0; c <= (dim == 3 ? total : 0); ++c)
      for (int b = 0; b <= total - c; ++b) {
        const std::array<int, 3> e{total - b - c, b, c};
        int superlinear = 0;
        for (int v : e)
          if (v >= 2) superlinear += v;
        if (superlinear <= p) extras.push_back({KernelSpec::Monomial{0, R(1), e}});
      }
  return extras;
}

/// Serendipity (Arnold-Awanou 2011) on the quadrangle and the hexahedron: values at the vertices, at the interior
/// points of the closed 1D nodes on the edges (as Lagrange), at the open Padua points of degree p - 4 inside the faces
/// (interior of the quadrangle, faces of the hexahedron) and at the open Leja-layered Padua points of degree p - 6
/// inside the hexahedron. On a face of dimension d, the functions with vanishing traces are the bubble (degree 2d)
/// times P_{p-2d}, so these points are unisolvent. The basis is obtained by a solve on P_p plus the extra monomials.
template <int Dim>
ElementData<R, Dim> serendipity(const ElementKey& key) {
  ElementData<R, Dim> data;
  data.key = key;
  data.map_type = MapType::identity;
  if constexpr (Dim >= 2) {
    const int p = key.orders[0];
    const auto& reference = reference_element<R, Dim>(key.shape);
    DofBuilder<Dim> builder;
    for (int v = 0; v < reference.num_entities(0); ++v)
      builder.point(0, v, reference.vertices().col(v), RPoint<Dim>::Zero(), false);
    const std::vector<R> nodes = nodes_1d(key.options.nodes, p);
    for (int e = 0; e < reference.num_entities(1); ++e) {
      const auto& map = reference.template entity_map<1>(e);
      for (int i = 1; i < p; ++i)
        builder.point(1, e, RPoint<Dim>(map.origin + map.jacobian.col(0) * nodes[static_cast<std::size_t>(i)]),
                      RPoint<Dim>::Zero(), false);
    }
    if (p >= 4) {
      const std::vector<RPoint<2>> face = total_degree_points<2>(p - 4, true);
      if constexpr (Dim == 2) {
        for (const RPoint<2>& y : face) builder.point(2, 0, y, RPoint<2>::Zero(), false);
      } else {
        for (int f = 0; f < reference.num_entities(2); ++f) {
          const auto& map = reference.template entity_map<2>(f);
          for (const RPoint<2>& y : face) builder.point(2, f, RPoint<Dim>(map.origin + map.jacobian * y), RPoint<Dim>::Zero(), false);
        }
      }
    }
    if constexpr (Dim == 3)
      if (p >= 6)
        for (const RPoint<3>& y : total_degree_points<3>(p - 6, true)) builder.point(3, 0, y, RPoint<3>::Zero(), false);
    data.spec.type = KernelSpec::Type::span;
    data.spec.vector = false;
    data.spec.shape = key.shape;
    data.spec.degrees = {p, p, p};
    data.spec.extras = serendipity_extras(Dim, p);
    data.spec.size = orthonormal_size(key.shape, p, PolynomialSpace::total_degree) + static_cast<int>(data.spec.extras.size());
    builder.finish(data, 1);
    solve_dual<Dim>(data);
  }
  return data;
}

/// DG_points with the total-degree space on the quadrangle and the hexahedron: Lagrange basis on the Padua-based
/// points, as combinations of the orthonormal polynomials (small solve: these points have no product structure).
template <int Dim>
ElementData<R, Dim> total_degree_points_element(const ElementKey& key) {
  ElementData<R, Dim> data;
  data.key = key;
  data.map_type = MapType::identity;
  if constexpr (Dim >= 2) {
    const int p = key.orders[0];
    data.spec.type = KernelSpec::Type::orthonormal;
    data.spec.shape = key.shape;
    data.spec.degrees = {p, p, p};
    data.spec.space = PolynomialSpace::total_degree;
    data.spec.size = orthonormal_size(key.shape, p, PolynomialSpace::total_degree);
    DofBuilder<Dim> builder;
    for (const RPoint<Dim>& x : total_degree_points<Dim>(p, false)) builder.point(Dim, 0, x, RPoint<Dim>::Zero(), false);
    builder.finish(data, 1);
    solve_dual<Dim>(data);
  }
  return data;
}

template <int Dim>
ElementData<R, Dim> lagrange(const ElementKey& key, bool discontinuous) {
  ElementData<R, Dim> data;
  data.key = key;
  data.map_type = MapType::identity;
  const std::array<int, 3> p = orders_of(key);
  KernelSpec::Group group;
  std::vector<Node<Dim>> nodes;
  const bool simplex = is_simplex_cell(key.shape);
  if (simplex) {
    // Silvester's product formula on the closed lattice (Lagrange) or on the open one (DG_points by default).
    constexpr int nv = Dim + 1;
    const bool open = key.options.nodes == NodeFamily::equispaced_open;
    nodes = simplex_lattice<Dim>(key.shape, p[0], open, !discontinuous);
    group.silvester = true;
    group.degree = p[0];
    group.scale = open ? R(p[0] + nv) : R(p[0]);
    for (int v = 0; v < nv; ++v) group.offsets[static_cast<std::size_t>(v)] = open ? R(1) : R(0);
  } else {
    if (discontinuous && Dim >= 2 && key.options.space == PolynomialSpace::total_degree)
      return total_degree_points_element<Dim>(key);
    group.silvester = false;
    for (int d = 0; d < Dim; ++d) group.nodes[static_cast<std::size_t>(d)] = nodes_1d(key.options.nodes, p[static_cast<std::size_t>(d)]);
    nodes = tensor_grid<Dim>(key.shape, group.nodes, !discontinuous);
  }
  sort_by_owner(nodes);

  DofBuilder<Dim> builder;
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    builder.point(nodes[i].owner[0], nodes[i].owner[1], nodes[i].x, RPoint<Dim>::Zero(), false);
    group.indices.push_back(nodes[i].index);
    group.rows.push_back(static_cast<int>(i));
  }
  data.spec.type = KernelSpec::Type::groups;
  data.spec.size = static_cast<int>(nodes.size());
  data.spec.groups.push_back(std::move(group));
  builder.finish(data, 1);
  if (!simplex && Dim >= 1) data.lexicographic = lexicographic_order(nodes);
  return data;
}

template <int Dim>
ElementData<R, Dim> dg(const ElementKey& key) {
  ElementData<R, Dim> data;
  data.key = key;
  data.map_type = MapType::identity;
  const std::array<int, 3> p = orders_of(key);
  data.spec.type = KernelSpec::Type::orthonormal;
  data.spec.shape = key.shape;
  data.spec.degrees = p;
  data.spec.space = key.options.space;
  data.spec.size = orthonormal_size(key.shape, key.orders, key.options.space);

  // L2 projection: DOF i is the mean value of f phi_i.
  const auto& reference = reference_element<R, Dim>(key.shape);
  const auto& rule = quadrature<R, Dim>(key.shape, make_orders(Dim, {2 * p[0], 2 * p[1], 2 * p[2]}));
  RMatrix phi(data.spec.size, rule.size());
  orthonormal_polynomials<R, Dim>(key.shape, key.orders, key.options.space, rule.points(), phi);
  DofBuilder<Dim> builder;
  for (int q = 0; q < rule.size(); ++q) builder.add_point(rule.points().col(q));
  for (int i = 0; i < data.spec.size; ++i) {
    std::vector<typename DofBuilder<Dim>::Term> terms;
    for (int q = 0; q < rule.size(); ++q) terms.push_back({q, {rule.weights()(q) / reference.measure() * phi(i, q), 0, 0}});
    builder.add(Dim, 0, reference.centroid(), RPoint<Dim>::Zero(), std::move(terms));
  }
  builder.finish(data, 1);
  if (Dim >= 1 && is_tensor(key.shape) && key.options.space == PolynomialSpace::tensor) {
    data.lexicographic.resize(static_cast<std::size_t>(data.size));
    for (int i = 0; i < data.size; ++i) data.lexicographic[static_cast<std::size_t>(i)] = i;
  }
  return data;
}

}  // namespace

template <int Dim>
ElementData<R, Dim> build_scalar(const ElementKey& key) {
  switch (key.family) {
    case Family::Lagrange:
      return lagrange<Dim>(key, false);
    case Family::Serendipity:
      return serendipity<Dim>(key);
    case Family::DG:
      return dg<Dim>(key);
    case Family::DG_points:
      return lagrange<Dim>(key, true);
    default:
      internal_error("build_scalar: not a scalar family");
  }
}

template ElementData<R, 0> build_scalar<0>(const ElementKey&);
template ElementData<R, 1> build_scalar<1>(const ElementKey&);
template ElementData<R, 2> build_scalar<2>(const ElementKey&);
template ElementData<R, 3> build_scalar<3>(const ElementKey&);

}  // namespace fe::detail
