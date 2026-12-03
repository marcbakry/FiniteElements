// Scalar families: Lagrange, DG (orthonormal modal) and DG_points (discontinuous Lagrange).

#include <algorithm>
#include <cmath>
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

/// Triangle lattice of degree q at height z for the prism: closed (j / q, the centroid for q = 0) or open
/// ((j + 1) / (q + 3)), j[0] along x fastest. Calls f(point, barycentric multi-index).
template <class F>
void prism_layer(int q, bool open, R z, F f) {
  for_each_lattice_index<2>(q, [&](const std::array<int, 3>& j) {
    RPoint<3> x;
    for (int d = 0; d < 2; ++d) {
      const R jd = R(j[static_cast<std::size_t>(d)]);
      x(d) = open ? (jd + 1) / R(q + 3) : (q == 0 ? R(1) / R(3) : jd / R(q));
    }
    x(2) = z;
    f(x, std::array<int, 4>{q - j[0] - j[1], j[0], j[1], 0});
  });
}

/// DG_points with the total-degree space on the prism: layers z_k (k = 0..p) carrying triangle lattices of degree
/// p - k, closed (z_k = k / p) or open (z_k = (k + 1) / (p + 2)). A polynomial of P_p that vanishes on layer 0 is
/// divisible by z - z_0, and so on, so these points are unisolvent. Basis by a solve on the orthonormal polynomials.
template <int Dim>
ElementData<R, Dim> prism_total_degree_points(const ElementKey& key) {
  ElementData<R, Dim> data;
  data.key = key;
  data.map_type = MapType::identity;
  if constexpr (Dim == 3) {
    const int p = key.orders[0];
    const bool open = key.options.nodes == NodeFamily::equispaced_open;
    data.spec.type = KernelSpec::Type::orthonormal;
    data.spec.shape = key.shape;
    data.spec.degrees = {p, p, p};
    data.spec.space = PolynomialSpace::total_degree;
    data.spec.size = orthonormal_size(key.shape, p, PolynomialSpace::total_degree);
    DofBuilder<Dim> builder;
    for (int k = 0; k <= p; ++k) {
      const R z = open ? R(k + 1) / R(p + 2) : (p == 0 ? R(0.5) : R(k) / R(p));
      prism_layer(p - k, open, z, [&](const RPoint<3>& x, const std::array<int, 4>&) {
        builder.point(Dim, 0, x, RPoint<Dim>::Zero(), false);
      });
    }
    builder.finish(data, 1);
    solve_dual<Dim>(data);
  }
  return data;
}

/// Lagrange on the prism and the pyramid, closed nodes x = (i, j, k) / p: calls add(d, index, n) for every node n,
/// sub-entity after sub-entity. The nodes of each edge and face come in the order of the interior nodes of its trace
/// element mapped by entity_map, so that traces are selections and the orientation transformations of the lines,
/// triangles and quadrangles apply; the interior nodes follow in their order in `points`.
template <class Add>
void add_by_sub_entity(const ElementKey& key, const std::vector<RPoint<3>>& points, Add add) {
  const int p = key.orders[0];
  // The node at x is (i, j, k) = p x, at position i + j (p + 1) + k (p + 1)^2 of `at`.
  std::vector<int> at(static_cast<std::size_t>((p + 1) * (p + 1) * (p + 1)), -1);
  const auto code = [p](const RPoint<3>& x) {
    int c = 0;
    for (int d = 2; d >= 0; --d) c = c * (p + 1) + static_cast<int>(std::lround(static_cast<double>(x(d) * R(p))));
    return c;
  };
  for (std::size_t n = 0; n < points.size(); ++n) at[static_cast<std::size_t>(code(points[n]))] = static_cast<int>(n);
  std::vector<bool> used(points.size(), false);
  const auto take = [&](int d, int i, const RPoint<3>& x) {
    const int n = at[static_cast<std::size_t>(code(x))];
    if (n < 0 || used[static_cast<std::size_t>(n)] || (points[static_cast<std::size_t>(n)] - x).norm() > R(1e-12))
      internal_error(std::string(name(key.shape)) + ": a node of a sub-entity is missing");
    used[static_cast<std::size_t>(n)] = true;
    add(d, i, static_cast<std::size_t>(n));
  };
  const auto& reference = reference_element<R, 3>(key.shape);
  for (int v = 0; v < reference.num_entities(0); ++v) take(0, v, reference.vertices().col(v));
  for (int e = 0; e < reference.num_entities(1); ++e) {
    ElementKey trace{Family::Lagrange, Shape::point, 1, {}};
    if (!trace_key<3>(key, 1, e, trace)) internal_error("no edge trace");
    const ElementData<R, 1>& line = *master<1>(trace);
    const auto& map = reference.template entity_map<1>(e);
    for (int t : line.entity_dofs[1][0]) take(1, e, map.origin + map.jacobian * line.dof_points.col(t));
  }
  for (int f = 0; f < reference.num_entities(2); ++f) {
    ElementKey trace{Family::Lagrange, Shape::point, 1, {}};
    if (!trace_key<3>(key, 2, f, trace)) internal_error("no face trace");
    const ElementData<R, 2>& face = *master<2>(trace);
    const auto& map = reference.template entity_map<2>(f);
    for (int t : face.entity_dofs[2][0]) take(2, f, map.origin + map.jacobian * face.dof_points.col(t));
  }
  for (std::size_t n = 0; n < points.size(); ++n)
    if (!used[n]) add(3, 0, n);
}

/// Lagrange and DG_points (tensor space) on the prism: the Silvester basis of the triangle in (x, y) times the 1D
/// Lagrange basis in z, on the product of the triangle lattice and the 1D nodes. DG_points: every node is interior,
/// the triangle index fastest, then z. Lagrange: the nodes of each edge and face come in the order of the interior
/// nodes of its trace element, mapped by entity_map, so that traces are selections; the interior nodes follow in the
/// same order as DG_points.
template <int Dim>
ElementData<R, Dim> prism_lagrange(const ElementKey& key, bool discontinuous) {
  if (discontinuous && key.options.space == PolynomialSpace::total_degree) return prism_total_degree_points<Dim>(key);
  ElementData<R, Dim> data;
  data.key = key;
  data.map_type = MapType::identity;
  if constexpr (Dim == 3) {
    const int p = key.orders[0];
    const bool open = key.options.nodes == NodeFamily::equispaced_open;
    KernelSpec::Group group;
    group.silvester = true;
    group.simplex_dim = 2;
    group.degree = p;
    group.scale = open ? R(p + 3) : R(p);
    for (int v = 0; v < 3; ++v) group.offsets[static_cast<std::size_t>(v)] = open ? R(1) : R(0);
    group.nodes[2] = nodes_1d(key.options.nodes, p);

    // All the nodes, the triangle index fastest, then z.
    std::vector<RPoint<3>> points;
    std::vector<std::array<int, 4>> indices;
    for (int k = 0; k <= p; ++k)
      prism_layer(p, open, group.nodes[2][static_cast<std::size_t>(k)], [&](const RPoint<3>& x, std::array<int, 4> j) {
        j[3] = k;
        points.push_back(x);
        indices.push_back(j);
      });
    DofBuilder<Dim> builder;
    const auto add = [&](int d, int i, std::size_t n) {
      builder.point(d, i, points[n], RPoint<Dim>::Zero(), false);
      group.indices.push_back(indices[n]);
      group.rows.push_back(static_cast<int>(group.rows.size()));
    };
    if (discontinuous) {
      for (std::size_t n = 0; n < points.size(); ++n) add(Dim, 0, n);
    } else {
      add_by_sub_entity(key, points, add);
    }
    data.spec.type = KernelSpec::Type::groups;
    data.spec.size = static_cast<int>(group.rows.size());
    data.spec.groups.push_back(std::move(group));
    builder.finish(data, 1);
  }
  return data;
}

/// Points of the pyramid, the first index fastest, in layers of increasing z. With the collapsed coordinates
/// a = x / (1 - z) and b = y / (1 - z), layer k (k = 0..p) carries:
/// - tensor space (rational space of Bergot, Cohen and Durufle), closed: z = k / p and the (p - k + 1)^2 points
///   x = i / p, y = j / p, i, j <= p - k (the Gmsh and Medit nodes); open: z = (k + 1) / (p + 2) and
///   a, b = (i + 1) / (p - k + 2);
/// - total-degree space: the triangle lattice of degree p - k in (a, b), closed with z = k / p or open with
///   z = (k + 1) / (p + 2). A polynomial of P_p that vanishes on layer 0 is divisible by z - z_0, and so on.
/// The closed points of degree 0 are the centroid.
std::vector<RPoint<3>> pyramid_points(int p, bool open, PolynomialSpace space) {
  std::vector<RPoint<3>> points;
  if (!open && p == 0) return {RPoint<3>(R(0.4), R(0.4), R(0.2))};
  for (int k = 0; k <= p; ++k) {
    const int q = p - k;
    const R z = open ? R(k + 1) / R(p + 2) : R(k) / R(p);
    if (space == PolynomialSpace::tensor) {
      for (int j = 0; j <= q; ++j)
        for (int i = 0; i <= q; ++i) {
          const R a = open ? R(i + 1) / R(q + 2) : (q == 0 ? R(0) : R(i) / R(q));
          const R b = open ? R(j + 1) / R(q + 2) : (q == 0 ? R(0) : R(j) / R(q));
          // Closed nodes: x = i / p exactly, rather than a (1 - z).
          points.push_back(open ? RPoint<3>(a * (1 - z), b * (1 - z), z) : RPoint<3>(R(i) / R(p), R(j) / R(p), z));
        }
    } else {
      prism_layer(q, open, z, [&](const RPoint<3>& y, const std::array<int, 4>&) {
        points.push_back(RPoint<3>(y(0) * (1 - z), y(1) * (1 - z), z));
      });
    }
  }
  return points;
}

/// Lagrange and DG_points on the pyramid: nodal basis of the space of the key (Lagrange: the rational space) on the
/// points above, as combinations of the orthonormal polynomials of module 0 (solve in long double). Lagrange orders
/// the nodes sub-entity by sub-entity, as on the prism; DG_points keeps every node interior.
template <int Dim>
ElementData<R, Dim> pyramid_lagrange(const ElementKey& key, bool discontinuous) {
  ElementData<R, Dim> data;
  data.key = key;
  data.map_type = MapType::identity;
  if constexpr (Dim == 3) {
    const int p = key.orders[0];
    const bool open = key.options.nodes == NodeFamily::equispaced_open;
    data.spec.type = KernelSpec::Type::orthonormal;
    data.spec.shape = key.shape;
    data.spec.degrees = {p, p, p};
    data.spec.space = key.options.space;
    data.spec.size = orthonormal_size(key.shape, p, key.options.space);
    const std::vector<RPoint<3>> points = pyramid_points(p, open, key.options.space);
    DofBuilder<Dim> builder;
    const auto add = [&](int d, int i, std::size_t n) { builder.point(d, i, points[n], RPoint<Dim>::Zero(), false); };
    if (discontinuous) {
      for (std::size_t n = 0; n < points.size(); ++n) add(Dim, 0, n);
    } else {
      add_by_sub_entity(key, points, add);
    }
    builder.finish(data, 1);
    solve_dual<Dim>(data);
  }
  return data;
}

template <int Dim>
ElementData<R, Dim> lagrange(const ElementKey& key, bool discontinuous) {
  if (key.shape == Shape::prism) return prism_lagrange<Dim>(key, discontinuous);
  if (key.shape == Shape::pyramid) return pyramid_lagrange<Dim>(key, discontinuous);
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
