// Vector families: RT, BDM (H(div)) and N1, N2 (H(curl)), point and integral versions.
//
// The DOFs of the edges and faces are always those of the trace element, pushed forward: normal or tangential
// component times the DOFs of a DG trace, or the interior DOFs of the 2D element of the same family on the faces of
// the tetrahedron and the hexahedron. Point versions have closed-form bases built to be dual to their DOFs (this is
// checked when they are built); integral versions are obtained from the point basis by a solve (solve_dual). BDM and
// N2 on the quadrangle and the hexahedron have no closed-form point basis: both versions solve on a spanning set.

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <map>

#include "builder.hpp"
#include "nodes.hpp"
#include "point_sets.hpp"

namespace fe::detail {
namespace {

bool second_family(Family f) {
  return f == Family::BDM || f == Family::BDM_points || f == Family::N2 || f == Family::N2_points;
}

Family point_version(Family f) {
  switch (f) {
    case Family::RT:
      return Family::RT_points;
    case Family::BDM:
      return Family::BDM_points;
    case Family::N1:
      return Family::N1_points;
    case Family::N2:
      return Family::N2_points;
    default:
      return f;
  }
}

template <int Dim>
using RSquare = Eigen::Matrix<R, Dim, Dim>;

/// Affine vector field a + B x.
template <int Dim>
struct Field {
  RPoint<Dim> a = RPoint<Dim>::Zero();
  RSquare<Dim> b = RSquare<Dim>::Zero();
  RPoint<Dim> operator()(const RPoint<Dim>& x) const { return a + b * x; }
  Field scaled(R s) const { return Field{s * a, s * b}; }
};

template <int Dim>
Field<Dim> constant_field(const RPoint<Dim>& v) {
  Field<Dim> f;
  f.a = v;
  return f;
}

/// Barycentric coordinate lambda_v = c + g . x of the reference simplex.
template <int Dim>
RPoint<Dim> lambda_gradient(int v) {
  RPoint<Dim> g = RPoint<Dim>::Zero();
  if (v == 0)
    g.setConstant(R(-1));
  else
    g(v - 1) = R(1);
  return g;
}

template <int Dim>
R lambda_constant(int v) {
  return v == 0 ? R(1) : R(0);
}

template <int Dim>
std::array<R, 4> barycentric(const RPoint<Dim>& x) {
  std::array<R, 4> l{};
  l[0] = R(1);
  for (int d = 0; d < Dim; ++d) {
    l[static_cast<std::size_t>(d + 1)] = x(d);
    l[0] -= x(d);
  }
  return l;
}

/// RT_0 function of facet f of a simplex (facet f lies opposite vertex f): (x - v_f) / (Dim |K|).
template <int Dim>
Field<Dim> facet_field(Shape shape, int f) {
  const auto& reference = reference_element<R, Dim>(shape);
  const R scale = R(1) / (R(Dim) * reference.measure());
  Field<Dim> w;
  w.a = -scale * reference.vertices().col(f);
  w.b = scale * RSquare<Dim>::Identity();
  return w;
}

/// Whitney function of the edge (a, b): lambda_a grad lambda_b - lambda_b grad lambda_a.
template <int Dim>
Field<Dim> edge_field(int a, int b) {
  const RPoint<Dim> ga = lambda_gradient<Dim>(a), gb = lambda_gradient<Dim>(b);
  Field<Dim> w;
  w.a = lambda_constant<Dim>(a) * gb - lambda_constant<Dim>(b) * ga;
  w.b = gb * ga.transpose() - ga * gb.transpose();
  return w;
}

template <int Dim>
void add_function(KernelSpec::Group& group, const std::array<int, 4>& index, int row, const Field<Dim>& field) {
  group.indices.push_back(index);
  group.rows.push_back(row);
  std::array<R, 3> a{};
  std::array<R, 9> b{};
  for (int i = 0; i < Dim; ++i) {
    a[static_cast<std::size_t>(i)] = field.a(i);
    for (int j = 0; j < Dim; ++j) b[static_cast<std::size_t>(3 * i + j)] = field.b(i, j);
  }
  group.field_a.push_back(a);
  group.field_b.push_back(b);
}

template <int Dim>
std::array<R, 3> as_coefficient(const RPoint<Dim>& v) {
  std::array<R, 3> c{};
  for (int i = 0; i < Dim; ++i) c[static_cast<std::size_t>(i)] = v(i);
  return c;
}

/// Calls f(i) for the barycentric multi-indices of a sub-entity lattice with all entries >= 1 on the vertices sv of
/// the sub-entity (0 elsewhere), summing to total, in the lattice order of the sub-entity.
template <class F>
void for_each_open_index(const std::vector<int>& sv, int total, F f) {
  const int d = static_cast<int>(sv.size()) - 1;
  const int q = total - static_cast<int>(sv.size());
  if (q < 0) return;
  std::array<int, 3> j{0, 0, 0};
  std::function<void(int, int)> loop = [&](int e, int remaining) {
    if (e < 0) {
      std::array<int, 4> i{};
      int sum = 0;
      for (int t = 1; t <= d; ++t) {
        i[static_cast<std::size_t>(sv[static_cast<std::size_t>(t)])] = j[static_cast<std::size_t>(t - 1)] + 1;
        sum += j[static_cast<std::size_t>(t - 1)];
      }
      i[static_cast<std::size_t>(sv[0])] = q - sum + 1;
      f(i);
      return;
    }
    for (int v = 0; v <= remaining; ++v) {
      j[static_cast<std::size_t>(e)] = v;
      loop(e - 1, remaining - v);
    }
  };
  loop(d - 1, q);
}

// ---------------------------------------------------------------------------------------------------------------
// DOFs of the edges and faces: those of the trace elements, pushed forward
// ---------------------------------------------------------------------------------------------------------------

template <int Dim, int EDim>
void push_trace_dofs(const ElementKey& key, int i, const ElementKey& trace_key, DofBuilder<Dim>& builder) {
  const auto& reference = reference_element<R, Dim>(key.shape);
  const auto& map = reference.template entity_map<EDim>(i);
  const ElementData<R, EDim>& trace = *master<EDim>(trace_key);
  const bool scalar = trace.value_size == 1;
  RPoint<Dim> direction = RPoint<Dim>::Zero();
  if (scalar) {
    if (is_hdiv(key.family))
      direction = reference.facet_normal(i);
    else
      direction = map.jacobian.col(0);
  }
  const int base = static_cast<int>(builder.points.size());
  for (Eigen::Index q = 0; q < trace.interpolation_points.cols(); ++q)
    builder.add_point(map.origin + map.jacobian * trace.interpolation_points.col(q));
  for (int t : trace.entity_dofs[EDim][0]) {
    std::vector<typename DofBuilder<Dim>::Term> terms;
    for (Eigen::Index q = 0; q < trace.interpolation_points.cols(); ++q) {
      RPoint<Dim> c;
      if (scalar) {
        c = trace.interpolation_matrix(t, q) * direction;
      } else {
        Eigen::Matrix<R, EDim, 1> c2;
        for (int a = 0; a < EDim; ++a) c2(a) = trace.interpolation_matrix(t, EDim * q + a);
        c = map.jacobian * c2;
      }
      if (c.cwiseAbs().maxCoeff() != R(0)) terms.push_back({base + static_cast<int>(q), as_coefficient<Dim>(c)});
    }
    const RPoint<Dim> localisation = map.origin + map.jacobian * trace.dof_points.col(t);
    const RPoint<Dim> dof_direction = scalar ? direction : RPoint<Dim>(map.jacobian * trace.dof_directions.col(t));
    builder.add(EDim, i, localisation, dof_direction, std::move(terms));
  }
}

template <int Dim>
void add_sub_entity_dofs(const ElementKey& key, DofBuilder<Dim>& builder) {
  const auto& reference = reference_element<R, Dim>(key.shape);
  for (int d = 1; d < Dim; ++d)
    for (int i = 0; i < reference.num_entities(d); ++i) {
      ElementKey trace{Family::Lagrange, Shape::point, 1, {}};
      if (!trace_key<Dim>(key, d, i, trace)) break;
      if (d == 1) push_trace_dofs<Dim, 1>(key, i, trace, builder);
      if constexpr (Dim >= 3)
        if (d == 2) push_trace_dofs<Dim, 2>(key, i, trace, builder);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Point bases on simplices: RT_points and N1_points (Graglia-Wilton-Peterson construction)
// ---------------------------------------------------------------------------------------------------------------

/// Each basis function is a Lagrange polynomial of degree k on a shifted lattice times the lowest-order function of a
/// facet (RT: (x - v_f) / (Dim |K|)) or of an edge (N1: Whitney). The lattice of a facet or an edge excludes the points
/// of the other facets or edges, so that the function only acts on its own DOFs. At an interior point the DOFs are
/// the coefficients of the field in Dim of the lowest-order functions: those of the facets other than the one facing
/// the nearest vertex m (RT), or those of the edges through m (N1).
template <int Dim>
void gwp(const ElementKey& key, DofBuilder<Dim>& builder, KernelSpec& spec, std::vector<int>& lexicographic) {
  (void)lexicographic;
  const bool hdiv = is_hdiv(key.family);
  const int k = key.orders[0];
  constexpr int nv = Dim + 1;
  const auto& reference = reference_element<R, Dim>(key.shape);
  const int form_dim = hdiv ? Dim - 1 : 1;
  const int nforms = reference.num_entities(form_dim);
  const int total = k + (hdiv ? Dim : 2);  // sum of the lattice indices

  spec.type = KernelSpec::Type::groups;
  spec.vector = true;
  spec.groups.assign(static_cast<std::size_t>(nforms), KernelSpec::Group{});
  std::vector<Field<Dim>> fields(static_cast<std::size_t>(nforms));
  std::vector<std::array<int, 4>> offsets(static_cast<std::size_t>(nforms));
  for (int f = 0; f < nforms; ++f) {
    KernelSpec::Group& g = spec.groups[static_cast<std::size_t>(f)];
    g.silvester = true;
    g.degree = k;
    g.scale = R(total);
    const Indices fv = reference.entity_vertices(form_dim, f);
    for (int v = 0; v < nv; ++v) {
      const bool in_form = std::find(fv.begin(), fv.end(), v) != fv.end();
      offsets[static_cast<std::size_t>(f)][static_cast<std::size_t>(v)] = in_form ? 1 : 0;
      g.offsets[static_cast<std::size_t>(v)] = in_form ? R(1) : R(0);
    }
    fields[static_cast<std::size_t>(f)] = hdiv ? facet_field<Dim>(key.shape, f) : edge_field<Dim>(fv[0], fv[1]);
  }
  const auto lattice = [&](const RPoint<Dim>& x) {
    const std::array<R, 4> l = barycentric<Dim>(x);
    std::array<int, 4> i{};
    for (int v = 0; v < nv; ++v) i[static_cast<std::size_t>(v)] = static_cast<int>(std::lround(l[static_cast<std::size_t>(v)] * R(total)));
    return i;
  };
  const auto shifted = [&](std::array<int, 4> i, int form) {
    for (int v = 0; v < nv; ++v) i[static_cast<std::size_t>(v)] -= offsets[static_cast<std::size_t>(form)][static_cast<std::size_t>(v)];
    return i;
  };
  // Vertex m nearest to a lattice point among some vertices (largest index, ties to the largest label).
  const auto nearest = [](const std::array<int, 4>& i, const std::vector<int>& vertices) {
    int m = vertices[0];
    for (int v : vertices)
      if (i[static_cast<std::size_t>(v)] >= i[static_cast<std::size_t>(m)]) m = v;
    return m;
  };
  // Forms chosen at a point of a sub-entity with vertices sv: facets other than the one facing m (RT), or edges of the
  // sub-entity through m (N1), in increasing order.
  const auto chosen = [&](const std::array<int, 4>& i, const std::vector<int>& sv) {
    const int m = nearest(i, sv);
    std::vector<int> forms;
    for (int f = 0; f < nforms; ++f) {
      const Indices fv = reference.entity_vertices(form_dim, f);
      if (hdiv) {
        if (f != m) forms.push_back(f);
      } else {
        const bool through_m = fv[0] == m || fv[1] == m;
        const bool inside = std::find(sv.begin(), sv.end(), fv[0]) != sv.end() && std::find(sv.begin(), sv.end(), fv[1]) != sv.end();
        if (through_m && inside) forms.push_back(f);
      }
    }
    return forms;
  };

  // Functions of the DOFs of the edges and faces (already in the builder).
  int row = 0;
  for (; row < static_cast<int>(builder.dofs.size()); ++row) {
    const auto& dof = builder.dofs[static_cast<std::size_t>(row)];
    const std::array<int, 4> i = lattice(dof.localisation);
    if (dof.entity_dim == form_dim) {
      const Field<Dim>& w = fields[static_cast<std::size_t>(dof.entity_index)];
      add_function<Dim>(spec.groups[static_cast<std::size_t>(dof.entity_index)], shifted(i, dof.entity_index), row,
                        w.scaled(R(1) / w(dof.localisation).dot(dof.direction)));
    } else {
      // Face of the tetrahedron (N1): two DOFs per point, for the two chosen edges of the face.
      const Indices fv = reference.entity_vertices(dof.entity_dim, dof.entity_index);
      const std::vector<int> sv(fv.begin(), fv.end());
      const std::vector<int> forms = chosen(i, sv);
      const bool second = row > 0 && builder.dofs[static_cast<std::size_t>(row - 1)].entity_index == dof.entity_index &&
                          builder.dofs[static_cast<std::size_t>(row - 1)].entity_dim == dof.entity_dim &&
                          (builder.dofs[static_cast<std::size_t>(row - 1)].localisation - dof.localisation).norm() < R(1e-12);
      const int form = forms[second ? 1 : 0];
      add_function<Dim>(spec.groups[static_cast<std::size_t>(form)], shifted(i, form), row, fields[static_cast<std::size_t>(form)]);
    }
  }

  // Interior points: the coefficients in the chosen lowest-order functions.
  std::vector<int> all(nv);
  for (int v = 0; v < nv; ++v) all[static_cast<std::size_t>(v)] = v;
  for_each_open_index(all, total, [&](const std::array<int, 4>& i) {
    RPoint<Dim> x;
    for (int d = 0; d < Dim; ++d) x(d) = R(i[static_cast<std::size_t>(d + 1)]) / R(total);
    const std::vector<int> forms = chosen(i, all);
    RSquare<Dim> values;
    for (int c = 0; c < Dim; ++c) values.col(c) = fields[static_cast<std::size_t>(forms[static_cast<std::size_t>(c)])](x);
    const RSquare<Dim> duals = values.inverse().transpose();
    for (int c = 0; c < Dim; ++c) {
      const int form = forms[static_cast<std::size_t>(c)];
      builder.point(Dim, 0, x, duals.col(c), true);
      add_function<Dim>(spec.groups[static_cast<std::size_t>(form)], shifted(i, form), row++, fields[static_cast<std::size_t>(form)]);
    }
  });
  spec.size = row;
}

// ---------------------------------------------------------------------------------------------------------------
// Point bases on simplices: BDM_points and N2_points (Lagrange P_k times dual vectors)
// ---------------------------------------------------------------------------------------------------------------

/// Directions of the DOFs at a node of the closed lattice of degree k: those owned by the edges and faces through the
/// node, then the interior ones. The basis functions are the Lagrange polynomial of the node times the dual vectors.
template <int Dim>
std::vector<RPoint<Dim>> node_directions(const ElementKey& key, const std::array<int, 4>& i, bool interior_only) {
  constexpr int nv = Dim + 1;
  const bool hdiv = is_hdiv(key.family);
  const auto& reference = reference_element<R, Dim>(key.shape);
  std::vector<int> on;  // vertices of the smallest sub-entity containing the node
  for (int v = 0; v < nv; ++v)
    if (i[static_cast<std::size_t>(v)] > 0) on.push_back(v);
  const std::array<int, 2> sub = find_entity(key.shape, on);
  std::vector<RPoint<Dim>> owned, interior;
  const auto edge_vector = [&](int e) { return RPoint<Dim>(reference.template entity_map<1>(e).jacobian.col(0)); };
  if (hdiv) {
    for (int v = 0; v < nv; ++v)
      if (i[static_cast<std::size_t>(v)] == 0) owned.push_back(reference.facet_normal(v));
    if (sub[0] == Dim) {
      for (int d = 0; d < Dim; ++d) interior.push_back(RPoint<Dim>::Unit(d));
    } else if (sub[0] == Dim - 1) {
      const auto& j = reference.template entity_map<Dim - 1>(sub[1]).jacobian;
      for (int c = 0; c < Dim - 1; ++c) interior.push_back(j.col(c));
    } else if (sub[0] == 1) {
      interior.push_back(edge_vector(sub[1]));
    }
  } else {
    if (sub[0] == 0) {
      for (int e = 0; e < reference.num_entities(1); ++e) {
        const Indices ev = reference.entity_vertices(1, e);
        if (ev[0] == on[0] || ev[1] == on[0]) owned.push_back(edge_vector(e));
      }
    } else if (sub[0] == 1) {
      owned.push_back(edge_vector(sub[1]));
      if constexpr (Dim == 3) {
        // In-face direction transverse to the edge, for each of the two faces through the edge: the 2D facet normal
        // of that edge in the face, pushed forward.
        const auto& triangle = reference_element<R, 2>(Shape::triangle);
        for (int f = 0; f < reference.num_entities(2); ++f) {
          const Indices fv = reference.entity_vertices(2, f);
          std::array<int, 2> local{-1, -1};
          for (int t = 0; t < 3; ++t) {
            if (fv[t] == on[0]) local[0] = t;
            if (fv[t] == on[1]) local[1] = t;
          }
          if (local[0] < 0 || local[1] < 0) continue;
          const int opposite = 3 - local[0] - local[1];
          owned.push_back(reference.template entity_map<2>(f).jacobian * triangle.facet_normal(opposite));
        }
      } else {
        interior.push_back(reference.facet_normal(sub[1]));
      }
    } else if (sub[0] == 2 && Dim == 3) {
      if constexpr (Dim == 3) {
        const auto& j = reference.template entity_map<2>(sub[1]).jacobian;
        owned.push_back(j.col(0));
        owned.push_back(j.col(1));
        interior.push_back(reference.facet_normal(sub[1]));
      }
    } else {
      for (int d = 0; d < Dim; ++d) interior.push_back(RPoint<Dim>::Unit(d));
    }
  }
  if (interior_only) return interior;
  owned.insert(owned.end(), interior.begin(), interior.end());
  if (static_cast<int>(owned.size()) != Dim) internal_error("wrong number of directions at a node");
  return owned;
}

template <int Dim>
void second_points(const ElementKey& key, DofBuilder<Dim>& builder, KernelSpec& spec) {
  constexpr int nv = Dim + 1;
  const int k = key.orders[0];
  spec.type = KernelSpec::Type::groups;
  spec.vector = true;
  spec.groups.assign(1, KernelSpec::Group{});
  KernelSpec::Group& g = spec.groups[0];
  g.silvester = true;
  g.degree = k;
  g.scale = R(k);
  const auto lattice = [&](const RPoint<Dim>& x) {
    const std::array<R, 4> l = barycentric<Dim>(x);
    std::array<int, 4> i{};
    for (int v = 0; v < nv; ++v) i[static_cast<std::size_t>(v)] = static_cast<int>(std::lround(l[static_cast<std::size_t>(v)] * R(k)));
    return i;
  };
  const auto dual = [&](const std::array<int, 4>& i, const RPoint<Dim>& direction) {
    const std::vector<RPoint<Dim>> dirs = node_directions<Dim>(key, i, false);
    RSquare<Dim> d;
    for (int c = 0; c < Dim; ++c) d.col(c) = dirs[static_cast<std::size_t>(c)];
    const RSquare<Dim> duals = d.inverse().transpose();
    for (int c = 0; c < Dim; ++c)
      if ((dirs[static_cast<std::size_t>(c)] - direction).norm() < R(1e-12)) return RPoint<Dim>(duals.col(c));
    internal_error("no matching direction at a node");
  };
  int row = 0;
  for (; row < static_cast<int>(builder.dofs.size()); ++row) {
    const auto& dof = builder.dofs[static_cast<std::size_t>(row)];
    const std::array<int, 4> i = lattice(dof.localisation);
    add_function<Dim>(g, i, row, constant_field<Dim>(dual(i, dof.direction)));
  }
  for (const Node<Dim>& node : simplex_lattice<Dim>(key.shape, k, false, false)) {
    for (const RPoint<Dim>& direction : node_directions<Dim>(key, node.index, true)) {
      builder.point(Dim, 0, node.x, direction, true);
      add_function<Dim>(g, node.index, row++, constant_field<Dim>(dual(node.index, direction)));
    }
  }
  spec.size = row;
}

// ---------------------------------------------------------------------------------------------------------------
// Point bases on the quadrangle and the hexahedron: RT_points and N1_points (tensor products)
// ---------------------------------------------------------------------------------------------------------------

/// Component c is a tensor product of 1D Lagrange bases, on closed points in the direction of c and open points in
/// the others (RT), or the reverse (N1). Each node carries the DOF u . e_c (scaled facet normal, edge vector or face
/// tangent on the boundary).
template <int Dim>
void tensor_points(const ElementKey& key, DofBuilder<Dim>& builder, KernelSpec& spec, std::vector<int>& lexicographic) {
  const bool hdiv = is_hdiv(key.family);
  const std::array<int, 3> p = orders_of(key);
  const bool gauss = key.options.nodes == NodeFamily::gauss;
  const NodeFamily open = gauss ? NodeFamily::gauss : NodeFamily::equispaced_open;
  const NodeFamily closed = gauss ? NodeFamily::gauss_lobatto : NodeFamily::equispaced;
  spec.type = KernelSpec::Type::groups;
  spec.vector = true;
  spec.groups.assign(static_cast<std::size_t>(Dim), KernelSpec::Group{});
  for (int c = 0; c < Dim; ++c) {
    KernelSpec::Group& g = spec.groups[static_cast<std::size_t>(c)];
    g.silvester = false;
    for (int d = 0; d < Dim; ++d) {
      const bool closed_direction = hdiv ? d == c : d != c;
      g.nodes[static_cast<std::size_t>(d)] =
          closed_direction ? nodes_1d(closed, p[static_cast<std::size_t>(d)] + 1) : nodes_1d(open, p[static_cast<std::size_t>(d)]);
    }
  }
  std::map<std::array<int, 4>, int> rows;  // (component, index per direction) -> row
  const auto index_of = [&](int c, const RPoint<Dim>& x) {
    std::array<int, 4> idx{};
    idx[3] = c;
    for (int d = 0; d < Dim; ++d) {
      const std::vector<R>& n = spec.groups[static_cast<std::size_t>(c)].nodes[static_cast<std::size_t>(d)];
      int best = 0;
      for (int m = 1; m < static_cast<int>(n.size()); ++m)
        if (std::abs(n[static_cast<std::size_t>(m)] - x(d)) < std::abs(n[static_cast<std::size_t>(best)] - x(d))) best = m;
      if (std::abs(n[static_cast<std::size_t>(best)] - x(d)) > R(1e-12)) internal_error("tensor DOF off the grid");
      idx[static_cast<std::size_t>(d)] = best;
    }
    return idx;
  };
  int row = 0;
  for (; row < static_cast<int>(builder.dofs.size()); ++row) {
    const auto& dof = builder.dofs[static_cast<std::size_t>(row)];
    int c = 0;
    for (int d = 1; d < Dim; ++d)
      if (std::abs(dof.direction(d)) > std::abs(dof.direction(c))) c = d;
    const std::array<int, 4> idx = index_of(c, dof.localisation);
    std::array<int, 4> grid = idx;
    grid[3] = 0;
    add_function<Dim>(spec.groups[static_cast<std::size_t>(c)], grid, row,
                      constant_field<Dim>(RPoint<Dim>::Unit(c) / dof.direction(c)));
    rows[idx] = row;
  }
  // Interior nodes, component after component, in lexicographic order.
  for (int c = 0; c < Dim; ++c) {
    const KernelSpec::Group& g = spec.groups[static_cast<std::size_t>(c)];
    for (const Node<Dim>& node : tensor_grid<Dim>(key.shape, g.nodes, false)) {
      bool interior = true;
      for (int d = 0; d < Dim; ++d) interior = interior && node.x(d) != R(0) && node.x(d) != R(1);
      if (!interior) continue;
      builder.point(Dim, 0, node.x, RPoint<Dim>::Unit(c), true);
      std::array<int, 4> idx = node.index;
      idx[3] = c;
      std::array<int, 4> grid = node.index;
      grid[3] = 0;
      add_function<Dim>(spec.groups[static_cast<std::size_t>(c)], grid, row, constant_field<Dim>(RPoint<Dim>::Unit(c)));
      rows[idx] = row++;
    }
  }
  spec.size = row;
  // Lexicographic order: component after component, first direction fastest.
  for (int c = 0; c < Dim; ++c)
    for (const Node<Dim>& node : tensor_grid<Dim>(key.shape, spec.groups[static_cast<std::size_t>(c)].nodes, false)) {
      std::array<int, 4> idx = node.index;
      idx[3] = c;
      lexicographic.push_back(rows.at(idx));
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Spanning sets of BDM and N2 on the quadrangle and the hexahedron
// ---------------------------------------------------------------------------------------------------------------

using Monomials = std::vector<KernelSpec::Monomial>;

std::array<int, 3> plus_unit(std::array<int, 3> e, int d) {
  ++e[static_cast<std::size_t>(d)];
  return e;
}

/// Gradient of the monomial xi^s.
Monomials gradient_of(const std::array<int, 3>& s, int dim) {
  Monomials g;
  for (int c = 0; c < dim; ++c)
    if (s[static_cast<std::size_t>(c)] > 0) {
      std::array<int, 3> e = s;
      --e[static_cast<std::size_t>(c)];
      g.push_back({c, R(s[static_cast<std::size_t>(c)]), e});
    }
  return g;
}

/// Monomials of degree n in the variables of `variables` (exponents of the others are zero).
std::vector<std::array<int, 3>> monomials_in(const std::vector<int>& variables, int n) {
  std::vector<std::array<int, 3>> out;
  if (variables.size() == 1) {
    std::array<int, 3> e{};
    e[static_cast<std::size_t>(variables[0])] = n;
    out.push_back(e);
  } else if (variables.size() == 2) {
    for (int a = 0; a <= n; ++a) {
      std::array<int, 3> e{};
      e[static_cast<std::size_t>(variables[0])] = n - a;
      e[static_cast<std::size_t>(variables[1])] = a;
      out.push_back(e);
    }
  } else {
    for (int c = 0; c <= n; ++c)
      for (int b = 0; b <= n - c; ++b) out.push_back({n - b - c, b, c});
  }
  return out;
}

/// Extra fields of BDM_k and N2_k beyond P_k^Dim, in the coordinates xi = 2 x - 1 (the spaces are invariant under the
/// affine maps of the cube onto itself and under dilations).
/// - quadrangle (Brezzi-Douglas-Marini 1985): the curls (BDM) or the gradients (N2) of xi^(k+1) eta and xi eta^(k+1);
/// - hexahedron, BDM = S_k Lambda^2 (Arnold-Awanou 2014, formula (1)): curl(xi_i w (e_i x xi)) = w ((k+3) xi_i e_i - xi)
///   with w a monomial of degree k in the two other variables;
/// - hexahedron, N2 = S_k Lambda^1 (formula (2)): xi_i w (e_i x xi) with w a monomial of degree k - 1 in the two other
///   variables (for k = 1, the three fields sum to zero and the last one is left out), and the gradients of the
///   monomials of degree k + 2 with an exponent equal to 1 and of xi_i xi_j xi_l^(k+1).
template <int Dim>
std::vector<Monomials> extra_fields(const ElementKey& key) {
  const int k = key.orders[0];
  const bool hdiv = is_hdiv(key.family);
  std::vector<Monomials> extras;
  if constexpr (Dim == 2) {
    for (const std::array<int, 3>& s : {std::array<int, 3>{k + 1, 1, 0}, std::array<int, 3>{1, k + 1, 0}}) {
      Monomials g = gradient_of(s, 2);
      if (hdiv) {  // curl psi = (d psi / d eta, -d psi / d xi)
        for (KernelSpec::Monomial& t : g) {
          if (t.component == 0) t.coefficient = -t.coefficient;
          t.component = 1 - t.component;
        }
      }
      extras.push_back(std::move(g));
    }
  } else {
    for (int i = 0; i < 3; ++i) {
      const int j = (i + 1) % 3, l = (i + 2) % 3;
      if (hdiv) {
        for (const std::array<int, 3>& w : monomials_in({j, l}, k))
          extras.push_back({{i, R(k + 2), plus_unit(w, i)}, {j, R(-1), plus_unit(w, j)}, {l, R(-1), plus_unit(w, l)}});
      } else if (!(k == 1 && i == 2)) {
        // (e_i x xi)_j = -xi_l, (e_i x xi)_l = xi_j
        for (const std::array<int, 3>& w : monomials_in({j, l}, k - 1))
          extras.push_back({{j, R(-1), plus_unit(plus_unit(w, i), l)}, {l, R(1), plus_unit(plus_unit(w, i), j)}});
      }
    }
    if (!hdiv) {
      for (const std::array<int, 3>& s : monomials_in({0, 1, 2}, k + 2))
        if (s[0] == 1 || s[1] == 1 || s[2] == 1) extras.push_back(gradient_of(s, 3));
      for (int l = 0; l < 3; ++l) {
        std::array<int, 3> s{1, 1, 1};
        s[static_cast<std::size_t>(l)] = k + 1;
        extras.push_back(gradient_of(s, 3));
      }
    }
  }
  return extras;
}

template <int Dim>
void span(const ElementKey& key, KernelSpec& spec) {
  const int k = key.orders[0];
  spec.type = KernelSpec::Type::span;
  spec.vector = true;
  spec.shape = key.shape;
  spec.degrees = {k, k, k};
  spec.extras = extra_fields<Dim>(key);
  spec.size = Dim * orthonormal_size(key.shape, k, PolynomialSpace::total_degree) + static_cast<int>(spec.extras.size());
}

// ---------------------------------------------------------------------------------------------------------------
// Interior moments of the integral versions
// ---------------------------------------------------------------------------------------------------------------

/// Moments of each component against the orthonormal polynomials of the given degrees (component after component).
template <int Dim>
void component_moments(const ElementKey& key, const std::array<std::array<int, 3>, 3>& degrees, PolynomialSpace space,
                       DofBuilder<Dim>& builder) {
  const auto& reference = reference_element<R, Dim>(key.shape);
  int top = 0;
  for (int c = 0; c < Dim; ++c)
    for (int d = 0; d < Dim; ++d) top = std::max(top, degrees[static_cast<std::size_t>(c)][static_cast<std::size_t>(d)]);
  const std::array<int, 3> p = orders_of(key);
  const int order = 2 * (std::max({p[0], p[1], p[2]}) + 2);
  const auto& rule = quadrature<R, Dim>(key.shape, order);
  const int base = static_cast<int>(builder.points.size());
  for (int q = 0; q < rule.size(); ++q) builder.add_point(rule.points().col(q));
  for (int c = 0; c < Dim; ++c) {
    const std::array<int, 3>& m = degrees[static_cast<std::size_t>(c)];
    bool empty = false;
    for (int d = 0; d < Dim; ++d) empty = empty || m[static_cast<std::size_t>(d)] < 0;
    if (empty) continue;
    const Orders orders = space == PolynomialSpace::tensor ? make_orders(Dim, m) : Orders(m[0]);
    const int n = orthonormal_size(key.shape, orders, space);
    RMatrix phi(n, rule.size());
    orthonormal_polynomials<R, Dim>(key.shape, orders, space, rule.points(), phi);
    for (int j = 0; j < n; ++j) {
      std::vector<typename DofBuilder<Dim>::Term> terms;
      for (int q = 0; q < rule.size(); ++q) {
        std::array<R, 3> coefficient{};
        coefficient[static_cast<std::size_t>(c)] = rule.weights()(q) / reference.measure() * phi(j, q);
        terms.push_back({base + q, coefficient});
      }
      builder.add(Dim, 0, reference.centroid(), RPoint<Dim>::Unit(c), std::move(terms));
    }
  }
  (void)top;
}

/// Moments against an orthonormalised basis of a vector space: the basis of another element.
template <int Dim>
void vector_moments(const ElementKey& key, const ElementKey& test, DofBuilder<Dim>& builder) {
  const auto& reference = reference_element<R, Dim>(key.shape);
  const ElementData<R, Dim>& t = *master<Dim>(normalize(test));
  const auto& rule = quadrature<R, Dim>(key.shape, 2 * (key.orders[0] + 2));
  RMatrix v(t.size, Dim * rule.size());
  t.evaluate(Quantity::value, 0, rule.points(), v);
  RMatrix gram = RMatrix::Zero(t.size, t.size);
  for (int q = 0; q < rule.size(); ++q) {
    const RMatrix block = v.middleCols(Dim * q, Dim);
    gram += rule.weights()(q) / reference.measure() * block * block.transpose();
  }
  const RMatrix l = Eigen::LLT<RMatrix>(gram).matrixL();
  const RMatrix orthonormal = l.triangularView<Eigen::Lower>().solve(v);
  const int base = static_cast<int>(builder.points.size());
  for (int q = 0; q < rule.size(); ++q) builder.add_point(rule.points().col(q));
  for (int j = 0; j < t.size; ++j) {
    std::vector<typename DofBuilder<Dim>::Term> terms;
    for (int q = 0; q < rule.size(); ++q) {
      std::array<R, 3> coefficient{};
      for (int a = 0; a < Dim; ++a) coefficient[static_cast<std::size_t>(a)] = rule.weights()(q) / reference.measure() * orthonormal(j, Dim * q + a);
      terms.push_back({base + q, coefficient});
    }
    builder.add(Dim, 0, reference.centroid(), RPoint<Dim>::Zero(), std::move(terms));
  }
}

template <int Dim>
void interior_moments(const ElementKey& key, DofBuilder<Dim>& builder) {
  const Family f = key.family;
  const std::array<int, 3> p = orders_of(key);
  const bool simplex = key.shape == Shape::triangle || key.shape == Shape::tetrahedron;
  const int k = p[0];
  std::array<std::array<int, 3>, 3> degrees{};
  if (f == Family::RT || f == Family::N1) {
    for (int c = 0; c < Dim; ++c)
      for (int d = 0; d < 3; ++d) {
        int m;
        if (simplex)
          m = f == Family::RT || Dim == 2 ? k - 1 : k - 2;
        else
          m = p[static_cast<std::size_t>(d)] - ((f == Family::RT) == (d == c) ? 1 : 0);
        degrees[static_cast<std::size_t>(c)][static_cast<std::size_t>(d)] = m;
      }
    component_moments<Dim>(key, degrees, simplex ? PolynomialSpace::total_degree : PolynomialSpace::tensor, builder);
  } else if (!simplex) {
    // BDM and N2 on the quadrangle, BDM on the hexahedron: each component against P_{k-2}; N2 on the hexahedron:
    // against P_{k-4} (Arnold-Awanou).
    const int m = is_hcurl(f) && Dim == 3 ? k - 4 : k - 2;
    for (auto& d : degrees) d = {m, m, m};
    component_moments<Dim>(key, degrees, PolynomialSpace::total_degree, builder);
  } else {
    // BDM: N1_{k-2}; N2: RT_{k-2} (2D) or RT_{k-3} (3D).
    const int m = f == Family::BDM ? k - 2 : (Dim == 2 ? k - 2 : k - 3);
    if (m >= 0) vector_moments<Dim>(key, {f == Family::BDM ? Family::N1 : Family::RT, key.shape, m, {}}, builder);
  }
}

/// Interior DOFs of BDM_points and N2_points on the quadrangle and the hexahedron: the components along the axes at
/// the open points of the total-degree space P_m, m = k - 2 (k - 4 for N2 inside the hexahedron). The fields whose
/// traces vanish are (x(1-x) phi_1, y(1-y) phi_2, ...) (BDM) or (y(1-y) z(1-z) phi_1, ...) (N2 on the hexahedron) with
/// phi_c in P_m, so any unisolvent set of P_m strictly inside the element makes these DOFs unisolvent.
template <int Dim>
void interior_points(const ElementKey& key, DofBuilder<Dim>& builder) {
  const int k = key.orders[0];
  const int m = is_hcurl(key.family) && Dim == 3 ? k - 4 : k - 2;
  if (m < 0) return;
  for (const RPoint<Dim>& x : total_degree_points<Dim>(m, true))
    for (int c = 0; c < Dim; ++c) builder.point(Dim, 0, x, RPoint<Dim>::Unit(c), true);
}

/// Point versions: the closed-form basis must be dual to the DOFs.
template <int Dim>
void check_point_basis(const ElementData<R, Dim>& data) {
  const auto kernel = make_kernel<R, Dim>(data.spec);
  RMatrix psi(data.spec.size, Dim * data.interpolation_points.cols());
  kernel->evaluate(Quantity::value, 0, data.interpolation_points, psi);
  const RMatrix a = data.interpolation_matrix * psi.transpose();
  if (a.rows() != a.cols()) internal_error(std::string(name(data.key.family)) + ": wrong number of basis functions");
  const R error = (a - RMatrix::Identity(a.rows(), a.cols())).cwiseAbs().maxCoeff();
  if (!(error < R(1e-9)))
    internal_error(std::string(name(data.key.family)) + ": the point basis is not dual to its DOFs (error " +
                   std::to_string(static_cast<double>(error)) + ")");
}

}  // namespace

template <int Dim>
ElementData<R, Dim> build_vector(const ElementKey& key) {
  const Family f = key.family;
  const bool simplex = key.shape == Shape::triangle || key.shape == Shape::tetrahedron;

  ElementData<R, Dim> data;
  data.key = key;
  data.map_type = is_hdiv(f) ? MapType::contravariant_piola : MapType::covariant_piola;
  DofBuilder<Dim> builder;
  add_sub_entity_dofs<Dim>(key, builder);
  if (has_points(f) && second_family(f) && !simplex) {
    // BDM_points and N2_points on the quadrangle and the hexahedron: no closed-form point basis, small solve.
    span<Dim>(key, data.spec);
    interior_points<Dim>(key, builder);
    builder.finish(data, Dim);
    solve_dual<Dim>(data);
  } else if (has_points(f)) {
    if (!simplex)
      tensor_points<Dim>(key, builder, data.spec, data.lexicographic);
    else if (second_family(f))
      second_points<Dim>(key, builder, data.spec);
    else
      gwp<Dim>(key, builder, data.spec, data.lexicographic);
    builder.finish(data, Dim);
    check_point_basis<Dim>(data);
  } else {
    if (second_family(f) && !simplex)
      span<Dim>(key, data.spec);
    else
      data.spec = master<Dim>(normalize(ElementKey{point_version(f), key.shape, key.orders, {}}))->spec;
    interior_moments<Dim>(key, builder);
    builder.finish(data, Dim);
    solve_dual<Dim>(data);
  }
  return data;
}

template ElementData<R, 2> build_vector<2>(const ElementKey&);
template ElementData<R, 3> build_vector<3>(const ElementKey&);

}  // namespace fe::detail
