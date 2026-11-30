// Master data of the elements (long double): cache, traces, orientation transformations, conversions between point
// families and derivative matrices. The family-specific parts are in scalar_builders.cpp and vector_builders.cpp.

#include <algorithm>
#include <cmath>
#include <memory>
#include <mutex>
#include <unordered_map>

#include "builder.hpp"

namespace fe::detail {

// ---------------------------------------------------------------------------------------------------------------
// Tools
// ---------------------------------------------------------------------------------------------------------------

std::vector<R> nodes_1d(NodeFamily family, int degree) {
  const int n = degree + 1;
  std::vector<R> x(static_cast<std::size_t>(n));
  switch (family) {
    case NodeFamily::equispaced:
      for (int i = 0; i < n; ++i) x[static_cast<std::size_t>(i)] = degree == 0 ? R(0.5) : R(i) / R(degree);
      break;
    case NodeFamily::equispaced_open:
      for (int i = 0; i < n; ++i) x[static_cast<std::size_t>(i)] = R(i + 1) / R(degree + 2);
      break;
    case NodeFamily::gauss_lobatto: {
      if (n < 2) internal_error("Gauss-Lobatto nodes need degree >= 1");
      const auto& rule = quadrature<R, 1>(Shape::line, 2 * n - 3, QuadratureFamily::gauss_lobatto);
      for (int i = 0; i < n; ++i) x[static_cast<std::size_t>(i)] = rule.points()(0, i);
      break;
    }
    case NodeFamily::gauss: {
      const auto& rule = quadrature<R, 1>(Shape::line, 2 * n - 1, QuadratureFamily::gauss_legendre);
      for (int i = 0; i < n; ++i) x[static_cast<std::size_t>(i)] = rule.points()(0, i);
      break;
    }
    default:
      internal_error("nodes_1d: unresolved node family");
  }
  return x;
}

std::array<int, 2> find_entity(Shape shape, std::vector<int> vertices) {
  std::sort(vertices.begin(), vertices.end());
  const int dim = dimension(shape);
  const EntityTable* tables[4] = {nullptr, nullptr, nullptr, nullptr};
  for (int d = 0; d <= dim; ++d) tables[d] = &entities(shape, d);
  for (int e = 0; e <= dim; ++e) {
    const EntityTable& t = *tables[e];
    for (int i = 0; i < t.count; ++i) {
      std::vector<int> v(t.vertices + t.offsets[i], t.vertices + t.offsets[i + 1]);
      std::sort(v.begin(), v.end());
      if (v == vertices) return {e, i};
    }
  }
  return {-1, -1};
}

namespace {

/// Identity, to keep Dim out of the deduction (Eigen makes PointMatrix<R, 1> row-major, which blocks it).
template <class X>
struct NonDeduced {
  using type = X;
};

/// Values of the basis of an element at points.
template <int Dim>
RMatrix values(const ElementData<R, Dim>& data, const typename NonDeduced<PointMatrix<R, Dim>>::type& x,
               Quantity quantity = Quantity::value) {
  Eigen::Index width = data.value_size;
  if (quantity == Quantity::gradient) width = Dim;
  if (quantity == Quantity::divergence) width = 1;
  if (quantity == Quantity::curl) width = Dim == 3 ? 3 : 1;
  RMatrix out(data.size, width * x.cols());
  data.evaluate(quantity, 0, x, out);
  return out;
}

}  // namespace

template <int Dim>
bool trace_key(const ElementKey& key, int d, int i, ElementKey& trace) {
  const Family f = key.family;
  if (f == Family::DG || f == Family::DG_points) return false;
  const bool hdiv = is_hdiv(f), hcurl = is_hcurl(f);
  if (hdiv && d != Dim - 1) return false;
  if (hcurl && d == 0) return false;

  // Orders of the sub-entity: the order of each of its axes (tensor shapes) or the single order.
  const auto& reference = reference_element<R, Dim>(key.shape);
  const std::array<int, 3> p = orders_of(key);
  std::array<int, 3> sub{p[0], p[0], p[0]};
  if constexpr (Dim >= 2) {
    if (is_tensor(key.shape) && d >= 1) {
      std::array<int, 3> axes{0, 0, 0};
      if (d == 1) {
        const auto& j = reference.template entity_map<1>(i).jacobian;
        for (int a = 0; a < Dim; ++a)
          if (j(a, 0) != 0) axes[0] = a;
      }
      if constexpr (Dim >= 3) {
        if (d == 2) {
          const auto& j = reference.template entity_map<2>(i).jacobian;
          for (int c = 0; c < 2; ++c)
            for (int a = 0; a < Dim; ++a)
              if (j(a, c) != 0) axes[static_cast<std::size_t>(c)] = a;
        }
      }
      for (int c = 0; c < d; ++c) sub[static_cast<std::size_t>(c)] = p[static_cast<std::size_t>(axes[static_cast<std::size_t>(c)])];
    }
  }
  const Shape shape = reference.entity_shape(d, i);
  ElementOptions options{NodeFamily::standard, PolynomialSpace::total_degree};
  Family family = f;
  if (is_h1(f)) {
    options.nodes = key.options.nodes;
    options.space = key.options.space;
    // Serendipity: Lagrange on the vertices and the edges (S_p = P_p there), serendipity on the faces.
    if (f == Family::Serendipity && d < 2) family = Family::Lagrange;
  } else if (hdiv || d == 1) {
    // Normal trace of H(div), tangential trace of H(curl) on an edge: DG of the same version and points.
    const bool points = has_points(f);
    family = points ? Family::DG_points : Family::DG;
    if (points) options.nodes = key.options.nodes;
    const bool second = f == Family::BDM || f == Family::BDM_points || f == Family::N2 || f == Family::N2_points;
    options.space = second ? PolynomialSpace::total_degree : PolynomialSpace::tensor;
    // Faces of BDM_points on the hexahedron: P_k on a quadrangle has only the Padua points.
    if (points && second && shape == Shape::quadrangle) options.nodes = NodeFamily::padua;
  } else {
    // Tangential trace of H(curl) on a face: the 2D element of the same family.
    options.nodes = key.options.nodes;
  }
  trace = normalize(ElementKey{family, shape, make_orders(d, sub), options});
  return true;
}

namespace {

/// Trace DOFs: for each sub-entity of the trace element, the DOFs of the corresponding sub-entity of the element.
template <int Dim, int EDim>
std::vector<int> trace_dofs(const ElementData<R, Dim>& data, int i, const ElementKey& trace_key) {
  const ElementData<R, EDim>& trace = *master<EDim>(trace_key);
  const auto& reference = reference_element<R, Dim>(data.key.shape);
  const auto& trace_reference = reference_element<R, EDim>(trace_key.shape);
  const Indices sub_vertices = reference.entity_vertices(EDim, i);
  std::vector<int> dofs;
  for (int td = 0; td <= EDim; ++td)
    for (int ti = 0; ti < trace_reference.num_entities(td); ++ti) {
      const std::vector<int>& owned = trace.entity_dofs[static_cast<std::size_t>(td)][static_cast<std::size_t>(ti)];
      if (owned.empty()) continue;
      std::vector<int> vertices;
      for (int v : trace_reference.entity_vertices(td, ti)) vertices.push_back(sub_vertices[v]);
      const std::array<int, 2> parent = find_entity(data.key.shape, vertices);
      if (parent[0] != td) internal_error("trace: no matching sub-entity");
      const Indices parent_vertices = reference.entity_vertices(parent[0], parent[1]);
      if (!std::equal(vertices.begin(), vertices.end(), parent_vertices.begin()))
        internal_error("trace: a sub-entity does not keep its orientation");
      const std::vector<int>& mine = data.entity_dofs[static_cast<std::size_t>(parent[0])][static_cast<std::size_t>(parent[1])];
      if (mine.size() != owned.size()) internal_error(std::string("trace of ") + name(data.key.family) + ": DOF counts differ");
      dofs.insert(dofs.end(), mine.begin(), mine.end());
    }
  if (static_cast<int>(dofs.size()) != trace.size) internal_error("trace: wrong number of DOFs");
  return dofs;
}

template <int Dim>
void add_traces(ElementData<R, Dim>& data) {
  const auto& reference = reference_element<R, Dim>(data.key.shape);
  for (int d = 0; d < Dim; ++d) {
    std::vector<Trace>& traces = data.traces[static_cast<std::size_t>(d)];
    for (int i = 0; i < reference.num_entities(d); ++i) {
      ElementKey key{Family::Lagrange, Shape::point, 1, {}};
      if (!trace_key<Dim>(data.key, d, i, key)) {
        traces.clear();
        break;
      }
      std::vector<int> dofs;
      if (d == 0) dofs = trace_dofs<Dim, 0>(data, i, key);
      if constexpr (Dim >= 2)
        if (d == 1) dofs = trace_dofs<Dim, 1>(data, i, key);
      if constexpr (Dim >= 3)
        if (d == 2) dofs = trace_dofs<Dim, 2>(data, i, key);
      traces.push_back(Trace{key, std::move(dofs)});
    }
  }
}

/// Transformations of the interior DOFs of a trace element for each orientation of its shape (see
/// FiniteElement::dof_transformation): T = M^{-T} with M_ij = l_i((O^{-1})^* psi_j), O the orientation map.
/// form: 0 for functions, 1 for densities (normal traces, tangential traces on edges), 2 for 1-forms on faces.
template <int EDim>
std::vector<RMatrix> orientation_transforms(const ElementData<R, EDim>& trace, int form) {
  const std::vector<int>& owned = trace.entity_dofs[EDim][0];
  const Eigen::Index n = static_cast<Eigen::Index>(owned.size());
  std::vector<RMatrix> result;
  for (int o = 0; o < num_orientations(trace.key.shape); ++o) {
    if constexpr (EDim >= 1 && EDim <= 2) {
      const AffineMap<R, EDim, EDim>& map = orientation_map<R, EDim>(trace.key.shape, o);
      // A face with different orders per direction cannot be matched with its axes swapped.
      if (!trace.key.orders.isotropic() && map.jacobian(0, 0) == 0) {
        result.push_back(RMatrix(0, 0));
        continue;
      }
      const Eigen::Matrix<R, EDim, EDim> inverse = map.jacobian.inverse();
      const Eigen::Matrix<R, EDim, 1> shift = inverse * map.origin;
      const PointMatrix<R, EDim> y = (inverse * trace.interpolation_points).colwise() - shift;
      RMatrix psi = values<EDim>(trace, y);
      if (form == 1) psi *= inverse.determinant();
      if (form == 2)
        for (Eigen::Index q = 0; q < y.cols(); ++q) psi.middleCols(EDim * q, EDim) = (psi.middleCols(EDim * q, EDim) * inverse).eval();
      RMatrix m(n, n);
      for (Eigen::Index a = 0; a < n; ++a)
        for (Eigen::Index b = 0; b < n; ++b)
          m(a, b) = trace.interpolation_matrix.row(owned[static_cast<std::size_t>(a)]).dot(psi.row(owned[static_cast<std::size_t>(b)]));
      Eigen::FullPivLU<RMatrix> lu(m.transpose());
      if (!lu.isInvertible()) internal_error(std::string("singular orientation transformation of ") + name(trace.key.family));
      result.push_back(lu.inverse());
    }
  }
  return result;
}

template <int Dim>
void add_transformations(ElementData<R, Dim>& data) {
  const auto& reference = reference_element<R, Dim>(data.key.shape);
  for (int d = 0; d <= Dim; ++d) {
    auto& list = data.transformations[static_cast<std::size_t>(d)];
    list.assign(static_cast<std::size_t>(reference.num_entities(d)), {});
    for (int i = 0; i < reference.num_entities(d); ++i) {
      const Eigen::Index n = static_cast<Eigen::Index>(data.entity_dofs[static_cast<std::size_t>(d)][static_cast<std::size_t>(i)].size());
      if (d == 0 || d == Dim) {
        list[static_cast<std::size_t>(i)].push_back(RMatrix::Identity(n, n));
        continue;
      }
      const Shape shape = reference.entity_shape(d, i);
      if (n == 0) {
        list[static_cast<std::size_t>(i)].assign(static_cast<std::size_t>(num_orientations(shape)), RMatrix(0, 0));
        continue;
      }
      const ElementKey& key = data.traces[static_cast<std::size_t>(d)][static_cast<std::size_t>(i)].element;
      const int form = is_h1(data.key.family) ? 0 : (is_hcurl(data.key.family) && d == 2 ? 2 : 1);
      if (d == 1) list[static_cast<std::size_t>(i)] = orientation_transforms<1>(*master<1>(key), form);
      if constexpr (Dim >= 3)
        if (d == 2) list[static_cast<std::size_t>(i)] = orientation_transforms<2>(*master<2>(key), form);
    }
  }
}

template <int Dim>
ElementData<R, Dim> build(const ElementKey& key) {
  if constexpr (Dim < 2) {
    if (!is_scalar(key.family)) internal_error("vector family below dimension 2");
    return build_scalar<Dim>(key);
  } else {
    return is_scalar(key.family) ? build_scalar<Dim>(key) : build_vector<Dim>(key);
  }
}

}  // namespace

template <int Dim>
void solve_dual(ElementData<R, Dim>& data) {
  const auto kernel = make_kernel<R, Dim>(data.spec);
  RMatrix psi(data.spec.size, data.value_size * data.interpolation_points.cols());
  kernel->evaluate(Quantity::value, 0, data.interpolation_points, psi);
  const RMatrix a = data.interpolation_matrix * psi.transpose();
  Eigen::FullPivLU<RMatrix> lu(a.transpose());
  if (a.rows() != a.cols() || !lu.isInvertible())
    internal_error(std::string("the DOFs of ") + name(data.key.family) + " are not unisolvent on its kernel");
  data.coefficients = lu.solve(RMatrix::Identity(a.rows(), a.cols()));
}

template <int Dim>
std::shared_ptr<const ElementData<R, Dim>> master(const ElementKey& key) {
  static std::mutex mutex;
  static std::unordered_map<ElementKey, std::shared_ptr<const ElementData<R, Dim>>> cache;
  {
    std::lock_guard<std::mutex> lock(mutex);
    const auto it = cache.find(key);
    if (it != cache.end()) return it->second;
  }
  auto data = std::make_shared<ElementData<R, Dim>>(build<Dim>(key));
  data->kernel = make_kernel<R, Dim>(data->spec);
  add_traces<Dim>(*data);
  add_transformations<Dim>(*data);
  std::lock_guard<std::mutex> lock(mutex);
  return cache.emplace(key, std::move(data)).first->second;
}

template <int Dim>
Matrix<R> master_conversion(const ElementKey& key, int entity_dim, int index, NodeFamily target) {
  const ElementData<R, Dim>& data = *master<Dim>(normalize(key));
  if (!has_points(data.key.family))
    invalid_argument(std::string("dof_conversion: ") + name(data.key.family) + " has no points");
  if (entity_dim < 1 || entity_dim >= Dim) invalid_argument("dof_conversion: only edges and faces are converted");
  const auto& traces = data.traces[static_cast<std::size_t>(entity_dim)];
  if (traces.empty()) invalid_argument("dof_conversion: no DOFs on these sub-entities");
  const Trace& trace = traces[static_cast<std::size_t>(index)];
  ElementKey target_key = trace.element;
  target_key.options.nodes = target;
  target_key = normalize(target_key);
  const auto convert = [&](const auto& source, const auto& destination) {
    const RMatrix psi = values(source, destination.interpolation_points);
    const std::vector<int>& owned = destination.entity_dofs[static_cast<std::size_t>(entity_dim)][0];
    RMatrix c(static_cast<Eigen::Index>(owned.size()), source.size);
    for (Eigen::Index a = 0; a < c.rows(); ++a)
      for (Eigen::Index b = 0; b < c.cols(); ++b) c(a, b) = destination.interpolation_matrix.row(owned[static_cast<std::size_t>(a)]).dot(psi.row(b));
    return c;
  };
  if (entity_dim == 1) return convert(*master<1>(trace.element), *master<1>(target_key));
  if constexpr (Dim >= 3) {
    if (entity_dim == 2) return convert(*master<2>(trace.element), *master<2>(target_key));
  }
  internal_error("dof_conversion");
}

template <int Dim>
Matrix<R> master_derivative(const ElementKey& from_key, const ElementKey& to_key, Derivative derivative) {
  const ElementData<R, Dim>& from = *master<Dim>(normalize(from_key));
  const ElementData<R, Dim>& to = *master<Dim>(normalize(to_key));
  if (from.key.shape != to.key.shape) invalid_argument("derivative_matrix: the elements have different shapes");
  const auto d = [&](const PointMatrix<R, Dim>& x) {
    switch (derivative) {
      case Derivative::gradient:
        return values(from, x, Quantity::gradient);
      case Derivative::rotated_gradient: {
        RMatrix g = values(from, x, Quantity::gradient);
        for (Eigen::Index q = 0; q < x.cols(); ++q) {
          const Vector<R> gx = g.col(Dim * q), gy = g.col(Dim * q + 1);
          g.col(Dim * q) = gy;
          g.col(Dim * q + 1) = -gx;
        }
        return g;
      }
      case Derivative::scalar_curl:
      case Derivative::curl:
        return values(from, x, Quantity::curl);
      default:
        return values(from, x, Quantity::divergence);
    }
  };
  const RMatrix matrix = to.interpolation_matrix * d(to.interpolation_points).transpose();
  // Containment: the derivative must be reproduced at other points.
  const auto& rule = quadrature<R, Dim>(from.key.shape, 2 * (orders_of(from.key)[0] + 2));
  const RMatrix exact = d(rule.points());
  const RMatrix reproduced = matrix.transpose() * values(to, rule.points());
  const R scale = std::max<R>(R(1), exact.cwiseAbs().maxCoeff());
  if ((reproduced - exact).cwiseAbs().maxCoeff() > R(1e-9) * scale)
    invalid_argument(std::string("derivative_matrix: the derivative of ") + name(from.key.family) + " is not contained in " +
                     name(to.key.family) + " of this order");
  return matrix;
}

#define FE_INSTANTIATE_MASTER(Dim)                                                                     \
  template bool trace_key<Dim>(const ElementKey&, int, int, ElementKey&);                             \
  template std::shared_ptr<const ElementData<R, Dim>> master<Dim>(const ElementKey&);                \
  template void solve_dual<Dim>(ElementData<R, Dim>&);                                                \
  template Matrix<R> master_conversion<Dim>(const ElementKey&, int, int, NodeFamily);                 \
  template Matrix<R> master_derivative<Dim>(const ElementKey&, const ElementKey&, Derivative);
FE_INSTANTIATE_MASTER(0)
FE_INSTANTIATE_MASTER(1)
FE_INSTANTIATE_MASTER(2)
FE_INSTANTIATE_MASTER(3)
#undef FE_INSTANTIATE_MASTER

}  // namespace fe::detail
