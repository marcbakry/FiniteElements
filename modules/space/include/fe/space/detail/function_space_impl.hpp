#pragma once
/// \file
/// Implementation of function_space.hpp.

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

#include "fe/elements/scalar_element.hpp"
#include "fe/elements/vector_elements.hpp"
#include "fe/reference/orientation.hpp"
#include "fe/reference/reference_element.hpp"
#include "fe/space/detail/reorientation.hpp"

namespace fe {
namespace detail {

/// Key of the element of a space on one shape: Serendipity is Lagrange outside quadrangles and hexahedra, and the points
/// of the tensor shapes (Gauss-Lobatto, Gauss, Padua) become the standard points on triangles and tetrahedra.
/// Normalised. Throws std::invalid_argument for an invalid key.
ElementKey space_element_key(Family family, Shape shape, const Orders& orders, const ElementOptions& options);

/// True if two trace elements have the same DOFs: equal keys, or keys that differ only by their points while the points
/// coincide (Gauss-Lobatto and equispaced points up to order 2, any points at a vertex).
bool same_trace(const ElementKey& a, const ElementKey& b);

/// Throws std::invalid_argument with the message of `error` (without its "fe: " prefix), after "FunctionSpace: " and
/// `context`.
[[noreturn]] void rethrow(const std::string& context, const std::invalid_argument& error);

/// The rows of the global functions of a cell along a hanging facet from those of the functions of its element, after
/// the transforms: row r of out is row own[r] of in (if any) plus the weighted rows of the hanging functions.
template <class T, class In, class Out>
void constrain(const CellConstraint<T>& rows, const Eigen::MatrixBase<In>& in, Eigen::MatrixBase<Out>& out) {
  for (std::size_t r = 0; r < rows.dofs.size(); ++r) {
    const auto i = static_cast<Eigen::Index>(r);
    if (rows.own[r] >= 0)
      out.row(i) = in.row(rows.own[r]);
    else
      out.row(i).setZero();
    for (int k = rows.offsets[r]; k < rows.offsets[r + 1]; ++k)
      out.row(i) += rows.weights[static_cast<std::size_t>(k)] * in.row(rows.functions[static_cast<std::size_t>(k)]);
  }
}

/// Name of the entities of dimension `dim` in a mesh of cells of dimension `cell_dim`, for messages.
inline const char* entity_name(int dim, int cell_dim) noexcept {
  if (dim == cell_dim) return "cell";
  return dim == 0 ? "vertex" : dim == 1 ? "edge" : "face";
}

/// Classifies a transformation matrix of module 1. Its entries come from an LU factorisation, so 0 and +-1 are
/// recognised up to sqrt(epsilon).
template <class T>
EntityTransform<T> classify(const Matrix<T>& t) {
  using std::abs;
  using Kind = typename EntityTransform<T>::Kind;
  EntityTransform<T> result;
  result.matrix = &t;
  const auto n = static_cast<std::size_t>(t.rows());
  const T tolerance = std::sqrt(std::numeric_limits<T>::epsilon());
  std::vector<int> permutation(n, -1);
  std::vector<signed char> signs(n, 1);
  std::vector<bool> used(n, false);
  bool identity = true;
  bool negative = false;
  for (std::size_t a = 0; a < n; ++a) {
    // The single entry of row a that is not zero, -1 if there is none, -2 if there are several or it is not +-1.
    Eigen::Index column = -1;
    for (Eigen::Index b = 0; b < t.cols() && column != -2; ++b) {
      const T value = t(static_cast<Eigen::Index>(a), b);
      if (abs(value) <= tolerance) continue;
      column = column >= 0 || abs(abs(value) - T(1)) > tolerance ? -2 : b;
    }
    if (column < 0 || used[static_cast<std::size_t>(column)]) {
      result.kind = Kind::dense;
      return result;
    }
    used[static_cast<std::size_t>(column)] = true;
    permutation[a] = static_cast<int>(column);
    signs[a] = t(static_cast<Eigen::Index>(a), column) > T(0) ? 1 : -1;
    identity = identity && static_cast<std::size_t>(column) == a && signs[a] > 0;
    negative = negative || signs[a] < 0;
  }
  if (identity) return result;
  result.kind = negative ? Kind::signed_permutation : Kind::permutation;
  result.permutation = std::move(permutation);
  if (negative) result.signs = std::move(signs);
  return result;
}

/// L(a, k) = l_a(phi_k): the DOFs owned by sub-entity (dim, index), taken in orientation `orientation` of the mesh
/// entity as interpolate takes them (the interpolation points moved by the Reorientation, densities times det A^-1,
/// 1-forms through A^-T), applied to the reference functions phi_k; owned x size. With `converted` (EntityTransform::
/// points of a converted edge), each DOF reads its weights at its point of the conversion instead of its own point.
template <class T, int Dim>
Matrix<T> owned_functionals(const FiniteElement<T, Dim>& element, int dim, int index, int orientation,
                            const Matrix<T>* converted = nullptr) {
  const Indices owned = element.entity_dofs(dim, index);
  const Matrix<T>& I = element.interpolation_matrix();
  const int value_size = element.value_size();
  const std::vector<int> points = read_points(I, value_size, owned);
  const std::vector<int> readers =
      converted != nullptr ? point_readers(I, value_size, owned, points) : std::vector<int>();
  const Reorientation<T, Dim> r = reorientation<T, Dim>(element.shape(), dim, index, orientation);
  const auto m = static_cast<Eigen::Index>(points.size());
  PointMatrix<T, Dim> moved(Dim, m);
  for (Eigen::Index j = 0; j < m; ++j) {
    const auto s = static_cast<std::size_t>(j);
    const Eigen::Matrix<T, Dim, 1> xi = converted != nullptr
                                            ? Eigen::Matrix<T, Dim, 1>(converted->col(readers[s]))
                                            : Eigen::Matrix<T, Dim, 1>(element.interpolation_points().col(points[s]));
    moved.col(j) = r.point_map * xi + r.shift;
  }
  Matrix<T> values(element.size(), value_size * m);
  evaluate_basis<T, Dim>(element, BasisQuantity::value, moved, values);
  const int form = trace_form(element.family(), dim);
  if (form == 1) values *= r.determinant;
  if (form == 2)
    for (Eigen::Index j = 0; j < m; ++j)
      values.middleCols(Dim * j, Dim) = (values.middleCols(Dim * j, Dim) * r.one_form.transpose()).eval();
  // The rows `owned` of I, on the columns of the points they read.
  const int n = owned.size();
  Matrix<T> rows(n, value_size * m);
  for (int a = 0; a < n; ++a)
    for (Eigen::Index j = 0; j < m; ++j)
      rows.block(a, value_size * j, 1, value_size) =
          I.block(owned[a], Eigen::Index(points[static_cast<std::size_t>(j)]) * value_size, 1, value_size);
  return rows * values.transpose();
}

/// Closure correction of the dense transform t of sub-entity (dim, index) (see EntityTransform::closure), from
/// L = owned_functionals for the orientation of t: the corrected function phi_k - sum_b D(b, k) phi_owned[b],
/// D = L_oo^-1 L, is the one on which every DOF of the sub-entity vanishes. Only the other functions of the closure can
/// need it (the others vanish on the sub-entity), and only those whose column of D is not zero up to sqrt(epsilon) are
/// kept.
template <class T, int Dim>
void add_closure(const FiniteElement<T, Dim>& element, int dim, int index, const Matrix<T>& L, EntityTransform<T>& t) {
  const Indices owned = element.entity_dofs(dim, index);
  std::vector<int> candidates;
  for (const int k : element.trace(dim, index).dofs)
    if (std::find(owned.begin(), owned.end(), k) == owned.end()) candidates.push_back(k);
  if (candidates.empty()) return;
  const int n = owned.size();
  Matrix<T> owned_columns(n, n), candidate_columns(n, static_cast<Eigen::Index>(candidates.size()));
  for (int b = 0; b < n; ++b) owned_columns.col(b) = L.col(owned[b]);
  for (std::size_t c = 0; c < candidates.size(); ++c)
    candidate_columns.col(static_cast<Eigen::Index>(c)) = L.col(candidates[c]);
  const Matrix<T> D = owned_columns.fullPivLu().solve(candidate_columns);
  const T tolerance = std::sqrt(std::numeric_limits<T>::epsilon());
  std::vector<Eigen::Index> kept;
  for (Eigen::Index c = 0; c < D.cols(); ++c)
    if (D.col(c).cwiseAbs().maxCoeff() > tolerance) kept.push_back(c);
  if (kept.empty()) return;
  t.closed.clear();
  t.closure.resize(static_cast<Eigen::Index>(kept.size()), n);
  for (std::size_t i = 0; i < kept.size(); ++i) {
    t.closed.push_back(candidates[static_cast<std::size_t>(kept[i])]);
    t.closure.row(static_cast<Eigen::Index>(i)) = D.col(kept[i]).transpose();
  }
}

[[noreturn]] inline void conversion_error(const std::string& what) {
  throw std::logic_error("fe: FunctionSpace: internal error in the conversion mode: " + what);
}

/// Points of the DOFs of a converted edge (EntityTransform::points): the interpolation points of the DOFs owned by the
/// target trace element, a line element, on edge `index` of the reference cell; Dim x owned, in the order of the owned
/// DOFs, which is the order of the functions owned by the edge in the element.
template <class T, int Dim>
Matrix<T> converted_points(const FiniteElement<T, Dim>& element, int index, const ElementKey& target) {
  const ScalarElement<T, 1> line(target);
  const Indices owned = line.entity_dofs(1, 0);
  const Matrix<T>& I = line.interpolation_matrix();
  const std::vector<int> points = read_points(I, 1, owned);
  const std::vector<int> readers = point_readers(I, 1, owned, points);
  if (static_cast<int>(points.size()) != owned.size()) conversion_error("the target DOFs are not point values");
  const auto& map = reference_element<T, Dim>(element.shape()).template entity_map<1>(index);
  Matrix<T> result(Dim, owned.size());
  for (std::size_t s = 0; s < points.size(); ++s) {
    const int a = readers[s];
    if (a < 0 || std::abs(I(owned[a], points[s]) - T(1)) > std::sqrt(std::numeric_limits<T>::epsilon()))
      conversion_error("the target DOFs are not point values");
    result.col(a) = map.origin + map.jacobian * line.interpolation_points().col(points[s]);
  }
  return result;
}

/// Transform of converted edge `index` in orientation `orientation`: T = L_oo^-T with L = owned_functionals at the points
/// of the conversion, so that function a of the recombined set has DOF a of the mesh edge in the target points and no
/// other, and the closure corrections of the vertex functions, on which the target DOFs must vanish. Each DOF of the
/// edge reads its weights (1, or the normal or tangent of the edge) at a target point instead of its own point, which
/// is checked against FiniteElement::dof_conversion of module 1 in the cell's own orientation of the edge.
template <class T, int Dim>
EntityTransform<T> converted_transform(const FiniteElement<T, Dim>& element, int index, int orientation,
                                       const ElementKey& target) {
  const Indices owned = element.entity_dofs(1, index);
  const int n = owned.size();
  const Matrix<T>& I = element.interpolation_matrix();
  const std::vector<int> points = read_points(I, element.value_size(), owned);
  const std::vector<int> readers = point_readers(I, element.value_size(), owned, points);
  if (static_cast<int>(points.size()) != n || std::find(readers.begin(), readers.end(), -1) != readers.end())
    conversion_error("the DOFs of the edge are not point values");
  EntityTransform<T> result;
  result.points = converted_points(element, index, target);
  if (result.points.cols() != n) conversion_error("the target trace has another number of DOFs");
  const Matrix<T> L = owned_functionals(element, 1, index, orientation, &result.points);
  const Matrix<T> L0 = orientation == 0 ? L : owned_functionals(element, 1, index, 0, &result.points);
  const Matrix<T> C = element.dof_conversion(1, index, target.options.nodes);
  const std::vector<int>& closure = element.trace(1, index).dofs;
  T error = 0;
  for (std::size_t j = 0; j < closure.size(); ++j)
    error = std::max(error, (L0.col(closure[j]) - C.col(static_cast<Eigen::Index>(j))).cwiseAbs().maxCoeff());
  if (error > std::sqrt(std::numeric_limits<T>::epsilon()) * std::max(T(1), C.cwiseAbs().maxCoeff()))
    conversion_error("the DOFs at the target points differ from FiniteElement::dof_conversion");
  Matrix<T> owned_columns(n, n);
  for (int b = 0; b < n; ++b) owned_columns.col(b) = L.col(owned[b]);
  result.storage = std::make_shared<const Matrix<T>>(owned_columns.transpose().fullPivLu().inverse());
  result.matrix = result.storage.get();
  result.kind = EntityTransform<T>::Kind::dense;
  add_closure(element, 1, index, L, result);
  return result;
}

}  // namespace detail

// --- construction ---

template <class T, int Dim, int SpaceDim>
FunctionSpace<T, Dim, SpaceDim>::FunctionSpace(const Mesh<T, Dim, SpaceDim>& mesh, Family family, Orders orders,
                                               const SpaceOptions& options)
    : mesh_(&mesh), family_(family), orders_(orders), options_(options) {
  const std::string name = detail::name(family);
  if (!detail::is_scalar(family) && Dim < 2)
    detail::invalid_argument("FunctionSpace: " + name + " needs cells of dimension 2 or 3");
  if (options.l2_piola && family != Family::DG && family != Family::DG_points)
    detail::invalid_argument("FunctionSpace: the option l2_piola is for DG and DG_points, not for " + name);
  const bool shared = !options.broken && family != Family::DG && family != Family::DG_points;
  make_elements();
  if (options.conversion) prepare_conversion();
  if (shared && detail::is_hdiv(family)) check_hdiv_facets();
  if (options.broken)
    number_cells();
  else
    number_entities();
}

template <class T, int Dim, int SpaceDim>
void FunctionSpace<T, Dim, SpaceDim>::make_elements() {
  const Mesh<T, Dim, SpaceDim>& mesh = *mesh_;
  std::array<bool, detail::num_shapes> present{};
  for (Index c = 0; c < mesh.num_cells(); ++c) present[static_cast<std::size_t>(mesh.cell_shape(c))] = true;
  for (std::size_t s = 0; s < present.size(); ++s) {
    if (!present[s]) continue;
    const ElementKey key = detail::space_element_key(family_, static_cast<Shape>(s), orders_, options_.element);
    if (detail::is_scalar(key.family)) {
      elements_[s] = std::make_shared<const ScalarElement<T, Dim>>(key);
    } else if constexpr (Dim >= 2) {
      if (detail::is_hdiv(key.family))
        elements_[s] = std::make_shared<const HdivElement<T, Dim>>(key);
      else
        elements_[s] = std::make_shared<const HcurlElement<T, Dim>>(key);
    }
  }
}

template <class T, int Dim, int SpaceDim>
void FunctionSpace<T, Dim, SpaceDim>::prepare_conversion() {
  if constexpr (Dim != 2) {
    detail::invalid_argument("FunctionSpace: the conversion mode is for cells of dimension 2 (triangles and "
                             "quadrangles), not " +
                             std::to_string(Dim));
  } else {
    if (!detail::has_points(family_))
      detail::invalid_argument("FunctionSpace: the conversion mode is for the families with points, not for " +
                               std::string(detail::name(family_)));
    // Nothing is shared, nothing to convert.
    if (options_.broken || family_ == Family::DG_points) return;
    // The target as an explicit point family, which the family must have on quadrangles.
    NodeFamily target = NodeFamily::standard;
    try {
      const ElementOptions options{*options_.conversion, options_.element.space};
      target = normalize(ElementKey{family_, Shape::quadrangle, orders_, options}).options.nodes;
    } catch (const std::invalid_argument& error) {
      detail::rethrow("the conversion mode: ", error);
    }
    // The edges whose own trace has other points than the target one.
    for (std::size_t s = 0; s < elements_.size(); ++s) {
      if (!elements_[s]) continue;
      const FiniteElement<T, Dim>& element = *elements_[s];
      const int edges = reference_element<T, Dim>(element.shape()).num_entities(1);
      std::vector<std::optional<ElementKey>>& converted = conversions_[s];
      converted.assign(static_cast<std::size_t>(edges), std::nullopt);
      for (int i = 0; i < edges; ++i) {
        if (element.entity_dofs(1, i).size() == 0) continue;
        const ElementKey& own = element.trace(1, i).element;
        ElementKey key = own;
        key.options.nodes = target;
        try {
          key = normalize(key);
        } catch (const std::invalid_argument& error) {
          detail::rethrow(std::string("the conversion mode, the ") + detail::name(element.shape()) + ": ", error);
        }
        if (!detail::same_trace(own, key)) converted[static_cast<std::size_t>(i)] = key;
      }
    }
  }
}

template <class T, int Dim, int SpaceDim>
const ElementKey& FunctionSpace<T, Dim, SpaceDim>::shared_trace(const FiniteElement<T, Dim>& element, int dim,
                                                                int index) const {
  const std::vector<std::optional<ElementKey>>& converted = conversions_[static_cast<std::size_t>(element.shape())];
  if (dim == 1 && !converted.empty() && converted[static_cast<std::size_t>(index)])
    return *converted[static_cast<std::size_t>(index)];
  return element.trace(dim, index).element;
}

template <class T, int Dim, int SpaceDim>
void FunctionSpace<T, Dim, SpaceDim>::check_hdiv_facets() const {
  const Mesh<T, Dim, SpaceDim>& mesh = *mesh_;
  const int facet_dim = Dim - 1;
  const std::string name = detail::name(family_);
  // Orientation of a facet in the global order relative to a cell, as in Mesh::orient: two cells are consistently
  // oriented across a facet if their signs differ.
  const auto sign = [&mesh](const CellEntity& side) {
    const ReferenceElement<T, Dim>& reference = reference_element<T, Dim>(mesh.cell_shape(side.cell));
    int s = reference.facet_normal(side.entity).dot(reference.outward_normal(side.entity)) > T(0) ? 1 : -1;
    if (mesh.cell_entity_orientations(side.cell, Dim - 1)[side.entity] != 0) s = -s;
    return s;
  };
  const Index num_facets = mesh.num_entities(facet_dim);
  for (Index f = 0; f < num_facets; ++f) {
    const Span<CellEntity> cells = mesh.entity_cells(facet_dim, f);
    if (cells.size() > 2)
      detail::invalid_argument("FunctionSpace: " + name + " at a junction: " + detail::entity_name(facet_dim, Dim) +
                               " " + std::to_string(f) + " is shared by " + std::to_string(cells.size()) +
                               " cells, and H(div) spaces need at most two cells per facet");
    if constexpr (Dim < SpaceDim) {
      if (cells.size() == 2 && sign(cells[0]) == sign(cells[1]))
        detail::invalid_argument("FunctionSpace: " + name + " on a surface needs consistently oriented cells, and cells " +
                                 std::to_string(cells[0].cell) + " and " + std::to_string(cells[1].cell) +
                                 " are not (see Mesh::orient)");
    }
  }
  // Across a hanging edge of a surface, the fine and the coarse cells must run along the edge in opposite directions.
  if constexpr (Dim == 2 && Dim < SpaceDim) {
    if (mesh.conforming()) return;
    const auto direction = [&mesh](const CellEntity& side) {  // the edge as the cell runs along its boundary
      const ScalarElement<T, Dim>& geometry = mesh.cell_element(side.cell);
      const ReferenceElement<T, Dim>& reference = reference_element<T, Dim>(geometry.shape());
      const Indices ends = reference.entity_vertices(1, side.entity);
      const Span<Index> nodes = mesh.cell_nodes(side.cell);
      Eigen::Matrix<T, SpaceDim, 1> d = mesh.nodes().col(nodes[geometry.entity_dofs(0, ends[1])[0]]) -
                                         mesh.nodes().col(nodes[geometry.entity_dofs(0, ends[0])[0]]);
      if (reference.facet_normal(side.entity).dot(reference.outward_normal(side.entity)) < T(0)) d = -d;
      return d;
    };
    for (Index c = 0; c < mesh.num_cells(); ++c)
      for (int f = 0; f < static_cast<int>(mesh.cell_entities(c, 1).size()); ++f) {
        const Span<CellEntity> across = mesh.neighbours(c, f);
        if (across.size() != 1 || mesh.cell_entities(across[0].cell, 1)[across[0].entity] == mesh.cell_entities(c, 1)[f])
          continue;
        if (direction(CellEntity{c, f}).dot(direction(across[0])) > T(0))
          detail::invalid_argument("FunctionSpace: " + name + " on a surface needs consistently oriented cells, and cells " +
                                   std::to_string(c) + " and " + std::to_string(across[0].cell) +
                                   " are not across their hanging edge (see Mesh::orient)");
      }
  }
}

template <class T, int Dim, int SpaceDim>
const detail::EntityTransform<T>& FunctionSpace<T, Dim, SpaceDim>::transform(Index cell, int dim, int index,
                                                                             int orientation) {
  const FiniteElement<T, Dim>& element = element_of(cell);
  auto& entities = transforms_[static_cast<std::size_t>(element.shape())][static_cast<std::size_t>(dim)];
  if (entities.empty()) {
    const ReferenceElement<T, Dim>& reference = reference_element<T, Dim>(element.shape());
    entities.resize(static_cast<std::size_t>(reference.num_entities(dim)));
    for (int i = 0; i < reference.num_entities(dim); ++i)
      entities[static_cast<std::size_t>(i)].resize(static_cast<std::size_t>(num_orientations(reference.entity_shape(dim, i))));
  }
  std::optional<detail::EntityTransform<T>>& slot =
      entities[static_cast<std::size_t>(index)][static_cast<std::size_t>(orientation)];
  if (slot) return *slot;
  if constexpr (Dim == 2) {
    const std::vector<std::optional<ElementKey>>& converted = conversions_[static_cast<std::size_t>(element.shape())];
    if (dim == 1 && !converted.empty() && converted[static_cast<std::size_t>(index)]) {
      slot = detail::converted_transform(element, index, orientation, *converted[static_cast<std::size_t>(index)]);
      return *slot;
    }
  }
  try {
    slot = detail::classify(element.dof_transformation(dim, index, orientation));
  } catch (const std::invalid_argument& error) {
    detail::rethrow("cell " + std::to_string(cell) + ", " + detail::entity_name(dim, Dim) + " " + std::to_string(index) +
                        ": the orders of the shared entity do not match (anisotropic orders must agree on shared "
                        "faces): ",
                    error);
  }
  if (slot->kind == detail::EntityTransform<T>::Kind::dense)
    detail::add_closure(element, dim, index, detail::owned_functionals(element, dim, index, orientation), *slot);
  return *slot;
}

template <class T, int Dim, int SpaceDim>
void FunctionSpace<T, Dim, SpaceDim>::number_entities() {
  const Mesh<T, Dim, SpaceDim>& mesh = *mesh_;
  const Index num_cells = mesh.num_cells();

  // Dimensions of the entities that own DOFs in some element.
  std::array<bool, Dim + 1> owns{};
  for (const auto& element : elements_) {
    if (!element) continue;
    const ReferenceElement<T, Dim>& reference = reference_element<T, Dim>(element->shape());
    for (int d = 0; d <= Dim; ++d)
      for (int i = 0; i < reference.num_entities(d); ++i)
        if (element->entity_dofs(d, i).size() > 0) owns[static_cast<std::size_t>(d)] = true;
  }

  // Hanging facets: the entities of the fine sides inside a coarse facet own no DOF (nothing to do when only the cells
  // own DOFs).
  std::array<std::vector<detail::FineFacet>, Dim> hanging;
  const bool hangs = !mesh.conforming() && std::any_of(owns.begin(), owns.end() - 1, [](bool b) { return b; });
  if (hangs) find_hanging(hanging);
  const auto is_hanging = [&](int d, Index e) {
    return hangs && d < Dim && hanging[static_cast<std::size_t>(d)][static_cast<std::size_t>(e)].cell >= 0;
  };

  // Pairs of different trace keys already found to give the same DOFs.
  std::vector<std::pair<ElementKey, ElementKey>> equal;
  const auto same_trace = [&equal](const ElementKey& a, const ElementKey& b) {
    if (a == b) return true;
    for (const auto& pair : equal)
      if ((pair.first == a && pair.second == b) || (pair.first == b && pair.second == a)) return true;
    if (!detail::same_trace(a, b)) return false;
    equal.emplace_back(a, b);
    return true;
  };

  // Number of DOFs of each entity, checked in every cell that contains it, then the first DOF of each entity.
  Index next = 0;
  for (int d = 0; d <= Dim; ++d) {
    const auto du = static_cast<std::size_t>(d);
    dimension_first_[du] = next;
    if (!owns[du]) continue;
    const Index n = mesh.num_entities(d);
    std::vector<Index>& offsets = entity_offsets_[du];
    offsets.assign(static_cast<std::size_t>(n) + 1, 0);
    std::vector<CellEntity> owner(static_cast<std::size_t>(n), CellEntity{-1, 0});
    for (Index c = 0; c < num_cells; ++c) {
      const FiniteElement<T, Dim>& element = element_of(c);
      const Span<Index> entities = mesh.cell_entities(c, d);
      for (int i = 0; i < static_cast<int>(entities.size()); ++i) {
        const auto e = static_cast<std::size_t>(entities[i]);
        const int count = element.entity_dofs(d, i).size();
        CellEntity& first = owner[e];
        if (first.cell < 0) {
          first = CellEntity{c, i};
          offsets[e + 1] = count;
          continue;
        }
        const auto fail = [&](const std::string& what) {
          detail::invalid_argument("FunctionSpace: cells " + std::to_string(first.cell) + " and " + std::to_string(c) +
                                   " give " + what + " to their shared " + detail::entity_name(d, Dim) + " " +
                                   std::to_string(e));
        };
        if (count != offsets[e + 1])
          fail(std::to_string(offsets[e + 1]) + " and " + std::to_string(count) + " DOFs");
        if (count == 0) continue;
        const ElementKey& mine = shared_trace(element, d, i);
        if (!same_trace(shared_trace(element_of(first.cell), d, first.entity), mine))
          fail(std::string("different traces (") + detail::name(mine.family) + " on the " + detail::name(mine.shape) +
               " with other points or orders: use the same points on every shape or SpaceOptions::conversion, and "
               "orders per direction that agree on the shared entities)");
      }
    }
    for (Index e = 0; e < n; ++e)
      if (is_hanging(d, e)) offsets[static_cast<std::size_t>(e) + 1] = 0;
    offsets[0] = next;
    for (std::size_t e = 0; e < static_cast<std::size_t>(n); ++e) offsets[e + 1] += offsets[e];
    next = offsets.back();
  }
  num_dofs_ = next;

  // DOFs of the cells, the permutations of the shared entities folded in.
  cell_offsets_.assign(static_cast<std::size_t>(num_cells) + 1, 0);
  for (Index c = 0; c < num_cells; ++c)
    cell_offsets_[static_cast<std::size_t>(c) + 1] = cell_offsets_[static_cast<std::size_t>(c)] + element_of(c).size();
  cell_dofs_.assign(static_cast<std::size_t>(cell_offsets_.back()), -1);
  using Kind = typename detail::EntityTransform<T>::Kind;
  bool constrained = false;
  for (Index c = 0; c < num_cells; ++c) {
    const FiniteElement<T, Dim>& element = element_of(c);
    Index* dofs = cell_dofs_.data() + cell_offsets_[static_cast<std::size_t>(c)];
    bool own = true;
    for (int d = 0; d <= Dim; ++d) {
      if (!owns[static_cast<std::size_t>(d)]) continue;
      const Span<Index> entities = mesh.cell_entities(c, d);
      const Span<std::uint8_t> orientations = mesh.cell_entity_orientations(c, d);
      for (int i = 0; i < static_cast<int>(entities.size()); ++i) {
        const Indices owned = element.entity_dofs(d, i);
        if (owned.size() == 0) continue;
        const Index first = entity_offsets_[static_cast<std::size_t>(d)][static_cast<std::size_t>(entities[i])];
        // Vertices and cells have a single orientation.
        const detail::EntityTransform<T>* t = d > 0 && d < Dim ? &transform(c, d, i, orientations[i]) : nullptr;
        const bool permuted = t != nullptr && (t->kind == Kind::permutation || t->kind == Kind::signed_permutation);
        if (t != nullptr && (t->kind == Kind::signed_permutation || t->kind == Kind::dense)) transformed_ = true;
        if (is_hanging(d, entities[i])) {  // no DOF: the rows of the cell come from the coarse functions
          own = false;
          continue;
        }
        for (int a = 0; a < owned.size(); ++a)
          dofs[owned[permuted ? t->permutation[static_cast<std::size_t>(a)] : a]] = first + a;
      }
    }
    constrained = constrained || !own;
    FE_ASSERT(!own || std::find(dofs, dofs + element.size(), Index(-1)) == dofs + element.size());
  }
  if (constrained) constrain_cells(hanging);
}

template <class T, int Dim, int SpaceDim>
void FunctionSpace<T, Dim, SpaceDim>::number_cells() {
  const Index num_cells = mesh_->num_cells();
  cell_offsets_.assign(static_cast<std::size_t>(num_cells) + 1, 0);
  for (Index c = 0; c < num_cells; ++c)
    cell_offsets_[static_cast<std::size_t>(c) + 1] = cell_offsets_[static_cast<std::size_t>(c)] + element_of(c).size();
  num_dofs_ = cell_offsets_.back();
  cell_dofs_.resize(static_cast<std::size_t>(num_dofs_));
  std::iota(cell_dofs_.begin(), cell_dofs_.end(), Index(0));
}

// --- description ---

template <class T, int Dim, int SpaceDim>
MapType FunctionSpace<T, Dim, SpaceDim>::map_type() const noexcept {
  if (options_.l2_piola) return MapType::l2_piola;
  if (detail::is_hdiv(family_)) return MapType::contravariant_piola;
  if (detail::is_hcurl(family_)) return MapType::covariant_piola;
  return MapType::identity;
}

template <class T, int Dim, int SpaceDim>
void FunctionSpace<T, Dim, SpaceDim>::check_cell(Index cell, const char* where) const {
  const Index count = static_cast<Index>(cell_offsets_.size()) - 1;
  if (cell < 0 || cell >= count)
    detail::invalid_argument(std::string(where) + ": no cell " + std::to_string(cell) + " (" + std::to_string(count) +
                             " cells)");
}

template <class T, int Dim, int SpaceDim>
const FiniteElement<T, Dim>& FunctionSpace<T, Dim, SpaceDim>::element(Index cell) const {
  check_cell(cell, "FunctionSpace::element");
  return element_of(cell);
}

template <class T, int Dim, int SpaceDim>
template <class Negate, class Dense>
void FunctionSpace<T, Dim, SpaceDim>::for_each_transform(Index cell, Negate&& negate, Dense&& dense) const {
  if (!transformed_) return;
  using Kind = typename detail::EntityTransform<T>::Kind;
  const FiniteElement<T, Dim>& element = element_of(cell);
  const detail::ElementTransforms<T, Dim>& transforms = transforms_[static_cast<std::size_t>(element.shape())];
  for (int d = 1; d < Dim; ++d) {
    const auto& entities = transforms[static_cast<std::size_t>(d)];
    if (entities.empty()) continue;
    const Span<std::uint8_t> orientations = mesh_->cell_entity_orientations(cell, d);
    for (Index i = 0; i < orientations.size(); ++i) {
      // Empty for a sub-entity without DOFs.
      const auto& slot = entities[static_cast<std::size_t>(i)][orientations[i]];
      if (!slot || slot->kind == Kind::identity || slot->kind == Kind::permutation) continue;
      const Indices owned = element.entity_dofs(d, static_cast<int>(i));
      if (slot->kind == Kind::dense) {
        dense(d, static_cast<int>(i), static_cast<int>(orientations[i]), owned, *slot);
        continue;
      }
      for (int a = 0; a < owned.size(); ++a)
        if (slot->signs[static_cast<std::size_t>(a)] < 0) negate(owned[slot->permutation[static_cast<std::size_t>(a)]]);
    }
  }
}

// --- numbering ---

template <class T, int Dim, int SpaceDim>
Span<Index> FunctionSpace<T, Dim, SpaceDim>::cell_dofs(Index cell) const {
  check_cell(cell, "FunctionSpace::cell_dofs");
  if (const detail::CellConstraint<T>* rows = constraint(cell))
    return Span<Index>(rows->dofs.data(), static_cast<Index>(rows->dofs.size()));
  const auto c = static_cast<std::size_t>(cell);
  return Span<Index>(cell_dofs_.data() + cell_offsets_[c], cell_offsets_[c + 1] - cell_offsets_[c]);
}

template <class T, int Dim, int SpaceDim>
DofRange FunctionSpace<T, Dim, SpaceDim>::entity_dofs(int dim, Index e) const {
  if (dim < 0 || dim > Dim)
    detail::invalid_argument("FunctionSpace::entity_dofs: dimension " + std::to_string(dim) + " is not between 0 and " +
                             std::to_string(Dim));
  const auto d = static_cast<std::size_t>(dim);
  const std::vector<Index>& offsets = options_.broken && dim == Dim ? cell_offsets_ : entity_offsets_[d];
  const Index count = offsets.empty() ? mesh_->num_entities(dim) : static_cast<Index>(offsets.size()) - 1;
  if (e < 0 || e >= count)
    detail::invalid_argument("FunctionSpace::entity_dofs: no entity " + std::to_string(e) + " of dimension " +
                             std::to_string(dim) + " (" + std::to_string(count) + " entities)");
  if (offsets.empty()) return DofRange{dimension_first_[d], 0};
  const auto i = static_cast<std::size_t>(e);
  return DofRange{offsets[i], static_cast<int>(offsets[i + 1] - offsets[i])};
}

// --- selections ---

template <class T, int Dim, int SpaceDim>
std::vector<Index> FunctionSpace<T, Dim, SpaceDim>::selected_facets(const std::vector<int>& colors) const {
  const Mesh<T, Dim, SpaceDim>& mesh = *mesh_;
  const int facet_dim = Dim - 1;
  const std::vector<int>& facet_colors = mesh.colors(facet_dim);
  const Index num_facets = mesh.num_entities(facet_dim);
  std::vector<Index> result;
  for (Index f = 0; f < num_facets; ++f) {
    bool selected = false;
    if (colors.empty()) {
      const Span<CellEntity> cells = mesh.entity_cells(facet_dim, f);
      selected = cells.size() == 1 && mesh.neighbours(cells[0].cell, cells[0].entity).size() == 0;
    } else {
      // The colours of dimension 0 are those of the nodes.
      const Index slot = Dim == 1 ? mesh.vertex_node(f) : f;
      selected = std::find(colors.begin(), colors.end(), facet_colors[static_cast<std::size_t>(slot)]) != colors.end();
    }
    if (selected) result.push_back(f);
  }
  return result;
}

template <class T, int Dim, int SpaceDim>
std::vector<Index> FunctionSpace<T, Dim, SpaceDim>::boundary_dofs(const std::vector<int>& colors) const {
  std::vector<Index> result;
  if (family_ == Family::DG || family_ == Family::DG_points) return result;
  const int facet_dim = Dim - 1;
  for (const Index f : selected_facets(colors)) {
    for (const CellEntity& side : mesh_->entity_cells(facet_dim, f)) {
      const Span<Index> dofs = cell_dofs(side.cell);
      const std::vector<int>& trace = element_of(side.cell).trace(facet_dim, side.entity).dofs;
      const detail::CellConstraint<T>* rows = constraint(side.cell);
      if (rows == nullptr) {
        for (int local : trace) result.push_back(dofs[local]);
        continue;
      }
      // The rows whose functions, own or hanging, have a trace on the facet.
      const auto on_facet = [&trace](int function) {
        return function >= 0 && std::find(trace.begin(), trace.end(), function) != trace.end();
      };
      for (std::size_t r = 0; r < rows->dofs.size(); ++r) {
        bool touches = on_facet(rows->own[r]);
        for (int k = rows->offsets[r]; k < rows->offsets[r + 1] && !touches; ++k)
          touches = on_facet(rows->functions[static_cast<std::size_t>(k)]);
        if (touches) result.push_back(rows->dofs[r]);
      }
    }
  }
  std::sort(result.begin(), result.end());
  result.erase(std::unique(result.begin(), result.end()), result.end());
  return result;
}

template <class T, int Dim, int SpaceDim>
PointMatrix<T, SpaceDim> FunctionSpace<T, Dim, SpaceDim>::dof_points() const {
  const Mesh<T, Dim, SpaceDim>& mesh = *mesh_;
  PointMatrix<T, SpaceDim> result(SpaceDim, num_dofs_);
  PointMatrix<T, Dim> xi;
  Matrix<T> x;  // a PointMatrix<T, 1> is a row vector, which a MatrixOut<T> cannot view
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    const FiniteElement<T, Dim>& element = element_of(c);
    xi = element.dof_points();
    // A sub-entity recombined by a dense block has the DOFs of the mesh entity: its points (the target points on a
    // converted edge) move to the orientation of the mesh entity. The permutations are in cell_dofs.
    for_each_transform(
        c, [](int) {},
        [&](int d, int i, int orientation, Indices owned, const detail::EntityTransform<T>& t) {
          const detail::Reorientation<T, Dim> r = detail::reorientation<T, Dim>(element.shape(), d, i, orientation);
          for (int a = 0; a < owned.size(); ++a) {
            const Eigen::Matrix<T, Dim, 1> own = t.points.size() == 0 ? Eigen::Matrix<T, Dim, 1>(xi.col(owned[a]))
                                                                       : Eigen::Matrix<T, Dim, 1>(t.points.col(a));
            xi.col(owned[a]) = r.point_map * own + r.shift;
          }
        });
    x.resize(SpaceDim, xi.cols());
    mesh.map(c, xi, x);
    for_each_own(c, [&](int i, Index dof) { result.col(dof) = x.col(i); });
  }
  return result;
}

// --- rows of the cells ---

template <class T, int Dim, int SpaceDim>
void FunctionSpace<T, Dim, SpaceDim>::transform_rows(Index cell, Matrix<T>& m) const {
  struct Dense {
    Indices owned;
    const detail::EntityTransform<T>* transform;
  };
  std::vector<int> negated;
  std::vector<Dense> dense;
  for_each_transform(
      cell, [&negated](int row) { negated.push_back(row); },
      [&dense](int, int, int, Indices owned, const detail::EntityTransform<T>& t) { dense.push_back(Dense{owned, &t}); });
  Matrix<T> rows;
  const auto gather = [&rows, &m](Indices owned) {
    rows.resize(owned.size(), m.cols());
    for (int a = 0; a < owned.size(); ++a) rows.row(a) = m.row(owned[a]);
  };
  for (auto d = dense.rbegin(); d != dense.rend(); ++d) {
    const std::vector<int>& closed = d->transform->closed;
    if (closed.empty()) continue;
    gather(d->owned);
    for (std::size_t r = 0; r < closed.size(); ++r)
      m.row(closed[r]).noalias() -= d->transform->closure.row(static_cast<Eigen::Index>(r)) * rows;
  }
  for (const int row : negated) m.row(row) *= T(-1);
  for (const Dense& d : dense) {
    gather(d.owned);
    const Matrix<T> product = *d.transform->matrix * rows;
    for (int a = 0; a < d.owned.size(); ++a) m.row(d.owned[a]) = product.row(a);
  }
}

template <class T, int Dim, int SpaceDim>
void FunctionSpace<T, Dim, SpaceDim>::constrain_rows(Index cell, Matrix<T>& m) const {
  const detail::CellConstraint<T>* rows = constraint(cell);
  if (rows == nullptr) return;
  Matrix<T> out(static_cast<Eigen::Index>(rows->dofs.size()), m.cols());
  detail::constrain(*rows, m, out);
  m = std::move(out);
}

template <class T, int Dim, int SpaceDim>
template <class F>
void FunctionSpace<T, Dim, SpaceDim>::for_each_own(Index cell, F&& f) const {
  if (const detail::CellConstraint<T>* rows = constraint(cell)) {
    for (std::size_t r = 0; r < rows->dofs.size(); ++r)
      if (rows->own[r] >= 0) f(rows->own[r], rows->dofs[r]);
    return;
  }
  const auto c = static_cast<std::size_t>(cell);
  for (Index i = 0; i < cell_offsets_[c + 1] - cell_offsets_[c]; ++i)
    f(static_cast<int>(i), cell_dofs_[static_cast<std::size_t>(cell_offsets_[c] + i)]);
}

template <class T, int Dim, int SpaceDim>
std::pair<int, Index> FunctionSpace<T, Dim, SpaceDim>::dof_entity(Index dof) const {
  for (int d = Dim; d >= 0; --d) {
    const std::vector<Index>& offsets = entity_offsets_[static_cast<std::size_t>(d)];
    if (offsets.empty() || dof < offsets.front() || dof >= offsets.back()) continue;
    const auto next = std::upper_bound(offsets.begin(), offsets.end(), dof);
    return {d, static_cast<Index>(next - offsets.begin()) - 1};
  }
  throw std::logic_error("fe: FunctionSpace: internal error: DOF " + std::to_string(dof) + " has no entity");
}

// --- hanging facets ---

template <class T, int Dim, int SpaceDim>
CellEntity FunctionSpace<T, Dim, SpaceDim>::coarse_side(Index cell, int facet) const {
  const Mesh<T, Dim, SpaceDim>& mesh = *mesh_;
  const Index own = mesh.cell_entities(cell, Dim - 1)[facet];
  for (const CellEntity& other : mesh.neighbours(cell, facet))
    if (mesh.cell_entities(other.cell, Dim - 1)[other.entity] != own) return other;
  return CellEntity{-1, -1};
}

template <class T, int Dim, int SpaceDim>
void FunctionSpace<T, Dim, SpaceDim>::find_hanging(std::array<std::vector<detail::FineFacet>, Dim>& hanging) const {
  const Mesh<T, Dim, SpaceDim>& mesh = *mesh_;
  for (int d = 0; d < Dim; ++d)
    hanging[static_cast<std::size_t>(d)].assign(static_cast<std::size_t>(mesh.num_entities(d)), detail::FineFacet{});
  if constexpr (Dim >= 2) {
    constexpr int F = Dim - 1;
    const auto mask = [](Indices vertices) {
      unsigned m = 0;
      for (int v : vertices) m |= 1u << v;
      return m;
    };
    for (Index c = 0; c < mesh.num_cells(); ++c) {
      const Span<Index> facets = mesh.cell_entities(c, F);
      const ReferenceElement<T, Dim>& reference = reference_element<T, Dim>(mesh.cell_shape(c));
      for (int f = 0; f < static_cast<int>(facets.size()); ++f) {
        int candidates = 0;
        for (const CellEntity& other : mesh.neighbours(c, f))
          if (mesh.cell_entities(other.cell, F)[other.entity] != facets[f]) ++candidates;
        if (candidates == 0) continue;
        if (mesh.entity_cells(F, facets[f]).size() > 1)
          detail::invalid_argument("FunctionSpace: " + std::string(detail::entity_name(F, Dim)) + " " +
                                   std::to_string(facets[f]) + " hangs at a junction (more than two cells), which " +
                                   "conforming spaces do not support");
        if (candidates > 1) continue;  // the coarse side
        const CellEntity coarse = coarse_side(c, f);
        // The fine facet and the coarse one have the same trace element, in the same directions.
        const ElementKey& fine_key = shared_trace(element_of(c), F, f);
        const ElementKey& coarse_key = shared_trace(element_of(coarse.cell), F, coarse.entity);
        if (!detail::same_trace(fine_key, coarse_key))
          detail::invalid_argument("FunctionSpace: cells " + std::to_string(c) + " and " + std::to_string(coarse.cell) +
                                   " give different traces to their hanging " + detail::entity_name(F, Dim) +
                                   " (use the same points and orders on every shape)");
        if constexpr (Dim == 3) {
          if (fine_key.shape == Shape::quadrangle && fine_key.orders.size() == 2 && fine_key.orders[0] != fine_key.orders[1]) {
            // The directions of the fine facet in the coarse one: no exchange of the axes.
            const ReferenceElement<T, Dim>& theirs = reference_element<T, Dim>(mesh.cell_shape(coarse.cell));
            const AffineMap<T, Dim, F>& in_coarse = theirs.template entity_map<F>(coarse.entity);
            const Eigen::Matrix<T, F, Dim> left =
                (in_coarse.jacobian.transpose() * in_coarse.jacobian).inverse() * in_coarse.jacobian.transpose();
            const Eigen::Matrix<T, F, F> M = left * mesh.hanging_map(c, f).jacobian;
            const ElementKey& own_key = element_of(c).trace(F, f).element;
            const ElementKey& their_key = element_of(coarse.cell).trace(F, coarse.entity).element;
            const bool exchanged = std::abs(M(0, 1)) > std::abs(M(0, 0));
            if ((own_key.orders[0] == their_key.orders[0]) == exchanged)
              detail::invalid_argument("FunctionSpace: cells " + std::to_string(c) + " and " +
                                       std::to_string(coarse.cell) + " give their hanging face anisotropic orders in "
                                       "exchanged directions");
          }
        }
        const unsigned facet_mask = mask(reference.entity_vertices(F, f));
        for (int d = 0; d < Dim; ++d) {
          const Span<Index> entities = mesh.cell_entities(c, d);
          const Span<Index> theirs = mesh.cell_entities(coarse.cell, d);
          for (int i = 0; i < static_cast<int>(entities.size()); ++i) {
            if ((mask(reference.entity_vertices(d, i)) & ~facet_mask) != 0) continue;  // not on the facet
            if (std::find(theirs.begin(), theirs.end(), entities[i]) != theirs.end()) continue;  // also coarse
            detail::FineFacet& slot = hanging[static_cast<std::size_t>(d)][static_cast<std::size_t>(entities[i])];
            if (slot.cell < 0) slot = detail::FineFacet{c, f};
          }
        }
      }
    }
  }
}

template <class T, int Dim, int SpaceDim>
const detail::EntityTransform<T>* FunctionSpace<T, Dim, SpaceDim>::stored_transform(Index cell, int dim,
                                                                                    int index) const {
  if (dim == 0 || dim == Dim) return nullptr;
  const auto& entities = transforms_[static_cast<std::size_t>(element_of(cell).shape())][static_cast<std::size_t>(dim)];
  if (entities.empty()) return nullptr;
  const int orientation = mesh_->cell_entity_orientations(cell, dim)[index];
  const auto& slot = entities[static_cast<std::size_t>(index)][static_cast<std::size_t>(orientation)];
  return slot ? &*slot : nullptr;
}

template <class T, int Dim, int SpaceDim>
std::pair<int, int> FunctionSpace<T, Dim, SpaceDim>::entity_function(Index cell, int dim, int index, int a) const {
  using Kind = typename detail::EntityTransform<T>::Kind;
  const Indices owned = element_of(cell).entity_dofs(dim, index);
  const detail::EntityTransform<T>* t = stored_transform(cell, dim, index);
  if (t == nullptr || t->kind == Kind::identity || t->kind == Kind::dense) return {owned[a], 1};
  const auto b = static_cast<std::size_t>(a);
  return {owned[t->permutation[b]], t->kind == Kind::signed_permutation ? int(t->signs[b]) : 1};
}

template <class T, int Dim, int SpaceDim>
Matrix<T> FunctionSpace<T, Dim, SpaceDim>::global_values(Index cell, PointsIn<T, Dim> xi) const {
  const FiniteElement<T, Dim>& element = element_of(cell);
  const Eigen::Index n = xi.cols();
  const Eigen::Index size = element.size();
  Matrix<T> reference(size, element.value_size() * n);
  detail::evaluate_basis<T, Dim>(element, detail::BasisQuantity::value, xi, reference);
  const MapType map = map_type();
  Matrix<T> m;
  if (map == MapType::identity) {
    m = std::move(reference);
  } else {
    std::vector<Jacobian<T, SpaceDim, Dim>> J;
    mesh_->jacobians(cell, xi, J);
    if (map == MapType::l2_piola) {
      m = std::move(reference);
      for (Eigen::Index q = 0; q < n; ++q)
        m.col(q) /= detail::jacobian_measure<T, SpaceDim, Dim>(J[static_cast<std::size_t>(q)]);
    } else {
      m.resize(size, SpaceDim * n);
      for (Eigen::Index q = 0; q < n; ++q) {
        // u = A u_ref with A = J / g (contravariant) or J^+T (covariant): row i of point q times A^T.
        const Jacobian<T, SpaceDim, Dim>& j = J[static_cast<std::size_t>(q)];
        Eigen::Matrix<T, Dim, SpaceDim> At;
        if (map == MapType::contravariant_piola) {
          At = j.transpose() / detail::jacobian_measure<T, SpaceDim, Dim>(j);
        } else {
          const Eigen::Matrix<T, Dim, Dim> metric = j.transpose() * j;
          At = metric.inverse() * j.transpose();
        }
        m.middleCols(SpaceDim * q, SpaceDim).noalias() = reference.middleCols(Dim * q, Dim) * At;
      }
    }
  }
  transform_rows(cell, m);
  constrain_rows(cell, m);
  return m;
}

template <class T, int Dim, int SpaceDim>
std::vector<std::vector<std::pair<Index, T>>> FunctionSpace<T, Dim, SpaceDim>::entity_constraint(
    int dim, Index e, const detail::FineFacet& fine) const {
  using std::abs;
  std::vector<std::vector<std::pair<Index, T>>> result;
  if constexpr (Dim < 2) {
    throw std::logic_error("fe: FunctionSpace: internal error: hanging entity " + std::to_string(e) + " of dimension " +
                           std::to_string(dim) + " in a mesh of lines (" + std::to_string(fine.cell) + ")");
  } else {
    const Mesh<T, Dim, SpaceDim>& mesh = *mesh_;
    const Index c = fine.cell;
    const int f = fine.facet;
    const FiniteElement<T, Dim>& element = element_of(c);
    const ReferenceElement<T, Dim>& reference = reference_element<T, Dim>(element.shape());
    const Span<Index> entities = mesh.cell_entities(c, dim);
    const int k = static_cast<int>(std::find(entities.begin(), entities.end(), e) - entities.begin());
    const Indices owned = element.entity_dofs(dim, k);
    const Matrix<T>& I = element.interpolation_matrix();
    const int width = element.value_size();
    const std::vector<int> points = detail::read_points(I, width, owned);
    const auto n = static_cast<Eigen::Index>(points.size());

    // The points where the DOFs of the entity read, in the fine cell: moved to the orientation of the mesh entity on a
    // sub-entity recombined by a dense block (the target points on a converted edge), as the transforms take them.
    PointMatrix<T, Dim> xi(Dim, n);
    for (Eigen::Index s = 0; s < n; ++s)
      xi.col(s) = element.interpolation_points().col(points[static_cast<std::size_t>(s)]);
    const detail::EntityTransform<T>* t = stored_transform(c, dim, k);
    std::optional<detail::Reorientation<T, Dim>> moved;
    if (t != nullptr && t->kind == detail::EntityTransform<T>::Kind::dense) {
      moved = detail::reorientation<T, Dim>(element.shape(), dim, k, mesh.cell_entity_orientations(c, dim)[k]);
      const std::vector<int> readers = detail::point_readers(I, width, owned, points);
      for (Eigen::Index s = 0; s < n; ++s) {
        const Eigen::Matrix<T, Dim, 1> own =
            t->points.size() == 0 ? Eigen::Matrix<T, Dim, 1>(xi.col(s))
                                  : Eigen::Matrix<T, Dim, 1>(t->points.col(readers[static_cast<std::size_t>(s)]));
        xi.col(s) = moved->point_map * own + moved->shift;
      }
    }

    // The same points in the coarse cell: through the parametrization of the fine facet, then the map of module 2.
    const AffineMap<T, Dim, Dim - 1>& facet_map = reference.template entity_map<Dim - 1>(f);
    const Eigen::Matrix<T, Dim - 1, Dim> left =
        (facet_map.jacobian.transpose() * facet_map.jacobian).inverse() * facet_map.jacobian.transpose();
    const AffineMap<T, Dim, Dim - 1> in_coarse = mesh.hanging_map(c, f);
    const CellEntity coarse = coarse_side(c, f);
    const PointMatrix<T, Dim> coarse_xi =
        (in_coarse.jacobian * (left * (xi.colwise() - facet_map.origin))).colwise() + in_coarse.origin;

    // The global functions of the coarse cell whose trace on its facet may not vanish: their own function, or one of
    // their hanging functions, is in the trace of the facet.
    const Matrix<T> values = global_values(coarse.cell, coarse_xi);
    const std::vector<int>& trace = element_of(coarse.cell).trace(Dim - 1, coarse.entity).dofs;
    const auto on_facet = [&trace](int function) {
      return function >= 0 && std::find(trace.begin(), trace.end(), function) != trace.end();
    };
    const Span<Index> coarse_dofs = cell_dofs(coarse.cell);
    const detail::CellConstraint<T>* coarse_rows = constraint(coarse.cell);
    std::vector<std::size_t> candidates;
    for (std::size_t r = 0; r < static_cast<std::size_t>(coarse_dofs.size()); ++r) {
      bool touches = on_facet(coarse_rows == nullptr ? static_cast<int>(r) : coarse_rows->own[r]);
      if (coarse_rows != nullptr)
        for (int q = coarse_rows->offsets[r]; q < coarse_rows->offsets[r + 1] && !touches; ++q)
          touches = on_facet(coarse_rows->functions[static_cast<std::size_t>(q)]);
      if (touches) candidates.push_back(r);
    }

    // Their values pulled back to the fine cell. On a surface, a vector seen from the coarse cell keeps its components
    // along the edge and across it, the conormal of the coarse cell becoming that of the fine cell (as the Piola maps
    // of the two cells of a shared edge do).
    const int physical_size = value_size();
    std::vector<Jacobian<T, SpaceDim, Dim>> J;
    mesh.jacobians(c, xi, J);
    std::vector<Eigen::Matrix<T, SpaceDim, 1>> tangents, fine_conormals, coarse_conormals;
    if constexpr (Dim == 2 && SpaceDim == 3) {
      if (physical_size == SpaceDim) {
        std::vector<Jacobian<T, SpaceDim, Dim>> coarse_J;
        mesh.jacobians(coarse.cell, coarse_xi, coarse_J);
        const ReferenceElement<T, Dim>& theirs = reference_element<T, Dim>(element_of(coarse.cell).shape());
        const auto conormal = [](const Jacobian<T, SpaceDim, Dim>& j, const Eigen::Matrix<T, Dim, 1>& normal) {
          const Eigen::Matrix<T, Dim, Dim> metric = j.transpose() * j;
          return Eigen::Matrix<T, SpaceDim, 1>((j * (metric.inverse() * normal)).normalized());
        };
        for (std::size_t q = 0; q < static_cast<std::size_t>(n); ++q) {
          tangents.push_back((J[q] * facet_map.jacobian).normalized());
          fine_conormals.push_back(conormal(J[q], reference.outward_normal(f)));
          coarse_conormals.push_back(conormal(coarse_J[q], theirs.outward_normal(coarse.entity)));
        }
      }
    }
    const int form = detail::trace_form(family_, dim);
    result.resize(static_cast<std::size_t>(owned.size()));
    Matrix<T> physical(physical_size, n), pulled;
    T largest = T(0);
    for (const std::size_t r : candidates) {
      for (Eigen::Index s = 0; s < n; ++s) {
        physical.col(s) = values.block(static_cast<Eigen::Index>(r), physical_size * s, 1, physical_size).transpose();
        if (!tangents.empty()) {
          const auto q = static_cast<std::size_t>(s);
          const Eigen::Matrix<T, SpaceDim, 1> u = physical.col(s);
          physical.col(s) = u.dot(tangents[q]) * tangents[q] - u.dot(coarse_conormals[q]) * fine_conormals[q];
        }
      }
      detail::pull_back<T, Dim, SpaceDim>(map_type(), J, physical, pulled);
      if (moved && form == 1) pulled *= moved->determinant;
      if (moved && form == 2)
        for (Eigen::Index s = 0; s < n; ++s) {
          const Eigen::Matrix<T, Dim, 1> v = moved->one_form * pulled.col(s);
          pulled.col(s) = v;
        }
      for (int a = 0; a < owned.size(); ++a) {
        const auto [function, sign] = entity_function(c, dim, k, a);
        T value = T(0);
        for (Eigen::Index s = 0; s < n; ++s)
          value += (I.block(function, Eigen::Index(points[static_cast<std::size_t>(s)]) * width, 1, width) *
                    pulled.col(s))
                       .value();
        value *= T(sign);
        largest = std::max(largest, abs(value));
        result[static_cast<std::size_t>(a)].emplace_back(coarse_dofs[static_cast<Index>(r)], value);
      }
    }
    // The coarse functions that vanish there (to rounding) do not reach the entity.
    const T limit = T(64) * std::numeric_limits<T>::epsilon() * largest;
    for (auto& weights : result)
      weights.erase(std::remove_if(weights.begin(), weights.end(),
                                   [limit](const std::pair<Index, T>& w) { return abs(w.second) <= limit; }),
                    weights.end());
  }
  return result;
}

template <class T, int Dim, int SpaceDim>
void FunctionSpace<T, Dim, SpaceDim>::constrain_cells(const std::array<std::vector<detail::FineFacet>, Dim>& hanging) {
  const Mesh<T, Dim, SpaceDim>& mesh = *mesh_;
  const Index num_cells = mesh.num_cells();
  using Weights = std::vector<std::vector<std::pair<Index, T>>>;
  const auto hangs = [&hanging](int d, Index e) {
    return d < Dim && hanging[static_cast<std::size_t>(d)][static_cast<std::size_t>(e)].cell >= 0;
  };
  // The cells with a hanging sub-entity that owns DOFs.
  std::vector<char> needs(static_cast<std::size_t>(num_cells), 0);
  std::size_t count = 0;
  for (Index c = 0; c < num_cells; ++c) {
    const FiniteElement<T, Dim>& element = element_of(c);
    for (int d = 0; d < Dim && !needs[static_cast<std::size_t>(c)]; ++d) {
      const Span<Index> entities = mesh.cell_entities(c, d);
      for (int i = 0; i < static_cast<int>(entities.size()); ++i)
        if (hangs(d, entities[i]) && element.entity_dofs(d, i).size() > 0) needs[static_cast<std::size_t>(c)] = 1;
    }
    if (needs[static_cast<std::size_t>(c)]) ++count;
  }
  constraint_of_.assign(static_cast<std::size_t>(num_cells), -1);
  constraints_.reserve(count);  // the rows of a cell stay where they are while the others are built
  std::array<std::vector<Weights>, Dim> weights;
  std::array<std::vector<char>, Dim> computed;
  for (int d = 0; d < Dim; ++d) {
    weights[static_cast<std::size_t>(d)].resize(hanging[static_cast<std::size_t>(d)].size());
    computed[static_cast<std::size_t>(d)].assign(hanging[static_cast<std::size_t>(d)].size(), 0);
  }
  std::vector<char> state(static_cast<std::size_t>(num_cells), 0);  // 1: being built, 2: built

  // A hanging entity reads the global functions of the coarse cell across its fine facet, which must be built first
  // when it has hanging sub-entities itself (a coarse facet with edges on a coarser edge).
  std::function<void(Index)> build;
  const auto entity = [&](int d, Index e) {
    const auto du = static_cast<std::size_t>(d);
    if (computed[du][static_cast<std::size_t>(e)]) return;
    const detail::FineFacet& fine = hanging[du][static_cast<std::size_t>(e)];
    const Index coarse = coarse_side(fine.cell, fine.facet).cell;
    if (needs[static_cast<std::size_t>(coarse)] && state[static_cast<std::size_t>(coarse)] != 2) {
      if (state[static_cast<std::size_t>(coarse)] == 1)
        throw std::logic_error("fe: FunctionSpace: internal error: the hanging facets around cell " +
                               std::to_string(coarse) + " form a cycle");
      build(coarse);
    }
    weights[du][static_cast<std::size_t>(e)] = entity_constraint(d, e, fine);
    computed[du][static_cast<std::size_t>(e)] = 1;
  };
  build = [&](Index c) {
    state[static_cast<std::size_t>(c)] = 1;
    const FiniteElement<T, Dim>& element = element_of(c);
    const Index* flat = cell_dofs_.data() + cell_offsets_[static_cast<std::size_t>(c)];
    detail::CellConstraint<T> rows;
    // Own rows, in the order of the element.
    std::vector<std::vector<std::pair<int, T>>> added;
    for (int i = 0; i < element.size(); ++i)
      if (flat[i] >= 0) {
        rows.dofs.push_back(flat[i]);
        rows.own.push_back(i);
      }
    added.resize(rows.dofs.size());
    std::vector<std::pair<Index, std::vector<std::pair<int, T>>>> extra;  // coarse DOFs that are not own
    const auto row_of = [&](Index dof) -> std::vector<std::pair<int, T>>& {
      for (std::size_t r = 0; r < rows.dofs.size(); ++r)
        if (rows.dofs[r] == dof) return added[r];
      for (auto& x : extra)
        if (x.first == dof) return x.second;
      return extra.emplace_back(dof, std::vector<std::pair<int, T>>()).second;
    };
    for (int d = 0; d < Dim; ++d) {
      const Span<Index> entities = mesh.cell_entities(c, d);
      for (int i = 0; i < static_cast<int>(entities.size()); ++i) {
        if (!hangs(d, entities[i]) || element.entity_dofs(d, i).size() == 0) continue;
        entity(d, entities[i]);
        const Weights& w = weights[static_cast<std::size_t>(d)][static_cast<std::size_t>(entities[i])];
        for (std::size_t a = 0; a < w.size(); ++a) {
          const int function = entity_function(c, d, i, static_cast<int>(a)).first;
          for (const auto& [dof, weight] : w[a]) row_of(dof).emplace_back(function, weight);
        }
      }
    }
    std::sort(extra.begin(), extra.end(), [](const auto& x, const auto& y) { return x.first < y.first; });
    for (auto& x : extra) {
      rows.dofs.push_back(x.first);
      rows.own.push_back(-1);
      added.push_back(std::move(x.second));
    }
    rows.offsets.push_back(0);
    for (const auto& list : added) {
      for (const auto& [function, weight] : list) {
        rows.functions.push_back(function);
        rows.weights.push_back(weight);
      }
      rows.offsets.push_back(static_cast<int>(rows.functions.size()));
    }
    constraint_of_[static_cast<std::size_t>(c)] = static_cast<int>(constraints_.size());
    constraints_.push_back(std::move(rows));
    state[static_cast<std::size_t>(c)] = 2;
  };
  for (Index c = 0; c < num_cells; ++c)
    if (needs[static_cast<std::size_t>(c)] && state[static_cast<std::size_t>(c)] == 0) build(c);
}

}  // namespace fe
