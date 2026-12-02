#pragma once
/// \file
/// Implementation of function_space.hpp.

#include <algorithm>
#include <cmath>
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

/// Closure correction of the dense transform t of sub-entity (dim, index) in orientation `orientation` (see
/// EntityTransform::closure). L(a, k) = l_a(phi_k), with l_a the DOFs owned by the sub-entity taken in the orientation
/// of the mesh entity (as interpolate takes them: the interpolation points moved by the Reorientation, densities times
/// det A^-1, 1-forms through A^-T) and phi_k the reference functions; the corrected function phi_k - sum_b D(b, k)
/// phi_owned[b], D = L_oo^-1 L, is the one on which every l_a vanishes. Only the other functions of the closure can
/// need it (the others vanish on the sub-entity), and only those whose column of D is not zero up to sqrt(epsilon) are
/// kept.
template <class T, int Dim>
void add_closure(const FiniteElement<T, Dim>& element, int dim, int index, int orientation, EntityTransform<T>& t) {
  const Indices owned = element.entity_dofs(dim, index);
  std::vector<int> candidates;
  for (const int k : element.trace(dim, index).dofs)
    if (std::find(owned.begin(), owned.end(), k) == owned.end()) candidates.push_back(k);
  if (candidates.empty()) return;
  const Matrix<T>& I = element.interpolation_matrix();
  const int value_size = element.value_size();
  const std::vector<int> points = read_points(I, value_size, owned);
  const Reorientation<T, Dim> r = reorientation<T, Dim>(element.shape(), dim, index, orientation);
  const auto m = static_cast<Eigen::Index>(points.size());
  PointMatrix<T, Dim> moved(Dim, m);
  for (Eigen::Index j = 0; j < m; ++j)
    moved.col(j) = r.point_map * element.interpolation_points().col(points[static_cast<std::size_t>(j)]) + r.shift;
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
  const Matrix<T> L = rows * values.transpose();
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
  if (options.conversion) detail::invalid_argument("FunctionSpace: the conversion mode is not implemented yet");
  const bool shared = !options.broken && family != Family::DG && family != Family::DG_points;
  if (shared && !mesh.conforming())
    detail::invalid_argument("FunctionSpace: a conforming " + name +
                             " space on a mesh with hanging facets is not supported yet (use a DG family or the "
                             "broken option)");
  make_elements();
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
  if (!slot) {
    try {
      slot = detail::classify(element.dof_transformation(dim, index, orientation));
    } catch (const std::invalid_argument& error) {
      detail::rethrow("cell " + std::to_string(cell) + ", " + detail::entity_name(dim, Dim) + " " +
                          std::to_string(index) + ": the orders of the shared entity do not match (anisotropic orders " +
                          "must agree on shared faces): ",
                      error);
    }
    if (slot->kind == detail::EntityTransform<T>::Kind::dense) detail::add_closure(element, dim, index, orientation, *slot);
  }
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
        const ElementKey& mine = element.trace(d, i).element;
        if (!same_trace(element_of(first.cell).trace(d, first.entity).element, mine))
          fail(std::string("different traces (") + detail::name(mine.family) + " on the " + detail::name(mine.shape) +
               " with other points or orders: use the same points on every shape, and orders per direction that "
               "agree on the shared entities)");
      }
    }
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
  for (Index c = 0; c < num_cells; ++c) {
    const FiniteElement<T, Dim>& element = element_of(c);
    Index* dofs = cell_dofs_.data() + cell_offsets_[static_cast<std::size_t>(c)];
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
        for (int a = 0; a < owned.size(); ++a)
          dofs[owned[permuted ? t->permutation[static_cast<std::size_t>(a)] : a]] = first + a;
      }
    }
    FE_ASSERT(std::find(dofs, dofs + element.size(), Index(-1)) == dofs + element.size());
  }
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
      for (int local : element_of(side.cell).trace(facet_dim, side.entity).dofs) result.push_back(dofs[local]);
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
    // A sub-entity recombined by a dense block has the DOFs of the mesh entity: its points move to the orientation of
    // the mesh entity. The permutations are in cell_dofs.
    for_each_transform(
        c, [](int) {},
        [&](int d, int i, int orientation, Indices owned, const detail::EntityTransform<T>&) {
          const detail::Reorientation<T, Dim> r = detail::reorientation<T, Dim>(element.shape(), d, i, orientation);
          for (const int a : owned) {
            const Eigen::Matrix<T, Dim, 1> moved = r.point_map * xi.col(a) + r.shift;
            xi.col(a) = moved;
          }
        });
    x.resize(SpaceDim, xi.cols());
    mesh.map(c, xi, x);
    const Index* dofs = cell_dofs_.data() + cell_offsets_[static_cast<std::size_t>(c)];
    for (Eigen::Index i = 0; i < x.cols(); ++i) result.col(dofs[i]) = x.col(i);
  }
  return result;
}

}  // namespace fe
