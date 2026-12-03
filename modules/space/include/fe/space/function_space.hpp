#pragma once
/// \file
/// Function spaces on meshes: one family of finite elements on a mesh, and the global numbering of its degrees of
/// freedom (DOFs).

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "fe/elements/family.hpp"
#include "fe/elements/finite_element.hpp"
#include "fe/mesh/mesh.hpp"
#include "fe/space/detail/basis_tables.hpp"

/// Calls MACRO(T, Dim, SpaceDim) for each precompiled space: T = float and double, 1 <= Dim <= SpaceDim <= 3.
#define FE_FOR_EACH_SPACE(MACRO) FE_FOR_EACH_SPACE_OF(MACRO, float) FE_FOR_EACH_SPACE_OF(MACRO, double)
/// Calls MACRO(T, Dim, SpaceDim) for each precompiled space of scalar type T.
#define FE_FOR_EACH_SPACE_OF(MACRO, T) \
  MACRO(T, 1, 1) MACRO(T, 1, 2) MACRO(T, 2, 2) MACRO(T, 1, 3) MACRO(T, 2, 3) MACRO(T, 3, 3)

namespace fe {

/// Options of a space. Everything that is not here is decided by the family, the orders and the mesh.
struct SpaceOptions {
  /// Points and polynomial space of the elements (module 1). `nodes` applies to the shapes that have that point
  /// family: the points of the tensor shapes (Gauss-Lobatto, Gauss, Padua) become the standard points on triangles and
  /// tetrahedra. `space` applies to DG and DG_points on quadrangles and hexahedra.
  ElementOptions element;
  /// Conversion mode, for meshes of triangles and quadrangles (Dim = 2, in the plane or on a surface) whose shapes use
  /// different points. Empty (default): fixed mode, every cell must give each shared sub-entity the same trace element
  /// (same points), checked once at construction. A point family: the DOFs of the shared edges are those of the trace
  /// element in that family (values at its points), and each cell whose edge points differ is converted: its rows
  /// recombine the functions of its element so that the global functions are continuous. A cell whose points already
  /// agree is not converted, so a mesh that mixes nothing costs what fixed mode costs. Ignored where no DOF is shared
  /// (DG_points, broken).
  std::optional<NodeFamily> conversion;
  /// Every DOF belongs to its cell: the discontinuous version of any family, numbered cell after cell.
  bool broken = false;
  /// DG and DG_points only: u = u_ref / det J (u_ref on the reference cell), the divergence space of an H(div) space.
  bool l2_piola = false;
};

/// Contiguous global numbers of the DOFs owned by one mesh entity.
struct DofRange {
  Index first = 0;
  int size = 0;
};

namespace detail {

/// How the basis functions that an element gives to one of its sub-entities are recombined for one orientation of
/// the sub-entity in the mesh. T is FiniteElement::dof_transformation, or on a converted edge (conversion mode) the
/// matrix that makes the functions dual to the DOFs of the edge in the target points: function a of the recombined set
/// (row a of T times the functions owned by the sub-entity) is the global DOF a of the mesh entity.
template <class T>
struct EntityTransform {
  enum class Kind : std::uint8_t {
    identity,            ///< T = I
    permutation,         ///< T(a, permutation[a]) = 1: folded into the cell DOFs, nothing to apply to the values
    signed_permutation,  ///< T(a, permutation[a]) = signs[a] = +-1: permutation folded, signs applied to the values
    dense                ///< any other matrix: applied to the values
  };
  Kind kind = Kind::identity;
  std::vector<int> permutation;     ///< (signed) permutations
  std::vector<signed char> signs;   ///< signed permutations
  const Matrix<T>* matrix = nullptr;  ///< T, kept alive by the element or by `storage`
  /// T when the space computes it (converted edges).
  std::shared_ptr<const Matrix<T>> storage;
  /// Converted edges: where the DOFs of the edge read (the points of the target trace element on the edge, in the
  /// cell's own orientation of the edge, before the Reorientation), Dim x owned in the order of the owned functions; each
  /// DOF reads its own weights (its row of the interpolation matrix) there. Empty for the other sub-entities.
  Matrix<T> points;
  /// Closure correction, dense transforms only. T recombines the functions owned by the sub-entity; where the DOFs of
  /// the sub-entity in the orientation of the mesh are not combinations of its reference DOFs (points or directions
  /// that the symmetries of the sub-entity do not preserve: serendipity p >= 5 and Padua points on quadrangle faces,
  /// N2_points k >= 2 on triangle faces), they do not vanish on the other functions of its closure either. Before T,
  /// row closed[r] of the cell becomes row closed[r] - sum_b closure(r, b) row owned[b], which makes them vanish.
  /// Empty where no correction is needed.
  std::vector<int> closed;
  Matrix<T> closure;  ///< closed.size() x (functions owned by the sub-entity)
};

/// Transforms of the sub-entities of one element: [entity_dim][index][orientation], for 0 < entity_dim < Dim and the
/// orientations met in the mesh (the others stay empty).
template <class T, int Dim>
using ElementTransforms = std::array<std::vector<std::vector<std::optional<EntityTransform<T>>>>, Dim + 1>;

/// The rows of a cell with sub-entities on a hanging facet: row r is the global function dofs[r] on the cell, that is
/// function own[r] of the element after the transforms of the cell (none if -1), plus the sum over k from offsets[r] to
/// offsets[r + 1] - 1 of weights[k] times function functions[k] (a function of a hanging sub-entity).
template <class T>
struct CellConstraint {
  std::vector<Index> dofs;
  std::vector<int> own;
  std::vector<int> offsets;
  std::vector<int> functions;
  std::vector<T> weights;
};

/// Facet `facet` of cell `cell`, on the fine side of a hanging facet; cell -1 if none.
struct FineFacet {
  Index cell = -1;
  int facet = -1;
};

}  // namespace detail

template <class T, int Dim, int SpaceDim>
class CellValues;

namespace detail {
template <class T, int Dim, int SpaceDim>
class Interpolation;
struct SpaceAccess;
}  // namespace detail

/// One family of finite elements on a mesh (one element per shape of the mesh), with the global numbering of the
/// DOFs. Global DOFs are numbered by entity dimension: the DOFs of the vertices, then of the edges, of the faces, and
/// of the cells; each mesh entity owns a contiguous range, in the order of its trace element in the entity's
/// reference orientation (increasing node numbers). A broken space numbers its DOFs cell after cell.
///
/// The space keeps the address of its mesh: the mesh must outlive it and keep its connectivity (its nodes may move).
/// A space is immutable after construction; its functions are const and thread-safe. It can be moved, not copied.
template <class T, int Dim, int SpaceDim = Dim>
class FunctionSpace {
  static_assert(1 <= Dim && Dim <= SpaceDim && SpaceDim <= 3, "FunctionSpace: need 1 <= Dim <= SpaceDim <= 3");

 public:
  // --- construction ---

  /// Builds the elements (one per shape of the mesh) and numbers the DOFs. Throws std::invalid_argument if the family
  /// does not exist on a shape of the mesh or in this dimension, if two cells give a shared sub-entity different traces
  /// (different points, or anisotropic orders that disagree), for H(div) at a junction (a facet shared by more than
  /// two cells) or on a surface whose cells are not consistently oriented (see Mesh::orient), for `l2_piola` with a
  /// family other than DG and DG_points, for the conversion mode with cells of dimension 1 or 3, with a family without
  /// points (RT, BDM, N1, N2, DG), or with a point family that the family does not have on quadrangles (gauss for
  /// Lagrange, gauss_lobatto for RT_points, ...), and on a mesh with hanging facets for a fine facet whose trace element
  /// differs from that of its coarse facet (anisotropic orders whose axes the facets exchange) and for a hanging facet
  /// at a junction of surface cells. On a mesh with hanging facets, the DOFs of the hanging entities (the vertices, edges
  /// and faces of the fine sides that lie inside a coarse facet or edge) are not numbered, and the rows of the cells
  /// that touch them are the coarse global functions (see cell_dofs): the space is conforming.
  FunctionSpace(const Mesh<T, Dim, SpaceDim>& mesh, Family family, Orders orders, const SpaceOptions& options = {});
  /// A space keeps the address of its mesh: a temporary mesh is refused.
  FunctionSpace(Mesh<T, Dim, SpaceDim>&&, Family, Orders, const SpaceOptions& = {}) = delete;
  FunctionSpace(FunctionSpace&&) noexcept = default;
  FunctionSpace(const FunctionSpace&) = delete;

  // --- description ---

  const Mesh<T, Dim, SpaceDim>& mesh() const noexcept { return *mesh_; }
  Family family() const noexcept { return family_; }
  const Orders& orders() const noexcept { return orders_; }
  const SpaceOptions& options() const noexcept { return options_; }
  /// Map of the space: that of the family, or l2_piola (options().l2_piola).
  MapType map_type() const noexcept;
  /// 1 (scalar families) or SpaceDim (H(div), H(curl)): components of the physical values.
  int value_size() const noexcept { return detail::is_scalar(family_) ? 1 : SpaceDim; }
  /// Element of module 1 used on a cell (shared by every cell of its shape). Serendipity is Lagrange outside
  /// quadrangles and hexahedra.
  const FiniteElement<T, Dim>& element(Index cell) const;

  // --- numbering ---

  Index num_dofs() const noexcept { return num_dofs_; }
  /// Global DOFs of the basis functions that are non-zero on the cell. On most cells, one per function of the element,
  /// in its order, the orientations of the shared sub-entities already applied. On a cell with a vertex, an edge or a
  /// face on a hanging facet (other than the vertices and edges of the coarse facet): its own DOFs first, in the order
  /// of the element's functions with those of the hanging entities left out, then the DOFs of the coarse functions that
  /// reach the cell through them, increasing. Their number can differ from that of the element's functions.
  Span<Index> cell_dofs(Index cell) const;
  /// DOFs owned by mesh entity (dim, e) of the topology (dim = Dim: the interior of cell e), in the order of the trace
  /// element in the entity's reference orientation. Broken spaces: empty for dim < Dim, the DOFs of cell e for
  /// dim = Dim. The hanging entities own no DOF: their range is empty.
  DofRange entity_dofs(int dim, Index e) const;

  // --- selections ---

  /// DOFs whose trace is not zero on the facets of the given colours (mesh().colors(Dim - 1); for Dim = 1 the colours
  /// of the vertex nodes), boundary or interior facets; every boundary facet when `colors` is empty. Sorted, each
  /// once. For H1 this includes the DOFs of the vertices and edges of the facets, for H(div) the normal DOFs, for
  /// H(curl) the tangential DOFs; empty for DG and DG_points (no trace). Broken spaces: the DOFs of every cell on the
  /// facets.
  std::vector<Index> boundary_dofs(const std::vector<int>& colors = {}) const;
  /// Physical localisation of every DOF, SpaceDim x num_dofs(): the image by its cell of the point of the DOF (point
  /// DOFs: Lagrange, Serendipity and the `_points` families) or of the centroid of its sub-entity (integral DOFs).
  /// The DOFs of a shared entity are where its trace element puts them in the entity's reference orientation (in
  /// conversion mode, the trace element of the shared edges is in the target points), so every cell gives the same
  /// point. Computed at each call.
  PointMatrix<T, SpaceDim> dof_points() const;

 private:
  // CellValues reads the elements, the transforms of the cells and the tables; the interpolation reads the transforms
  // and the selected facets; the derivative and trace matrices read the transforms (detail::SpaceAccess).
  template <class, int, int>
  friend class CellValues;
  template <class, int, int>
  friend class detail::Interpolation;
  friend struct detail::SpaceAccess;

  const FiniteElement<T, Dim>& element_of(Index cell) const {
    return *elements_[static_cast<std::size_t>(mesh_->cell_shape(cell))];
  }
  /// Visits the sub-entities of the cell whose functions are not the global ones up to a permutation (cell_dofs):
  /// negate(row) for each row whose sign changes, dense(dim, index, orientation, owned, transform) for each sub-entity
  /// recombined by a dense block. Visits nothing in a space without signs and blocks.
  template <class Negate, class Dense>
  void for_each_transform(Index cell, Negate&& negate, Dense&& dense) const;
  /// Applies the transforms of a cell to the rows of m, one per function of its element, as CellValues applies them to
  /// its values: the closure corrections (sub-entities of higher dimension first), the signs, the dense blocks.
  void transform_rows(Index cell, Matrix<T>& m) const;
  /// Rows of a cell with sub-entities on a hanging facet, null for the other cells.
  const detail::CellConstraint<T>* constraint(Index cell) const noexcept {
    return constraint_of_.empty() || constraint_of_[static_cast<std::size_t>(cell)] < 0
               ? nullptr
               : &constraints_[static_cast<std::size_t>(constraint_of_[static_cast<std::size_t>(cell)])];
  }
  /// Replaces m, one row per function of the element of the cell after transform_rows, by the rows of the global
  /// functions of the cell, one per cell_dofs(cell). Changes nothing on a cell without constraint.
  void constrain_rows(Index cell, Matrix<T>& m) const;
  /// Calls f(function, dof) for each function of the element of the cell that is a global function, after the
  /// transforms (all of them, except those of the hanging sub-entities).
  template <class F>
  void for_each_own(Index cell, F&& f) const;
  /// The entity (dimension, number) that owns a DOF (not in a broken space).
  std::pair<int, Index> dof_entity(Index dof) const;
  /// Facets selected by `colors` as in boundary_dofs.
  std::vector<Index> selected_facets(const std::vector<int>& colors) const;
  void check_cell(Index cell, const char* where) const;
  void make_elements();
  /// Conversion mode: checks the options and fills conversions_.
  void prepare_conversion();
  /// Key of the trace element that the cells share on sub-entity (dim, index) of `element`: its own, or in the target
  /// points on a converted edge.
  const ElementKey& shared_trace(const FiniteElement<T, Dim>& element, int dim, int index) const;
  void check_hdiv_facets() const;
  /// Hanging facets: for each entity of dimension d < Dim on the fine side of a hanging facet and not a sub-entity of
  /// the coarse cell, a fine facet whose closure holds it ([d][entity]; cell -1 for the other entities). Checks the
  /// traces of the fine and coarse facets.
  void find_hanging(std::array<std::vector<detail::FineFacet>, Dim>& hanging) const;
  /// The coarse side of a fine facet: the cell across and its facet.
  CellEntity coarse_side(Index cell, int facet) const;
  /// The transform of sub-entity (dim, index) of a cell in its orientation, null for vertices and cells.
  const detail::EntityTransform<T>* stored_transform(Index cell, int dim, int index) const;
  /// The function of the element of a cell that is DOF a of sub-entity (dim, index) in the orientation of the mesh
  /// entity, after the transforms of the cell, and the sign that the transforms give it.
  std::pair<int, int> entity_function(Index cell, int dim, int index, int a) const;
  /// Physical values of the global functions of a cell at reference points (Dim x n): cell_dofs(cell).size() x
  /// (value_size() n), point after point.
  Matrix<T> global_values(Index cell, PointsIn<T, Dim> xi) const;
  /// The DOFs of hanging entity (dim, e) in the global functions: for each of its DOFs a, the global DOFs and weights
  /// l_a(psi_J), computed on the fine facet `fine` that holds it, from the coarse cell across.
  std::vector<std::vector<std::pair<Index, T>>> entity_constraint(int dim, Index e, const detail::FineFacet& fine) const;
  /// Builds the rows of the cells with sub-entities on a hanging facet (after the numbering of the other entities).
  void constrain_cells(const std::array<std::vector<detail::FineFacet>, Dim>& hanging);
  void number_entities();
  void number_cells();
  const detail::EntityTransform<T>& transform(Index cell, int dim, int index, int orientation);

  const Mesh<T, Dim, SpaceDim>* mesh_;
  Family family_;
  Orders orders_;
  SpaceOptions options_;
  /// Element of each shape of the mesh, indexed by Shape.
  std::array<std::shared_ptr<const FiniteElement<T, Dim>>, detail::num_shapes> elements_;
  std::array<detail::ElementTransforms<T, Dim>, detail::num_shapes> transforms_;
  /// Conversion mode: per shape and edge, the key of the trace element in the target points if the edge is converted
  /// (its points differ from the target ones); empty otherwise, and outside conversion mode.
  std::array<std::vector<std::optional<ElementKey>>, detail::num_shapes> conversions_;
  /// True if some cell uses a signed permutation or a dense block, which CellValues applies to the values.
  bool transformed_ = false;
  /// Bases of the elements at the points of the rules used by CellValues, shared by all of them.
  std::unique_ptr<detail::BasisTables<T, Dim>> tables_ = std::make_unique<detail::BasisTables<T, Dim>>();
  /// First DOF of each entity of dimension d and the end (prefix sums, num_entities(d) + 1 values); empty for the
  /// dimensions that own no DOF, and for d < Dim in a broken space.
  std::array<std::vector<Index>, Dim + 1> entity_offsets_;
  /// First DOF of each dimension.
  std::array<Index, Dim + 1> dimension_first_{};
  /// cell_dofs(c) is cell_dofs_[cell_offsets_[c] .. cell_offsets_[c + 1]).
  std::vector<Index> cell_offsets_;
  std::vector<Index> cell_dofs_;
  Index num_dofs_ = 0;
  /// Meshes with hanging facets: per cell, its rows in constraints_ (-1 if none); empty otherwise. cell_dofs_ keeps -1
  /// for the functions of the hanging sub-entities of these cells.
  std::vector<int> constraint_of_;
  std::vector<detail::CellConstraint<T>> constraints_;
};

}  // namespace fe

#include "fe/space/detail/function_space_impl.hpp"

#if FE_EXTERN_TEMPLATES
namespace fe {
#define FE_DECLARE_SPACE(T, Dim, SpaceDim) extern template class FunctionSpace<T, Dim, SpaceDim>;
FE_FOR_EACH_SPACE(FE_DECLARE_SPACE)
#undef FE_DECLARE_SPACE
}  // namespace fe
#endif
