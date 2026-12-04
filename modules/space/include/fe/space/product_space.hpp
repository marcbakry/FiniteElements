#pragma once
/// \file
/// Products of function spaces on one mesh: several fields, each a space of this module with a number of copies,
/// numbered as one system (a vector Lagrange field, Taylor-Hood, a mixed formulation); the values of every field on a
/// cell; the interpolation and the visualisation of one field.

#include <type_traits>
#include <utility>
#include <vector>

#include "fe/space/cell_values.hpp"
#include "fe/space/function_space.hpp"
#include "fe/space/operations.hpp"

namespace fe {

/// Numbering of the DOFs inside a field with several copies. The fields themselves are always numbered one after the
/// other, field 0 first, whatever the numbering.
enum class Numbering {
  /// Copy c of DOF j of the space of a field at offset + c n + j, n being the number of DOFs of the space: all the x
  /// components, then all the y components. The default.
  by_component,
  /// Copy c of DOF j at offset + k j + c, for k copies: the k components of a DOF together, the layout that a block
  /// size k describes in PETSc.
  by_node,
};

/// Every copy of a field, for the functions that take a copy (module 4).
constexpr int all_copies = -1;

template <class T, int Dim, int SpaceDim = Dim>
class ProductValues;

/// One field of a product: a space of this module and its number of copies. A vector Lagrange field is a scalar space
/// with SpaceDim copies; an H(div) or H(curl) field is one copy, its functions being vectors already. The product keeps
/// the address of the space, which must outlive it.
template <class T, int Dim, int SpaceDim = Dim>
struct Field {
  const FunctionSpace<T, Dim, SpaceDim>* space = nullptr;
  int copies = 1;
};

/// Several fields on one mesh, numbered as one system of num_dofs() unknowns: the fields one after the other, and
/// inside a field with several copies the numbering chosen at construction. The product refers to the spaces of its
/// fields and copies nothing: the spaces (and their mesh) must outlive it. Immutable after construction, its functions
/// are const and thread-safe. It can be moved, not copied.
///
/// Example: a mesh whose P1 space has 4 DOFs, and the product of a P1 velocity with 2 copies and a P0 pressure with 2
/// DOFs. By component, u_x of DOF j is at j, u_y of DOF j at 4 + j, and the pressure at 8 and 9. By node, u_x of DOF j
/// is at 2 j, u_y of DOF j at 2 j + 1, and the pressure still at 8 and 9.
template <class T, int Dim, int SpaceDim = Dim>
class ProductSpace {
 public:
  /// Throws std::invalid_argument for an empty list, a null space, a number of copies below 1, and spaces on different
  /// meshes (different mesh objects, compared by address).
  explicit ProductSpace(const std::vector<Field<T, Dim, SpaceDim>>& fields,
                        Numbering numbering = Numbering::by_component);
  ProductSpace(ProductSpace&&) noexcept = default;
  ProductSpace(const ProductSpace&) = delete;

  // --- description ---

  /// The mesh of every space.
  const Mesh<T, Dim, SpaceDim>& mesh() const noexcept { return fields_.front().space->mesh(); }
  Numbering numbering() const noexcept { return numbering_; }
  int num_fields() const noexcept { return static_cast<int>(fields_.size()); }
  /// The space of a field. Throws std::invalid_argument if the field is out of range (as every function below that
  /// takes a field).
  const FunctionSpace<T, Dim, SpaceDim>& space(int field) const;
  /// The number of copies of a field.
  int copies(int field) const;

  // --- numbering ---

  /// Number of DOFs of the whole product: the sum over the fields of copies(f) * space(f).num_dofs().
  Index num_dofs() const noexcept { return offsets_.back(); }
  /// First DOF of a field: the field holds the DOFs offset(f) to offset(f) + size(f) - 1.
  Index offset(int field) const;
  /// Number of DOFs of a field: copies(f) * space(f).num_dofs().
  Index size(int field) const;
  /// The DOF of the product that is DOF j of the space of a field, in copy `copy`: offset + copy n + j by component,
  /// offset + copies j + copy by node. Throws std::invalid_argument if the field, the copy (0 to copies - 1) or j (0
  /// to space(field).num_dofs() - 1) is out of range.
  Index dof(int field, int copy, Index j) const;

  /// View of one copy of a field inside a vector u of num_dofs() entries, without copying: entry j of the view is the
  /// entry dof(field, copy, j) of u. u is a contiguous column vector of any scalar, real or complex: an fe::Vector, or
  /// a segment, an Eigen::Map or an Eigen::Ref of one (a segment of a larger system, for a product placed in it). The
  /// view is an Eigen::Map with an inner stride, 1 by component (a contiguous segment of u) and copies(field) by node;
  /// it is writable when u is, and valid while the data of u stay where they are. Throws std::invalid_argument if u
  /// does not have num_dofs() entries, or if the field or the copy is out of range.
  template <class VectorType>
  auto component(VectorType&& u, int field, int copy) const;

 private:
  void check_field(int field, const char* function) const;
  void check_copy(int field, int copy, const char* function) const;
  /// dof() without the checks.
  Index position(int field, int copy, Index j) const noexcept {
    const std::size_t f = static_cast<std::size_t>(field);
    return numbering_ == Numbering::by_component ? offsets_[f] + copy * counts_[f] + j
                                                 : offsets_[f] + fields_[f].copies * j + copy;
  }

  template <class, int, int>
  friend class ProductValues;

  std::vector<Field<T, Dim, SpaceDim>> fields_;
  /// First DOF of each field, and num_dofs() last.
  std::vector<Index> offsets_;
  /// DOFs of the space of each field.
  std::vector<Index> counts_;
  Numbering numbering_;
};

/// The values of every field of a product on a cell or on a facet of a cell: one CellValues per distinct space, shared
/// by the copies of a field and by the fields that have the same space. The local rows of a cell are always in the same
/// order, whatever the numbering: field after field, copy after copy, and inside a copy the rows of field(f). Only
/// dofs() depends on the numbering. A kernel addresses the block of copy c of field f with row(f, c) and
/// field(f).size(), on any cell, the cells along hanging facets included (where the size of a field can change from
/// cell to cell).
///
/// A work object, one per thread, like CellValues. The product must outlive it and stay where it is (not moved).
template <class T, int Dim, int SpaceDim>
class ProductValues {
 public:
  explicit ProductValues(const ProductSpace<T, Dim, SpaceDim>& product);
  /// A ProductValues keeps the address of its product: a temporary product is refused.
  explicit ProductValues(ProductSpace<T, Dim, SpaceDim>&&) = delete;
  ProductValues(ProductValues&&) noexcept = default;
  ProductValues(const ProductValues&) = delete;

  // --- placing the points: the placements of CellValues, applied to the values of every space ---

  void reinit(Index cell, const QuadratureRule<T, Dim>& rule);
  void reinit(Index cell, PointsIn<T, Dim> xi);
  void reinit(Index cell, int facet, const QuadratureRule<T, Dim - 1>& rule);
  void reinit(Index cell, int facet, PointsIn<T, Dim - 1> eta);
  /// The cell across facet `facet` of `cell`, as CellValues::reinit_across: cell() and dofs() are then those of the
  /// cell across.
  void reinit_across(Index cell, int facet, const QuadratureRule<T, Dim - 1>& rule);
  void reinit_across(Index cell, int facet, PointsIn<T, Dim - 1> eta);

  // --- what reinit fixed ---

  const ProductSpace<T, Dim, SpaceDim>& product() const noexcept { return *product_; }
  /// The cell whose values are computed (the cell across after reinit_across), -1 before the first reinit.
  Index cell() const noexcept { return values_.front().cell(); }
  /// The values of the space of a field: the same object for every copy of the field, and for two fields with the same
  /// space. Throws std::invalid_argument if the field is out of range.
  const CellValues<T, Dim, SpaceDim>& field(int field) const;
  /// First local row of copy `copy` of a field: its rows are row(f, c) to row(f, c) + field(f).size() - 1. Throws
  /// std::invalid_argument if the field or the copy is out of range.
  int row(int field, int copy = 0) const;
  /// Number of local rows: the sum over the fields of copies(f) * field(f).size().
  int size() const noexcept { return static_cast<int>(dofs_.size()); }
  /// The DOFs of the product of the local rows, in its numbering: row row(f, c) + i is the DOF
  /// product().dof(f, c, field(f).dofs()[i]).
  Span<Index> dofs() const noexcept { return Span<Index>(dofs_.data(), static_cast<Index>(dofs_.size())); }

 private:
  /// The rows and the DOFs, after a reinit of every CellValues.
  void update();

  const ProductSpace<T, Dim, SpaceDim>* product_;
  /// One per distinct space, in the order of the first field that has it.
  std::vector<CellValues<T, Dim, SpaceDim>> values_;
  /// The values of each field: its index in values_.
  std::vector<int> value_of_;
  /// First local row of copy 0 of each field.
  std::vector<int> rows_;
  std::vector<Index> dofs_;
};

// --- interpolation and visualisation of one field ---

/// interpolate (operations.hpp) into one field of a product: f(x, values) receives physical points (SpaceDim x m) and
/// writes copies(field) * value_size rows, value_size being that of the space of the field: rows c value_size to
/// (c + 1) value_size - 1 are copy c. For a vector Lagrange field these are its SpaceDim components; for an H(div) or
/// H(curl) field of one copy, its SpaceDim components. The DOFs of the field in u are set, the other entries of u are
/// left unchanged. Each copy is interpolated by the interpolation of module 3, so f is called once per copy at each
/// set of points. Throws std::invalid_argument if the field is out of range or if u does not have num_dofs() entries.
template <class T, int Dim, int SpaceDim, class F>
void interpolate(const ProductSpace<T, Dim, SpaceDim>& product, int field, F&& f,
                 detail::NonDeduced<Eigen::Ref<Vector<T>>> u);

/// interpolate_boundary (operations.hpp) into one field of a product, on the facets of the given colours (every
/// boundary facet if `colors` is empty): f as for interpolate. Only the DOFs space(field).boundary_dofs(colors) of each
/// copy are set; every other entry of u is left unchanged. Throws as interpolate.
template <class T, int Dim, int SpaceDim, class F>
void interpolate_boundary(const ProductSpace<T, Dim, SpaceDim>& product, int field, F&& f,
                          detail::NonDeduced<Eigen::Ref<Vector<T>>> u, const std::vector<int>& colors = {});

/// node_values (operations.hpp) of one field of a product: copies(field) * value_size rows, copy after copy, one column
/// per node of the mesh. For a vector Lagrange field this is a vector field that write_mesh writes as such. Module 3 is
/// real: write a complex solution as two fields, from u.real() and u.imag(). Throws as interpolate.
template <class T, int Dim, int SpaceDim>
Matrix<T> node_values(const ProductSpace<T, Dim, SpaceDim>& product, int field,
                      detail::NonDeduced<Eigen::Ref<const Vector<T>>> u);

}  // namespace fe

#include "fe/space/detail/product_space_impl.hpp"

#if FE_EXTERN_TEMPLATES
namespace fe {
#define FE_DECLARE_PRODUCT(T, Dim, SpaceDim)                                                                    \
  extern template class ProductSpace<T, Dim, SpaceDim>;                                                        \
  extern template class ProductValues<T, Dim, SpaceDim>;                                                       \
  extern template Matrix<T> node_values<T, Dim, SpaceDim>(const ProductSpace<T, Dim, SpaceDim>&, int,         \
                                                          detail::NonDeduced<Eigen::Ref<const Vector<T>>>);
FE_FOR_EACH_SPACE(FE_DECLARE_PRODUCT)
#undef FE_DECLARE_PRODUCT
}  // namespace fe
#endif
