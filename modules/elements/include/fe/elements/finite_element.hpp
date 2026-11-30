#pragma once
/// \file
/// Part common to all the finite elements on the reference elements.
///
/// Conventions for the degrees of freedom (DOFs):
/// - order: vertices, then edges, then faces, then interior; inside a sub-entity, the order of the trace element on
///   that sub-entity's reference element;
/// - each sub-entity owns the DOFs of its trace element, applied to the trace pulled back to the sub-entity's
///   reference element, so the trace restriction is a selection;
/// - directions are scaled by the measure of the sub-entity (edge vectors, ReferenceElement::facet_normal);
/// - integral DOFs: mean value over the reference sub-entity of the normal or tangential component (or of the field,
///   inside the element) times polynomials orthonormal for that mean value (q_0 = 1);
/// - interpolation_matrix() * bf(interpolation_points()).transpose() is the identity.

#include <memory>
#include <string>

#include "fe/elements/detail/element_data.hpp"
#include "fe/elements/family.hpp"

namespace fe {

/// Light handle on immutable data shared through the element cache: copying an element never copies its tables.
template <class T, int Dim>
class FiniteElement {
 public:
  /// Normalised key of the element.
  const ElementKey& key() const noexcept { return data_->key; }
  Family family() const noexcept { return data_->key.family; }
  Shape shape() const noexcept { return data_->key.shape; }
  const Orders& orders() const noexcept { return data_->key.orders; }
  MapType map_type() const noexcept { return data_->map_type; }
  /// Number of basis functions = number of DOFs.
  int size() const noexcept { return data_->size; }
  /// 1 (scalar) or Dim (vector).
  int value_size() const noexcept { return data_->value_size; }

  // --- degrees of freedom ---

  /// DOFs owned by sub-entity (entity_dim, index), in that sub-entity's order (entity_dim = Dim: interior).
  Indices entity_dofs(int entity_dim, int index) const {
    check_entity(entity_dim, index);
    const std::vector<int>& dofs = data_->entity_dofs[static_cast<std::size_t>(entity_dim)][static_cast<std::size_t>(index)];
    return Indices(dofs.data(), static_cast<int>(dofs.size()));
  }
  /// Localisation: point of each DOF (point versions) or centroid of its sub-entity (integral versions), Dim x size().
  const PointMatrix<T, Dim>& dof_points() const noexcept { return data_->dof_points; }
  /// Trace on sub-entity (entity_dim, index), entity_dim < Dim. Throws std::invalid_argument for the DG families,
  /// which have no trace DOFs, and for the vertices of the vector families.
  const Trace& trace(int entity_dim, int index) const {
    if (entity_dim < 0 || entity_dim >= Dim) detail::invalid_argument("trace: the sub-entity dimension must be below " + std::to_string(Dim));
    check_entity(entity_dim, index);
    const std::vector<Trace>& traces = data_->traces[static_cast<std::size_t>(entity_dim)];
    if (traces.empty())
      detail::invalid_argument(std::string("trace: ") + detail::name(family()) + " has no trace on sub-entities of dimension " +
                               std::to_string(entity_dim));
    return traces[static_cast<std::size_t>(index)];
  }
  /// Tensor-product elements: lexicographic_order()[l] is the DOF of the l-th function in lexicographic order (first
  /// direction fastest; vector elements: component after component). Empty otherwise.
  Indices lexicographic_order() const noexcept {
    return Indices(data_->lexicographic.data(), static_cast<int>(data_->lexicographic.size()));
  }

  // --- interpolation: dofs = interpolation_matrix() * f(interpolation_points()) ---

  /// Points X, Dim x m.
  const PointMatrix<T, Dim>& interpolation_points() const noexcept { return data_->interpolation_points; }
  /// Matrix I, size() x (value_size() * m): the values f(X) are stored point after point.
  const Matrix<T>& interpolation_matrix() const noexcept { return data_->interpolation_matrix; }

  // --- conformity ---

  /// Matrix that recombines the basis functions owned by sub-entity (entity_dim, index) so that their DOFs follow
  /// orientation `orientation` of that sub-entity in the mesh (fe::orientation of module 0). Throws
  /// std::invalid_argument for an orientation that swaps the axes of a face with different orders per direction.
  const Matrix<T>& dof_transformation(int entity_dim, int index, int orientation) const {
    check_entity(entity_dim, index);
    const auto& list = data_->transformations[static_cast<std::size_t>(entity_dim)][static_cast<std::size_t>(index)];
    if (orientation < 0 || orientation >= static_cast<int>(list.size()))
      detail::invalid_argument("dof_transformation: orientation " + std::to_string(orientation) + " is out of range");
    const Matrix<T>& t = list[static_cast<std::size_t>(orientation)];
    if (t.rows() == 0 && !data_->entity_dofs[static_cast<std::size_t>(entity_dim)][static_cast<std::size_t>(index)].empty())
      detail::invalid_argument("dof_transformation: orientation " + std::to_string(orientation) +
                               " swaps the axes of a face with different orders per direction");
    return t;
  }
  /// Mixed meshes, conversion mode: DOFs owned by the sub-entity in point family `target`, from this element's DOFs
  /// on the closure of the sub-entity (columns ordered as trace(entity_dim, index).dofs). Families with points only.
  Matrix<T> dof_conversion(int entity_dim, int index, NodeFamily target) const {
    check_entity(entity_dim, index);
    return detail::master_conversion<Dim>(data_->key, entity_dim, index, target).template cast<T>();
  }

 protected:
  explicit FiniteElement(const ElementKey& key) : data_(detail::element_data<T, Dim>(key)) {}

  void check_entity(int entity_dim, int index) const {
    if (entity_dim < 0 || entity_dim > Dim)
      detail::invalid_argument("the sub-entity dimension must be between 0 and " + std::to_string(Dim));
    const auto& dofs = data_->entity_dofs[static_cast<std::size_t>(entity_dim)];
    if (index < 0 || index >= static_cast<int>(dofs.size()))
      detail::invalid_argument("no sub-entity " + std::to_string(index) + " of dimension " + std::to_string(entity_dim));
  }

  std::shared_ptr<const detail::ElementData<T, Dim>> data_;
};

}  // namespace fe

#if FE_EXTERN_TEMPLATES
namespace fe {
#define FE_DECLARE_FINITE_ELEMENT(T, Dim)                                                                               \
  extern template std::shared_ptr<const detail::ElementData<T, Dim>> detail::element_data<T, Dim>(const ElementKey&); \
  extern template class FiniteElement<T, Dim>;
FE_FOR_EACH_SCALAR_AND_DIM(FE_DECLARE_FINITE_ELEMENT)
#undef FE_DECLARE_FINITE_ELEMENT
}  // namespace fe
#endif
