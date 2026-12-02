#pragma once
/// \file
/// Operations on the functions of a space: interpolation of a function given at physical points, and values of a
/// discrete function at the nodes of the mesh.
///
/// The vectors are Eigen::Ref behind detail::NonDeduced: T and the dimensions come from the space, so a plain
/// fe::Vector<T> (or a segment of one) can be passed.

#include <memory>
#include <vector>

#include "fe/mesh/operations.hpp"
#include "fe/space/cell_values.hpp"
#include "fe/space/function_space.hpp"

namespace fe {
namespace detail {

/// Reference to a callable f(x, values) (internal): x holds physical points (SpaceDim x m) and values receives their
/// values (value_size x m). It does not copy the callable, which must outlive it; it lets the interpolation be
/// precompiled.
template <class T, int SpaceDim>
class PointFunction {
 public:
  template <class F>
  explicit PointFunction(F& f) noexcept
      : object_(std::addressof(f)), call_([](void* object, PointsIn<T, SpaceDim> x, MatrixOut<T> values) {
          (*static_cast<F*>(object))(x, values);
        }) {}
  void operator()(PointsIn<T, SpaceDim> x, MatrixOut<T> values) const { call_(object_, x, values); }

 private:
  void* object_;
  void (*call_)(void*, PointsIn<T, SpaceDim>, MatrixOut<T>);
};

template <class T, int Dim, int SpaceDim>
class Interpolation;

}  // namespace detail

/// DOFs of a function: u_j = l_j(f) for every DOF j of the space, l_j being the DOF of module 1 that the trace element
/// of the mesh entity of j defines in the entity's reference orientation (a point value, or a moment of the function,
/// of its normal or of its tangential components), applied to f pulled back to the reference cell by the map of the
/// space. The result reproduces every function of the space, and a DOF shared by several cells reads the same values
/// of f in each of them, so it does not depend on the order of the cells. H(div) spaces on a surface: where the
/// surface folds at an edge, its two cells have different conormals m_a and m_b, so each measures a different flux of
/// f; the DOFs of an edge are the mean of its two cells, the flux of f through (m_a - m_b) / 2, in which the component
/// of f along the mean normal of the cells cancels.
///
/// f(x, values) receives physical points x (PointsIn<T, SpaceDim>, SpaceDim x m) and writes their values into values
/// (MatrixOut<T>, value_size() x m, every entry): f is called once per cell, with the interpolation points of the
/// element mapped by the cell. Throws std::invalid_argument if u does not have num_dofs() entries.
template <class T, int Dim, int SpaceDim, class F>
void interpolate(const FunctionSpace<T, Dim, SpaceDim>& space, F&& f, detail::NonDeduced<Eigen::Ref<Vector<T>>> u);
/// Allocating version: num_dofs() entries.
template <class T, int Dim, int SpaceDim, class F>
Vector<T> interpolate(const FunctionSpace<T, Dim, SpaceDim>& space, F&& f);

/// The entries boundary_dofs(colors) of interpolate(space, f), written into u; the other entries of u are left
/// unchanged. The DOFs of a trace read only the trace, so f is evaluated only at points of the selected facets and may
/// be defined there only (boundary data). Nothing for DG and DG_points, which have no trace. Throws
/// std::invalid_argument if u does not have num_dofs() entries.
template <class T, int Dim, int SpaceDim, class F>
void interpolate_boundary(const FunctionSpace<T, Dim, SpaceDim>& space, F&& f,
                          detail::NonDeduced<Eigen::Ref<Vector<T>>> u, const std::vector<int>& colors = {});

/// Values of the discrete function sum_j u_j psi_j at the nodes of the mesh (vertices and high-order nodes, numbered
/// as in the mesh): value_size() x num_nodes(), for visualisation with write_mesh. At a node shared by several cells,
/// the mean of the values of the cells: exact where the function is continuous, an average of the jumps of the normal
/// or tangential components (H(div), H(curl)) and of DG functions. Zero at a node of no cell. Throws
/// std::invalid_argument if u does not have num_dofs() entries.
template <class T, int Dim, int SpaceDim>
Matrix<T> node_values(const FunctionSpace<T, Dim, SpaceDim>& space,
                      detail::NonDeduced<Eigen::Ref<const Vector<T>>> u);

}  // namespace fe

#include "fe/space/detail/operations_impl.hpp"

#if FE_EXTERN_TEMPLATES
namespace fe {
namespace detail {
#define FE_DECLARE_INTERPOLATION(T, Dim, SpaceDim) extern template class Interpolation<T, Dim, SpaceDim>;
FE_FOR_EACH_SPACE(FE_DECLARE_INTERPOLATION)
#undef FE_DECLARE_INTERPOLATION
}  // namespace detail
}  // namespace fe
#endif
