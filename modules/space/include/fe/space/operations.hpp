#pragma once
/// \file
/// Operations on the functions of a space: interpolation of a function given at physical points, values of a discrete
/// function at the nodes of the mesh, and the exact matrices of the derivatives and of the traces between spaces.
///
/// The vectors are Eigen::Ref behind detail::NonDeduced: T and the dimensions come from the space, so a plain
/// fe::Vector<T> (or a segment of one) can be passed.

#include <memory>
#include <vector>

#include <Eigen/SparseCore>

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

namespace detail {
/// interpolate_boundary for an H(div) space whose function g(x, values) gives the scalar flux g = sigma . n, 1 x m
/// values, n being the unit normal pointing out of the domain (on a surface, the conormal pointing out of the surface).
/// The DOFs are those of sigma = g n, n computed on the cells of the mesh at the points that the DOFs read, so they
/// hold g. Internal: used by constrain_trace of module 4. Throws std::invalid_argument, naming `function`, if u does not
/// have num_dofs() entries or if a selected facet is inside the mesh (the direction of n is not defined there), before
/// writing anything.
template <class T, int Dim, int SpaceDim, class F>
void interpolate_boundary_flux(const char* function, const FunctionSpace<T, Dim, SpaceDim>& space, F&& g,
                               NonDeduced<Eigen::Ref<Vector<T>>> u, const std::vector<int>& colors);
}  // namespace detail

/// Values of the discrete function sum_j u_j psi_j at the nodes of the mesh (vertices and high-order nodes, numbered
/// as in the mesh): value_size() x num_nodes(), for visualisation with write_mesh. At a node shared by several cells,
/// the mean of the values of the cells: exact where the function is continuous, an average of the jumps of the normal
/// or tangential components (H(div), H(curl)) and of DG functions. Zero at a node of no cell. Throws
/// std::invalid_argument if u does not have num_dofs() entries.
template <class T, int Dim, int SpaceDim>
Matrix<T> node_values(const FunctionSpace<T, Dim, SpaceDim>& space,
                      detail::NonDeduced<Eigen::Ref<const Vector<T>>> u);

/// Matrix of a derivative between two spaces on the same mesh: D, to.num_dofs() x from.num_dofs(), such that
/// d(sum_j a_j psi_j) = sum_i (D a)_i chi_i, psi being the basis of `from` and chi that of `to`. The derivative follows
/// from the families:
/// - H1 -> H(curl), Dim 2 and 3: the gradient (the tangential gradient on surfaces);
/// - H1 -> H(div), Dim 2: (du / dy, -du / dx); on surfaces grad u x n, n the normal of the cell (the loop functions of
///   loop-star decompositions);
/// - H(curl) -> L2 with l2_piola, Dim 2: the scalar curl (n . curl u on surfaces);
/// - H(curl) -> H(div), Dim 3: the curl;
/// - H(div) -> L2 with l2_piola, Dim 2 and 3: the divergence (the surface divergence on surfaces).
/// Exact on curved cells and on surfaces, without quadrature: on each cell it is the matrix of module 1 between the two
/// reference elements, taken in the orientations of the cell (the Jacobians cancel). Row i comes from the first cell
/// that holds DOF i of `to`; the entries below 100 epsilon times the largest entry of their row are dropped. Throws
/// std::invalid_argument if the spaces are not on the same mesh object, for a pair of families not listed (every pair
/// when Dim = 1), if d(from) is not contained in `to` (orders: the message of module 1), for an L2 space without
/// l2_piola, and for a broken `from` with a `to` whose DOFs are shared (neither broken nor L2).
template <class T, int Dim, int SpaceDim>
Eigen::SparseMatrix<T> derivative_matrix(const FunctionSpace<T, Dim, SpaceDim>& from,
                                         const FunctionSpace<T, Dim, SpaceDim>& to);

/// Matrix of a trace: R, trace.num_dofs() x space.num_dofs(), such that the trace of sum_j a_j psi_j on the cells of
/// `derived` is sum_i (R a)_i chi_i, psi being the basis of `space` and chi that of `trace`, a space on derived.mesh
/// (the same object). `derived` comes from boundary(mesh) or entities<EDim>(mesh), mesh = space.mesh(): cell c lies on
/// a sub-entity of cell link.cell[c], whose side gives the trace (the trace of a broken or DG space on an interior
/// facet is that of link.cell[c]). The trace follows from the families:
/// - the values: H1, or L2 without l2_piola, into H1 or L2 without l2_piola; any EDim < Dim;
/// - the normal component: H(div) into L2 with l2_piola, EDim = Dim - 1: v . m, m the unit normal of the facet that
///   points out of cell link.cell[c] (on surfaces the conormal, in the tangent plane of that cell);
/// - the tangential components: H(curl) into H(curl), Dim 3 and EDim = 2: u - (u . n) n, n the normal of the face;
/// - the tangential component: H(curl) into L2 with l2_piola, EDim = 1: u . t, t the unit tangent of cell c in its own
///   orientation (on boundary(), the cell link.cell[c] on the left of t: t = n x m on surfaces).
/// Exact on curved cells and on surfaces, without quadrature: on each cell, the DOFs of the trace element applied to
/// the trace of the reference basis, taken in the orientations of the cells. Row i comes from the first cell of
/// `derived` that holds DOF i of `trace`; the entries below 100 epsilon times the largest entry of their row are
/// dropped. Throws std::invalid_argument if `trace` is not on derived.mesh, if a cell of `derived` does not lie on a
/// sub-entity of its source cell (source_map), for a pair of families not listed, for an L2 space with the wrong map,
/// if the trace is not contained in `trace` (orders), and for a broken or DG `space` with a `trace` whose DOFs are
/// shared (neither broken nor L2).
template <class T, int Dim, int EDim, int SpaceDim>
Eigen::SparseMatrix<T> trace_matrix(const FunctionSpace<T, Dim, SpaceDim>& space,
                                    const FunctionSpace<T, EDim, SpaceDim>& trace,
                                    const DerivedMesh<T, EDim, SpaceDim>& derived);

}  // namespace fe

/// Calls MACRO(T, Dim, EDim, SpaceDim) for each precompiled trace_matrix: T = float and double, EDim >= 1.
#define FE_FOR_EACH_TRACE(MACRO) FE_FOR_EACH_TRACE_OF(MACRO, float) FE_FOR_EACH_TRACE_OF(MACRO, double)
/// Calls MACRO(T, Dim, EDim, SpaceDim) for each precompiled trace_matrix of scalar type T.
#define FE_FOR_EACH_TRACE_OF(MACRO, T) MACRO(T, 2, 1, 2) MACRO(T, 2, 1, 3) MACRO(T, 3, 1, 3) MACRO(T, 3, 2, 3)

#include "fe/space/detail/operations_impl.hpp"

#if FE_EXTERN_TEMPLATES
namespace fe {
namespace detail {
#define FE_DECLARE_INTERPOLATION(T, Dim, SpaceDim) extern template class Interpolation<T, Dim, SpaceDim>;
FE_FOR_EACH_SPACE(FE_DECLARE_INTERPOLATION)
#undef FE_DECLARE_INTERPOLATION
}  // namespace detail
#define FE_DECLARE_DERIVATIVE_MATRIX(T, Dim, SpaceDim)                                              \
  extern template Eigen::SparseMatrix<T> derivative_matrix<T, Dim, SpaceDim>(                       \
      const FunctionSpace<T, Dim, SpaceDim>&, const FunctionSpace<T, Dim, SpaceDim>&);
FE_FOR_EACH_SPACE(FE_DECLARE_DERIVATIVE_MATRIX)
#undef FE_DECLARE_DERIVATIVE_MATRIX
#define FE_DECLARE_TRACE_MATRIX(T, Dim, EDim, SpaceDim)                                             \
  extern template Eigen::SparseMatrix<T> trace_matrix<T, Dim, EDim, SpaceDim>(                      \
      const FunctionSpace<T, Dim, SpaceDim>&, const FunctionSpace<T, EDim, SpaceDim>&,              \
      const DerivedMesh<T, EDim, SpaceDim>&);
FE_FOR_EACH_TRACE(FE_DECLARE_TRACE_MATRIX)
#undef FE_DECLARE_TRACE_MATRIX
}  // namespace fe
#endif
