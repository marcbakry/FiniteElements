#pragma once
/// \file
/// Constraints from a function space (module 4): the trace of a function on facets of the mesh, which gives Dirichlet
/// conditions, conditions on interior walls and flux conditions of mixed formulations, and periodic conditions; the
/// same on one field of a product of spaces, the no-penetration condition of a vector field, and the periodic
/// conditions that turn a vector field with the points.

#include <type_traits>
#include <vector>

#include "fe/constraints/affine_constraints.hpp"
#include "fe/space/function_space.hpp"
#include "fe/space/operations.hpp"
#include "fe/space/product_space.hpp"

namespace fe {

/// Constrains the trace of a function of `space` on the facets of the given colours, on the boundary or inside the
/// mesh (every boundary facet if `colors` is empty): x_{first + j} = u_j for each DOF j of space.boundary_dofs(colors),
/// u being the DOFs of the trace given by f. The trace is the value for H1 families, the normal flux for H(div) and the
/// tangential components for H(curl). f is the batch callable of module 3, f(x, values): x holds SpaceDim x m physical
/// points, and values receives value_size() x m values for H1 and H(curl) families (u is then
/// interpolate_boundary(space, f, u, colors) of module 3), or the scalar flux g = sigma . n, 1 x m values, for H(div)
/// families, n being the unit normal pointing out of the domain (on a surface, the conormal pointing out of the
/// surface). The DOFs of an H(div) trace then hold g: moments of g on the facets, or its values at points; on a curved
/// mesh, g is the flux through the facets of the mesh. f is evaluated only on the selected facets. `first` is the
/// position of the space in a system with several blocks. A DOF reached by several calls takes the value of the last
/// one. Throws std::invalid_argument for DG and DG_points (no trace: their conditions are weak, in the forms), for an
/// H(div) space whose colours select an interior facet (the direction of n is not defined there: use the homogeneous
/// version), and if first < 0 or first + space.num_dofs() > constraints.num_dofs(); nothing is constrained then. Warns
/// through fe::warn for a colour that no facet has.
///
/// Scalar, the scalar of the constraints, is T or std::complex<T>, T being that of the space: the space stays real and
/// the constraints may be complex (time-harmonic problems). f then writes Scalar values (MatrixOut<Scalar>). A complex
/// f is interpolated as two real functions, its real and imaginary parts, by the real interpolation of module 3, so
/// it is called twice at each set of points.
template <class Scalar, class T, int Dim, int SpaceDim, class F,
          class = std::enable_if_t<std::is_invocable_v<F&, PointsIn<T, SpaceDim>, MatrixOut<Scalar>>>>
void constrain_trace(AffineConstraints<Scalar>& constraints, const FunctionSpace<T, Dim, SpaceDim>& space, F&& f,
                     const std::vector<int>& colors = {}, Index first = 0);

/// Homogeneous version: x_{first + j} = 0 for each DOF j of space.boundary_dofs(colors), for every family with a
/// trace, on boundary and interior facets alike (a zero flux has no direction). Throws and warns as the other version.
template <class Scalar, class T, int Dim, int SpaceDim>
void constrain_trace(AffineConstraints<Scalar>& constraints, const FunctionSpace<T, Dim, SpaceDim>& space,
                     const std::vector<int>& colors = {}, Index first = 0);

/// Periodic condition: x_{first + j} = factor * x_{first + k} for each DOF j of space.boundary_dofs(colors), k being the
/// DOF of space.boundary_dofs(target_colors) whose point (dof_points) is the image of the point of j by `transform`, a
/// batch callable transform(x, y) that writes into y (MatrixOut<T>, SpaceDim x m) the images of the physical points x
/// (PointsIn<T, SpaceDim>, SpaceDim x m). Two points match within sqrt(epsilon) times the diagonal of the bounding box
/// of the mesh. factor = -1 gives an antiperiodic condition. A DOF that is its own image, such as the centre of a
/// rotation, stays free if factor = 1 and is set to zero otherwise. Two calls make a doubly periodic condition: a DOF
/// reached by both (a corner) takes the line of the last one, and close() ties the corners together through the chains.
/// Scalar point families only (Lagrange and Serendipity, whose DOFs are values at points). Throws
/// std::invalid_argument, before anything is constrained, for the other families, if first < 0 or first +
/// space.num_dofs() > constraints.num_dofs(), if a DOF has no partner or several (a broken space has several DOFs at a
/// point), if two DOFs have the same partner, and if the colours and the target colours do not have the same number of
/// DOFs (sides meshed differently, or hanging facets on one side only). Warns through fe::warn for a colour that no
/// facet has.
///
/// Scalar is T or std::complex<T>, as for constrain_trace; the transform stays real (MatrixOut<T>). A complex factor
/// gives a Floquet-Bloch condition: with the colours at x + L, the target colours at x and a transform that subtracts
/// L, the factor exp(i k . L) gives u(x + L) = exp(i k . L) u(x). A DOF that is its own image is set to zero unless
/// the factor is 1.
template <class Scalar, class T, int Dim, int SpaceDim, class Transform>
void constrain_periodic(AffineConstraints<Scalar>& constraints, const FunctionSpace<T, Dim, SpaceDim>& space,
                        const std::vector<int>& colors, const std::vector<int>& target_colors, Transform&& transform,
                        detail::NoDeduction<Scalar> factor = 1, Index first = 0);

// --- products of spaces (fe/space/product_space.hpp) ---

/// constrain_trace on one field of a product: copy `copy` of the field (0 to copies - 1), or every copy with
/// fe::all_copies. DOF j of the space of the field, in copy c, is the unknown first + product.dof(field, c, j), so
/// both numberings work; `first` is the position of the product in a larger system. With a copy, f writes the trace of
/// that copy, as for a space: value_size() rows, or the scalar flux of an H(div) space. With all_copies, f writes the
/// traces of every copy, copy after copy: copies(field) times as many rows, which for a vector Lagrange field are its
/// SpaceDim components, and f is called once per copy at each set of points (twice for a complex f). Throws
/// std::invalid_argument as the version on a space, if the field or the copy is out of range, and if first < 0 or
/// first + product.num_dofs() > constraints.num_dofs(); nothing is constrained then.
template <class Scalar, class T, int Dim, int SpaceDim, class F,
          class = std::enable_if_t<std::is_invocable_v<F&, PointsIn<T, SpaceDim>, MatrixOut<Scalar>>>>
void constrain_trace(AffineConstraints<Scalar>& constraints, const ProductSpace<T, Dim, SpaceDim>& product, int field,
                     int copy, F&& f, const std::vector<int>& colors = {}, Index first = 0);

/// Homogeneous version on one field of a product: zero on the boundary DOFs of the copy, or of every copy with
/// all_copies. Throws as the other version.
template <class Scalar, class T, int Dim, int SpaceDim>
void constrain_trace(AffineConstraints<Scalar>& constraints, const ProductSpace<T, Dim, SpaceDim>& product, int field,
                     int copy, const std::vector<int>& colors = {}, Index first = 0);

/// constrain_periodic on one field of a product, copy by copy: copy c of DOF j is paired with copy c of its partner k,
/// x_{first + dof(field, c, j)} = factor * x_{first + dof(field, c, k)}, for the copy `copy` or for every copy with
/// all_copies. The partners are those of the version on a space. A vector field whose components turn with the points
/// needs the overload that takes a rotation, below. Throws as the version on a space, if the field or the copy is out
/// of range, and if first < 0 or first + product.num_dofs() > constraints.num_dofs().
template <class Scalar, class T, int Dim, int SpaceDim, class Transform>
void constrain_periodic(AffineConstraints<Scalar>& constraints, const ProductSpace<T, Dim, SpaceDim>& product,
                        int field, int copy, const std::vector<int>& colors, const std::vector<int>& target_colors,
                        Transform&& transform, detail::NoDeduction<Scalar> factor = 1, Index first = 0);

/// Periodic condition on a vector field that turns its components with the points. Each DOF j of the colours is paired
/// with the DOF k of the target colours whose point is the image of the point of j by `transform`, x_k = R x_j + t, as
/// in the version on a space, and u_j = factor R^T u_k: with factor = 1, this is u(R x + t) = R u(x). `rotation` is
/// the SpaceDim x SpaceDim matrix R of the linear part of the transform, a rotation or a reflection (orthogonal within
/// sqrt(epsilon)). Copy c of DOF j gets the line u_{j,c} = factor sum over d of R_dc u_{k,d}, whose masters are the
/// copies of k with a non-zero coefficient. factor = -1 gives an antiperiodic condition, and a complex factor a
/// Floquet-Bloch condition between sectors. A DOF that is its own image (on the axis of the rotation, or on the plane
/// of a reflection) satisfies (I - factor R^T) u_j = 0: the components that this leaves free stay free, and the others
/// are constrained in terms of them by a pivoted elimination. In 2D, a rotation sets u = 0 at its centre when
/// factor = 1; in 3D, the component along the axis stays free. Field `field` must be a vector field, a scalar point
/// family (Lagrange or Serendipity) with SpaceDim copies. Throws std::invalid_argument as the version on a space, for
/// another kind of field, if `rotation` is not SpaceDim x SpaceDim and orthogonal, and if first < 0 or
/// first + product.num_dofs() > constraints.num_dofs(); nothing is constrained then. With R the identity, the lines are
/// those of the version above with all_copies.
template <class Scalar, class T, int Dim, int SpaceDim, class Transform>
void constrain_periodic(AffineConstraints<Scalar>& constraints, const ProductSpace<T, Dim, SpaceDim>& product,
                        int field, const std::vector<int>& colors, const std::vector<int>& target_colors,
                        Transform&& transform, const detail::NoDeduction<Matrix<T>>& rotation,
                        detail::NoDeduction<Scalar> factor = 1, Index first = 0);

/// No-penetration condition u . n = g on the facets of the given colours (every boundary facet if `colors` is empty),
/// for a vector field: field `field` must be a scalar point family (Lagrange or Serendipity) with SpaceDim copies, on
/// cells of the dimension of the space (Dim = SpaceDim). g is a batch callable g(x, values) that writes the scalar g at
/// the SpaceDim x m points x (MatrixOut<Scalar>, 1 x m); n is the unit normal pointing out of the domain. g is called
/// once, at the points of the DOFs of the facets.
///
/// The normal at DOF j is the consistent normal of Engelman, Sani and Gresho: N_j, the integral of phi_j n over the
/// selected facets, computed exactly on the curved cells of the mesh, and n_j = N_j / |N_j|. With g = 0, the discrete
/// flux through the facets, the sum over the DOFs of u_j . N_j, is then zero. The facets around a DOF are grouped by
/// their normal near the DOF (the integral of phi_j^2 n): facets whose normals differ by corner_angle (radians, 45
/// degrees by default) or more are in different groups, and each group gives one condition u_j . n = g(x_j). So the
/// corner of a square fixes both components, and the edge of a cube leaves only the component along the edge free. In
/// a group where the integral of phi_j n is less than a tenth of that of |phi_j|, or turns away from the normal near
/// the DOF by corner_angle or more, the condition uses the normal near the DOF instead. The vertex functions of P2 on a
/// flat triangular face are such functions: their mean is zero, so they add nothing to the flux. The conditions of a
/// DOF are solved for the copies with the largest pivots (Gauss-Jordan elimination with complete pivoting), the other
/// copies being their masters, and a condition that depends on the others is dropped. A DOF reached by several calls
/// takes the lines of the last one, so a slip wall that meets a no-slip side is constrained first, and the no-slip side
/// last.
///
/// Throws std::invalid_argument for another kind of field, if the field is out of range, for Dim < SpaceDim, for a
/// corner_angle outside (0, pi], if the colours select a facet inside the mesh (the direction of n is not defined
/// there: use the homogeneous version), and if first < 0 or first + product.num_dofs() > constraints.num_dofs();
/// nothing is constrained then. Warns through fe::warn for a colour that no facet has.
template <class Scalar, class T, int Dim, int SpaceDim, class G,
          class = std::enable_if_t<std::is_invocable_v<G&, PointsIn<T, SpaceDim>, MatrixOut<Scalar>>>>
void constrain_normal_component(AffineConstraints<Scalar>& constraints, const ProductSpace<T, Dim, SpaceDim>& product,
                                int field, G&& g, const std::vector<int>& colors = {}, Index first = 0,
                                detail::NoDeduction<T> corner_angle = T(0.7853981633974483));

/// Homogeneous version, u . n = 0, on boundary and interior facets alike: an impermeable wall inside the domain. On an
/// interior facet, the normal is taken out of its first cell, and the grouping ignores the sign of the normals, so the
/// two sides of the wall give one condition. Throws and warns as the other version, except for interior facets.
template <class Scalar, class T, int Dim, int SpaceDim>
void constrain_normal_component(AffineConstraints<Scalar>& constraints, const ProductSpace<T, Dim, SpaceDim>& product,
                                int field, const std::vector<int>& colors = {}, Index first = 0,
                                detail::NoDeduction<T> corner_angle = T(0.7853981633974483));

}  // namespace fe

#include "fe/constraints/detail/space_constraints_impl.hpp"
