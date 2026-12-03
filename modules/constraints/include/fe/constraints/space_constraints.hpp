#pragma once
/// \file
/// Constraints from a function space (module 4): the trace of a function on facets of the mesh, which gives Dirichlet
/// conditions, conditions on interior walls and flux conditions of mixed formulations.

#include <type_traits>
#include <vector>

#include "fe/constraints/affine_constraints.hpp"
#include "fe/space/function_space.hpp"
#include "fe/space/operations.hpp"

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
template <class T, int Dim, int SpaceDim, class F,
          class = std::enable_if_t<std::is_invocable_v<F&, PointsIn<T, SpaceDim>, MatrixOut<T>>>>
void constrain_trace(AffineConstraints<T>& constraints, const FunctionSpace<T, Dim, SpaceDim>& space, F&& f,
                     const std::vector<int>& colors = {}, Index first = 0);

/// Homogeneous version: x_{first + j} = 0 for each DOF j of space.boundary_dofs(colors), for every family with a
/// trace, on boundary and interior facets alike (a zero flux has no direction). Throws and warns as the other version.
template <class T, int Dim, int SpaceDim>
void constrain_trace(AffineConstraints<T>& constraints, const FunctionSpace<T, Dim, SpaceDim>& space,
                     const std::vector<int>& colors = {}, Index first = 0);

}  // namespace fe

#include "fe/constraints/detail/space_constraints_impl.hpp"
