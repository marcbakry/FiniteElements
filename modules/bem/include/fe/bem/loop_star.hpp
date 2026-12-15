#pragma once
/// \file
/// Loop-star decompositions of the RT_0 spaces on surfaces: the divergence-free functions apart from the others, for
/// the operators of electromagnetism at low frequency.

#include <Eigen/SparseCore>

#include "fe/space/function_space.hpp"

namespace fe {

/// The loop-star decomposition of an RT_0 space on a surface in space: three sparse matrices whose columns write the
/// new functions in the RT_0 basis (space.num_dofs() rows; coefficients +1 and -1, since the RT_0 functions have a unit
/// flux through their edge). Each is a basis for BoundaryField::basis. Triangles and quadrangles; one or several parts,
/// closed or open. The three families together are a basis of the space; on an open part, of the RT_0 functions without
/// flux through the boundary edges (the current of an open conductor).
template <class T>
struct LoopStar {
  /// One loop per vertex inside the surface: the flow that turns around the vertex, which is curlS of its hat function
  /// (counterclockwise seen from the side of the normals); minus one per closed part. Divergence-free. Where parts of
  /// the surface touch at a vertex only, each of them has its own loop around it.
  Eigen::SparseMatrix<T> loops;
  /// One star per cell: the flow out of the cell through its edges; minus one per part.
  Eigen::SparseMatrix<T> stars;
  /// The global loops: 2g per part of genus g, plus b - 1 per part with b boundary curves (around its holes). They are
  /// divergence-free, and with the loops they span the divergence-free functions; no combination of them is one of
  /// loops, so they stand for the harmonic functions of the surface. Each is the flow along a closed chain of cells.
  Eigen::SparseMatrix<T> globals;
};

/// The decomposition of an RT_0 space, by a tree-cotree algorithm whose cost grows like the number of cells. It depends
/// on how the cells are joined, not on their shape. The matrices have no column for an empty family. Throws
/// std::invalid_argument for another family or order than RT 0, for a broken space, and for a mesh with hanging edges.
/// (The junctions, where three cells or more share an edge, and the surfaces with one side only have no RT_0 space: the
/// constructor of FunctionSpace refuses them.)
template <class T>
LoopStar<T> loop_star(const FunctionSpace<T, 2, 3>& rt0);

}  // namespace fe

#include "fe/bem/detail/loop_star_impl.hpp"

#if FE_EXTERN_TEMPLATES
namespace fe {
#define FE_DECLARE_LOOP_STAR(T) extern template LoopStar<T> loop_star<T>(const FunctionSpace<T, 2, 3>&);
FE_FOR_EACH_SCALAR(FE_DECLARE_LOOP_STAR)
#undef FE_DECLARE_LOOP_STAR
}  // namespace fe
#endif
