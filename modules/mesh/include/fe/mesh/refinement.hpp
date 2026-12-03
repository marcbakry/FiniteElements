#pragma once
/// \file
/// Refinement of meshes, with the hierarchy between the source cells and their children.

#include <cstdint>
#include <vector>

#include "fe/mesh/mesh.hpp"
#include "fe/reference/reference_element.hpp"

namespace fe {

/// A refined mesh and its hierarchy with the source mesh. A hierarchy of several levels is the list of the Refinement
/// objects: the composition of their `parent` and `child` gives the link between any two levels.
///
/// Colours: the children of a cell, face or edge keep its colour; the edges and faces inside a source cell, face or edge
/// get fe::no_color. The nodes of the source keep their numbers and their colours (high-order nodes that are not nodes
/// of the children, as Gauss-Lobatto nodes from order 3, stay unused); the new nodes follow, without colour. The names
/// are kept.
template <class T, int Dim, int SpaceDim>
struct Refinement {
  Mesh<T, Dim, SpaceDim> mesh;
  std::vector<Index> parent;                  ///< parent cell of each new cell (itself if not refined)
  std::vector<AffineMap<T, Dim, Dim>> child;  ///< xi_parent = origin + jacobian * xi_child, for each new cell (its
                                              ///< reference element in that of its parent, even when its shape differs)
};

/// Every cell split into 2^Dim children of its kind, positively oriented in it, except a pyramid: the children of each
/// cell follow those of the cell before it. Lines, quadrangles and hexahedra are cut in halves along each direction,
/// the children in lexicographic order of their place (x first); triangles and tetrahedra by red refinement: the
/// corners at vertices 0, 1, 2 (and 3), then the middle triangle, or the 4 tetrahedra of the inner octahedron, cut
/// along the shortest of its 3 diagonals (measured on the cell). A prism gives the 4 children of its bottom triangle
/// in its lower half, then the same 4 in its upper half. A pyramid gives 10 children: the 4 half-size pyramids on the
/// corners of its base (at vertices 0, 1, 2, 3), the half-size pyramid at its apex, the upside-down pyramid between
/// them (its apex at the centre of the base), then 4 tetrahedra of the same order, one under each triangular face.
/// The nodes of the children are placed with the map of the parent, so the geometry is kept exactly. In a non-conforming mesh, the children of a coarse cell reuse the nodes
/// that hang on its facets, and the hanging facets of the result are recorded.
template <class T, int Dim, int SpaceDim>
Refinement<T, Dim, SpaceDim> refine(const Mesh<T, Dim, SpaceDim>& mesh);

/// How refine(mesh, cells, ...) treats the neighbours of the refined cells.
enum class Conformity : std::uint8_t {
  conforming,     ///< triangles and tetrahedra are bisected and the bisection spreads until the mesh is conforming;
                  ///< quadrangles next to refined cells are cut into triangles; hexahedra throw
  non_conforming  ///< the cells are split into the 2^Dim children of refine(mesh), and the facets of their neighbours
                  ///< that the children cover in part become hanging facets
};

/// Refinement of the listed cells (a cell listed twice counts once; a cell out of range throws std::invalid_argument).
/// Each source cell is replaced by its children, in the order of the source cells; a cell that is not refined is kept
/// as it is (its parent is itself, its map the identity). Nodes and colours follow the rules of refine(mesh).
///
/// Non-conforming mode: the mesh records its hanging facets, so that neighbours(), conforming() and boundary() take
/// them into account, the functions of operations.hpp keep them where they still apply, and a later refinement of a
/// coarse cell reuses the nodes that hang on its facets. max_level_difference: largest number of levels between a
/// hanging facet and the facets that cover it, and in 3D between an edge and the edges on it; other cells are refined
/// as needed. 1 is the 2:1 rule of deal.II (at most one hanging node per coarse edge), 0 refines every cell connected
/// to a listed one, a negative value sets no limit. Deeper levels left by an earlier call with a larger limit are not
/// made deeper. In a mesh of lines nothing hangs, so the limit has no effect; in a mesh of points no cell changes.
///
/// Conforming mode (a mesh with hanging facets throws std::invalid_argument; max_level_difference is not used):
/// - triangles: newest-vertex bisection. The refinement edge of a triangle is the edge opposite its vertex 0, and each
///   piece gets the new node as its vertex 0, so a later call goes on without stored state. A listed triangle is
///   bisected twice, so that its size halves as in refine(mesh); then, as long as a triangle has a split edge, its
///   refinement edge is split too. A triangle becomes 2, 3 or 4 pieces, in the order of the bisections. The spreading
///   stays short when vertex 0 of each triangle of the first mesh is opposite its longest edge;
/// - quadrangles: a listed quadrangle, or one whose 4 edges are split, gives the 4 children of refine(mesh); one with
///   1 to 3 split edges is cut into triangles around a new node at its middle, one per piece of its boundary, starting
///   from its edge (v0, v1) counterclockwise. These triangles (Lagrange, of the largest order of the quadrangle) have
///   the middle as vertex 0, so a piece of the boundary is their refinement edge and the bisection stops there. They
///   interpolate the map of the quadrangle, which they reproduce exactly when it is affine (parallelograms);
/// - tetrahedra: the bisection of Arnold, Mukherjee and Pouly (SIAM J. Sci. Comput. 22, 2000). Each tetrahedron
///   carries marks: a refinement edge, a marked edge on each face and a flag. The mesh keeps them between calls, by
///   node numbers, so clone() and the functions of operations.hpp keep them; files and the other refinements lose
///   them. When a tetrahedron has no marks, or when the marks of a shared face disagree, every tetrahedron is marked
///   anew: the longest edge of each tetrahedron and of each face, ties broken by the smaller node numbers, no flag. A
///   listed tetrahedron is bisected 3 times (8 tetrahedra, its 6 edges split); then every tetrahedron with a split
///   edge is bisected until none is left. Repeated refinements give at most 36 shapes of tetrahedra from each
///   tetrahedron of the first mesh (72 for some of its markings);
/// - lines are halved; points do not change; hexahedra throw (also when the bisection of tetrahedra reaches one).
///
/// Both modes throw std::invalid_argument for a mesh with prisms or pyramids, even when only other cells are listed:
/// refine(mesh) refines them.
template <class T, int Dim, int SpaceDim>
Refinement<T, Dim, SpaceDim> refine(const Mesh<T, Dim, SpaceDim>& mesh, const std::vector<Index>& cells,
                                    Conformity conformity, int max_level_difference = 1);

/// Labels the triangles of a mesh for conforming refinement: rotates the nodes of each triangle so that its vertex 0
/// is opposite its longest edge (measured between its vertices; among edges of equal length, the one whose vertices
/// have the smallest node numbers). The rotation keeps the geometry, the orientation of the cells, the colours and the
/// hanging facets; the other cells do not change. Call it on the first mesh: the triangles that conforming refinement
/// makes already carry the labels of newest-vertex bisection, which a new call would replace. Returns the number of
/// rotated triangles.
template <class T, int Dim, int SpaceDim>
Index label_longest_edges(Mesh<T, Dim, SpaceDim>& mesh);

}  // namespace fe

#include "fe/mesh/detail/refinement_impl.hpp"

#if FE_EXTERN_TEMPLATES
namespace fe {
#define FE_DECLARE_REFINE(T, Dim, SpaceDim)                                                          \
  extern template Refinement<T, Dim, SpaceDim> refine<T, Dim, SpaceDim>(const Mesh<T, Dim, SpaceDim>&); \
  extern template Refinement<T, Dim, SpaceDim> refine<T, Dim, SpaceDim>(                                \
      const Mesh<T, Dim, SpaceDim>&, const std::vector<Index>&, Conformity, int);                       \
  extern template Index label_longest_edges<T, Dim, SpaceDim>(Mesh<T, Dim, SpaceDim>&);
FE_FOR_EACH_MESH(FE_DECLARE_REFINE)
#undef FE_DECLARE_REFINE
}  // namespace fe
#endif
