#pragma once
/// \file
/// Functions that build meshes from meshes: boundary, entities, submeshes, concatenation, intersection, extrusion.
///
/// Colours: every entity of a new mesh (cell, face, edge, node) takes the colour of the entity of the source mesh that
/// it is, or that it is extruded from; an entity with no such source (the copies of the source in the layers of an
/// extrusion, the nodes an extrusion creates) gets fe::no_color. The physical names of the source are kept, per
/// dimension (extrusion: those of dimension d name the entities of dimension d + 1, and the nodes of the first layer).
/// The nodes of a derived mesh are the source nodes its cells use, in increasing order (link.node).

#include <Eigen/Core>

#include <initializer_list>
#include <vector>

#include "fe/mesh/mesh.hpp"

namespace fe {

/// Boundary (Dim >= 1): the facets without neighbours (in one cell only, and not hanging), as cells of dimension
/// Dim - 1 with the geometry of the trace of their cell (high-order nodes included), oriented outwards: with
/// Dim = SpaceDim, their normals (see Mesh::normals) point out of their cell, whatever the orientation of the cell;
/// with Dim < SpaceDim, they have the orientation induced by their cell. link.cell and link.entity give the cell and
/// its local facet; new cell i is the i-th boundary facet in the order of the topology. Empty for a closed surface or
/// an empty mesh. In 3D, where a hanging face meets the boundary, the edges of the fine faces on a coarse edge are
/// recorded as hanging edges of the result (a non-conforming surface mesh), so that the boundary has no slit there.
template <class T, int Dim, int SpaceDim>
DerivedMesh<T, Dim - 1, SpaceDim> boundary(const Mesh<T, Dim, SpaceDim>& mesh);

/// Every entity of dimension EDim (0 <= EDim < Dim) as a mesh: new cell e is entity (EDim, e) of the topology, with
/// the geometry of the trace of a cell that contains it, in its reference orientation (orientation 0, the vertices in
/// increasing node order for edges and triangles); link.cell and link.entity give that cell (the first of
/// mesh.entity_cells(EDim, e)) and the local number of the entity there. EDim = 0 gives one point cell per vertex, or
/// with all_nodes one per node, numbered like the nodes (link.entity is then the local node number in link.cell, or -1
/// with link.cell for a node no cell uses).
template <int EDim, class T, int Dim, int SpaceDim>
DerivedMesh<T, EDim, SpaceDim> entities(const Mesh<T, Dim, SpaceDim>& mesh, bool all_nodes = false);

/// Submesh made of the listed cells, in the order of the list (link.cell). Throws std::invalid_argument for a cell out
/// of range or listed twice.
template <class T, int Dim, int SpaceDim>
DerivedMesh<T, Dim, SpaceDim> submesh(const Mesh<T, Dim, SpaceDim>& mesh, const std::vector<Index>& cells);
/// Submesh made of the cells of the listed colours, in increasing order.
template <class T, int Dim, int SpaceDim>
DerivedMesh<T, Dim, SpaceDim> submesh_of_colors(const Mesh<T, Dim, SpaceDim>& mesh, const std::vector<int>& colors);

/// Concatenation of the meshes given by their addresses, fe::concatenate({&a, &b}): their cells one after the other
/// (link.mesh gives the mesh, link.cell the cell there). Nodes closer than tolerance times the diagonal of the bounding
/// box of all the nodes (at least 16 machine epsilons) are merged, so that touching subdomains become one conforming
/// mesh; a negative tolerance merges nothing. A merged node takes the place and the colour of the first one; link.node
/// numbers the source nodes of the meshes taken one after the other (node j of mesh k is the number of nodes of the
/// meshes before k, plus j), and every node is kept, used or not. When merged entities (nodes, edges, faces) have
/// colours, the colour wins over fe::no_color, and of two different colours the first one is kept, with a warning
/// (likewise for the names). Throws std::invalid_argument for a null pointer, or if two vertices of a cell are merged.
template <class T, int Dim, int SpaceDim>
DerivedMesh<T, Dim, SpaceDim> concatenate(std::initializer_list<const Mesh<T, Dim, SpaceDim>*> meshes,
                                          T tolerance = T(1e-10));

/// Result of intersect: the common cells, with their link to each of the two meshes.
template <class T, int Dim, int SpaceDim>
struct MeshIntersection {
  Mesh<T, Dim, SpaceDim> mesh;
  MeshLink a;  ///< cells and nodes of the first mesh
  MeshLink b;  ///< cells of the second mesh, and its node at the place of each node (or -1)
};

/// Cells present in both meshes: same vertices, up to tolerance times the diagonal of the bounding box of their nodes
/// (at least 16 machine epsilons), whatever their orientation. Nodes, orders, orientation and colours come from `a`;
/// high-order nodes are not compared. For example, the interface between two subdomains is
/// intersect(boundary(a).mesh, boundary(b).mesh).
template <class T, int Dim, int SpaceDim>
MeshIntersection<T, Dim, SpaceDim> intersect(const Mesh<T, Dim, SpaceDim>& a, const Mesh<T, Dim, SpaceDim>& b,
                                             T tolerance = T(1e-10));

/// Extrusion of every cell along `direction`, the whole translation, in `layers` layers of equal thickness: point ->
/// line, line -> quadrangle, triangle -> prism, quadrangle -> hexahedron. The new reference direction is the last one, so a cell is
/// positively oriented when `direction` is on the side of the normal of its source (a line in the plane extruded out of
/// it, a counterclockwise quadrangle extruded along +z). Orders: those of the cell, and `order` along the direction,
/// with the nodes of the element of the cell (equispaced or Gauss-Lobatto). The nodes are those of the source at each
/// level along the direction, level after level (layers * order + 1 levels); new cell number: layer *
/// mesh.num_cells() + source cell. Colours: a cell takes the colour of its source cell, a face or an edge swept by a
/// source edge or vertex its colour, the nodes of the first level those of the source; the other entities get
/// fe::no_color. A prism has a single order, so for triangles `order` must be their order. Throws
/// std::invalid_argument for triangles of another order than `order` or with hanging edges, serendipity cells of order
/// 2 or more, cells whose nodes are placed differently along the direction (mixed node families),
/// layers < 1, order < 1 or a zero direction.
template <int NewSpaceDim, class T, int Dim, int SpaceDim>
Mesh<T, Dim + 1, NewSpaceDim> extrude(const Mesh<T, Dim, SpaceDim>& mesh,
                                      const Eigen::Matrix<T, NewSpaceDim, 1>& direction, int layers, int order = 1);

namespace detail {
/// X, in a context where template arguments are not deduced (std::type_identity_t of C++20): the points of
/// source_points take their scalar type and dimension from the meshes.
template <class X>
struct TypeIdentity {
  using type = X;
};
template <class X>
using NonDeduced = typename TypeIdentity<X>::type;
}  // namespace detail

/// Affine map from the reference element of cell `cell` of a mesh made by boundary() or entities() of `source` into
/// the reference element of a cell of `source` that contains it: xi = origin + jacobian * eta. Since the two cells
/// share their nodes there, the source cell maps xi to the point the new cell maps eta to, also for curved cells.
/// source_cell: by default derived.link.cell[cell]; otherwise any cell of `source` that contains the new cell (the
/// other side of an interior face: source.entity_cells(EDim, cell)), or, for a facet (EDim = Dim - 1), the coarse cell
/// across a hanging facet (source.neighbours of the fine cell). Computed from the current nodes of both cells and from
/// derived.link.node, so a new cell reversed afterwards is followed. Throws std::invalid_argument for a cell out of
/// range, a link that does not give source nodes, or a source cell that does not contain the new cell.
template <class T, int Dim, int EDim, int SpaceDim>
AffineMap<T, Dim, EDim> source_map(const Mesh<T, Dim, SpaceDim>& source, const DerivedMesh<T, EDim, SpaceDim>& derived,
                                   Index cell, Index source_cell = -1);

/// The points eta of cell `cell` of `derived` (its reference coordinates, EDim x n) in the reference coordinates of the
/// source cell (Dim x n), with the map of source_map. The first version writes into xi, whose size is checked by
/// assertions as in Mesh::map. eta is a PointsIn<T, EDim> and xi a MatrixOut<T>; NonDeduced only makes the meshes
/// give T and EDim.
template <class T, int Dim, int EDim, int SpaceDim>
void source_points(const Mesh<T, Dim, SpaceDim>& source, const DerivedMesh<T, EDim, SpaceDim>& derived, Index cell,
                   detail::NonDeduced<PointsIn<T, EDim>> eta, detail::NonDeduced<MatrixOut<T>> xi,
                   Index source_cell = -1);
template <class T, int Dim, int EDim, int SpaceDim>
PointMatrix<T, Dim> source_points(const Mesh<T, Dim, SpaceDim>& source, const DerivedMesh<T, EDim, SpaceDim>& derived,
                                  Index cell, detail::NonDeduced<PointsIn<T, EDim>> eta, Index source_cell = -1);

}  // namespace fe

#include "fe/mesh/detail/operations_impl.hpp"

/// Precompiled instantiations: boundary for Dim >= 1, entities for EDim < Dim, extrude for NewSpaceDim >= SpaceDim
/// and NewSpaceDim > Dim (MACRO(NewSpaceDim or EDim, T, Dim, SpaceDim)).
#define FE_FOR_EACH_BOUNDARY_OF(MACRO, T) \
  MACRO(T, 1, 1) MACRO(T, 1, 2) MACRO(T, 2, 2) MACRO(T, 1, 3) MACRO(T, 2, 3) MACRO(T, 3, 3)
#define FE_FOR_EACH_ENTITIES_OF(MACRO, T)                                                                    \
  MACRO(0, T, 1, 1) MACRO(0, T, 1, 2) MACRO(0, T, 1, 3) MACRO(0, T, 2, 2) MACRO(1, T, 2, 2) MACRO(0, T, 2, 3) \
  MACRO(1, T, 2, 3) MACRO(0, T, 3, 3) MACRO(1, T, 3, 3) MACRO(2, T, 3, 3)
#define FE_FOR_EACH_EXTRUDE_OF(MACRO, T)                                                                     \
  MACRO(1, T, 0, 1) MACRO(2, T, 0, 1) MACRO(3, T, 0, 1) MACRO(2, T, 0, 2) MACRO(3, T, 0, 2) MACRO(3, T, 0, 3) \
  MACRO(2, T, 1, 1) MACRO(3, T, 1, 1) MACRO(2, T, 1, 2) MACRO(3, T, 1, 2) MACRO(3, T, 1, 3) MACRO(3, T, 2, 2) \
  MACRO(3, T, 2, 3)

#if FE_EXTERN_TEMPLATES
namespace fe {
#define FE_DECLARE_MESH_OPERATIONS(T, Dim, SpaceDim)                                                                 \
  extern template DerivedMesh<T, Dim, SpaceDim> submesh<T, Dim, SpaceDim>(const Mesh<T, Dim, SpaceDim>&,          \
                                                                          const std::vector<Index>&);             \
  extern template DerivedMesh<T, Dim, SpaceDim> submesh_of_colors<T, Dim, SpaceDim>(const Mesh<T, Dim, SpaceDim>&, \
                                                                                    const std::vector<int>&);     \
  extern template DerivedMesh<T, Dim, SpaceDim> concatenate<T, Dim, SpaceDim>(                                    \
      std::initializer_list<const Mesh<T, Dim, SpaceDim>*>, T);                                                   \
  extern template MeshIntersection<T, Dim, SpaceDim> intersect<T, Dim, SpaceDim>(const Mesh<T, Dim, SpaceDim>&,    \
                                                                                 const Mesh<T, Dim, SpaceDim>&, T);
FE_FOR_EACH_MESH(FE_DECLARE_MESH_OPERATIONS)
#undef FE_DECLARE_MESH_OPERATIONS
#define FE_DECLARE_BOUNDARY(T, Dim, SpaceDim) \
  extern template DerivedMesh<T, Dim - 1, SpaceDim> boundary<T, Dim, SpaceDim>(const Mesh<T, Dim, SpaceDim>&);
FE_FOR_EACH_BOUNDARY_OF(FE_DECLARE_BOUNDARY, float)
FE_FOR_EACH_BOUNDARY_OF(FE_DECLARE_BOUNDARY, double)
#undef FE_DECLARE_BOUNDARY
#define FE_DECLARE_ENTITIES(EDim, T, Dim, SpaceDim) \
  extern template DerivedMesh<T, EDim, SpaceDim> entities<EDim, T, Dim, SpaceDim>(const Mesh<T, Dim, SpaceDim>&, bool);
FE_FOR_EACH_ENTITIES_OF(FE_DECLARE_ENTITIES, float)
FE_FOR_EACH_ENTITIES_OF(FE_DECLARE_ENTITIES, double)
#undef FE_DECLARE_ENTITIES
#define FE_DECLARE_SOURCE_MAP(EDim, T, Dim, SpaceDim)                                                          \
  extern template AffineMap<T, Dim, EDim> source_map<T, Dim, EDim, SpaceDim>(                                  \
      const Mesh<T, Dim, SpaceDim>&, const DerivedMesh<T, EDim, SpaceDim>&, Index, Index);                     \
  extern template void source_points<T, Dim, EDim, SpaceDim>(                                                  \
      const Mesh<T, Dim, SpaceDim>&, const DerivedMesh<T, EDim, SpaceDim>&, Index, PointsIn<T, EDim>,          \
      MatrixOut<T>, Index);                                                                                    \
  extern template PointMatrix<T, Dim> source_points<T, Dim, EDim, SpaceDim>(                                   \
      const Mesh<T, Dim, SpaceDim>&, const DerivedMesh<T, EDim, SpaceDim>&, Index, PointsIn<T, EDim>, Index);
FE_FOR_EACH_ENTITIES_OF(FE_DECLARE_SOURCE_MAP, float)
FE_FOR_EACH_ENTITIES_OF(FE_DECLARE_SOURCE_MAP, double)
#undef FE_DECLARE_SOURCE_MAP
#define FE_DECLARE_EXTRUDE(NewSpaceDim, T, Dim, SpaceDim)                                                   \
  extern template Mesh<T, Dim + 1, NewSpaceDim> extrude<NewSpaceDim, T, Dim, SpaceDim>(                     \
      const Mesh<T, Dim, SpaceDim>&, const Eigen::Matrix<T, NewSpaceDim, 1>&, int, int);
FE_FOR_EACH_EXTRUDE_OF(FE_DECLARE_EXTRUDE, float)
FE_FOR_EACH_EXTRUDE_OF(FE_DECLARE_EXTRUDE, double)
#undef FE_DECLARE_EXTRUDE
}  // namespace fe
#endif
