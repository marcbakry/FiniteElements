// Precompiled float and double instantiations of module 2 (compiled when FE_PRECOMPILED is ON).
#define FE_INSTANTIATION_UNIT

#include "fe/mesh/io.hpp"
#include "fe/mesh/mesh.hpp"
#include "fe/mesh/operations.hpp"
#include "fe/mesh/refinement.hpp"

namespace fe {

#define FE_INSTANTIATE_MESH(T, Dim, SpaceDim) template class Mesh<T, Dim, SpaceDim>;
FE_FOR_EACH_MESH(FE_INSTANTIATE_MESH)
#undef FE_INSTANTIATE_MESH

#define FE_INSTANTIATE_MESH_IO(T, Dim, SpaceDim)                                                          \
  template Mesh<T, Dim, SpaceDim> read_mesh<T, Dim, SpaceDim>(const std::string&, const ReadOptions&); \
  template void write_mesh<T, Dim, SpaceDim>(const Mesh<T, Dim, SpaceDim>&, const std::string&,          \
                                             const std::vector<DataArray<T>>&, const WriteOptions&);
FE_FOR_EACH_MESH(FE_INSTANTIATE_MESH_IO)
#undef FE_INSTANTIATE_MESH_IO

#define FE_INSTANTIATE_MESH_OPERATIONS(T, Dim, SpaceDim)                                                       \
  template DerivedMesh<T, Dim, SpaceDim> submesh<T, Dim, SpaceDim>(const Mesh<T, Dim, SpaceDim>&,           \
                                                                   const std::vector<Index>&);              \
  template DerivedMesh<T, Dim, SpaceDim> submesh_of_colors<T, Dim, SpaceDim>(const Mesh<T, Dim, SpaceDim>&, \
                                                                             const std::vector<int>&);      \
  template DerivedMesh<T, Dim, SpaceDim> concatenate<T, Dim, SpaceDim>(                                     \
      std::initializer_list<const Mesh<T, Dim, SpaceDim>*>, T);                                             \
  template MeshIntersection<T, Dim, SpaceDim> intersect<T, Dim, SpaceDim>(const Mesh<T, Dim, SpaceDim>&,    \
                                                                          const Mesh<T, Dim, SpaceDim>&, T);
FE_FOR_EACH_MESH(FE_INSTANTIATE_MESH_OPERATIONS)
#undef FE_INSTANTIATE_MESH_OPERATIONS

#define FE_INSTANTIATE_BOUNDARY(T, Dim, SpaceDim) \
  template DerivedMesh<T, Dim - 1, SpaceDim> boundary<T, Dim, SpaceDim>(const Mesh<T, Dim, SpaceDim>&);
FE_FOR_EACH_BOUNDARY_OF(FE_INSTANTIATE_BOUNDARY, float)
FE_FOR_EACH_BOUNDARY_OF(FE_INSTANTIATE_BOUNDARY, double)
#undef FE_INSTANTIATE_BOUNDARY

#define FE_INSTANTIATE_ENTITIES(EDim, T, Dim, SpaceDim) \
  template DerivedMesh<T, EDim, SpaceDim> entities<EDim, T, Dim, SpaceDim>(const Mesh<T, Dim, SpaceDim>&, bool);
FE_FOR_EACH_ENTITIES_OF(FE_INSTANTIATE_ENTITIES, float)
FE_FOR_EACH_ENTITIES_OF(FE_INSTANTIATE_ENTITIES, double)
#undef FE_INSTANTIATE_ENTITIES

#define FE_INSTANTIATE_SOURCE_MAP(EDim, T, Dim, SpaceDim)                                                             \
  template AffineMap<T, Dim, EDim> source_map<T, Dim, EDim, SpaceDim>(const Mesh<T, Dim, SpaceDim>&,                  \
                                                                      const DerivedMesh<T, EDim, SpaceDim>&, Index,   \
                                                                      Index);                                         \
  template void source_points<T, Dim, EDim, SpaceDim>(const Mesh<T, Dim, SpaceDim>&,                                 \
                                                      const DerivedMesh<T, EDim, SpaceDim>&, Index, PointsIn<T, EDim>, \
                                                      MatrixOut<T>, Index);                                           \
  template PointMatrix<T, Dim> source_points<T, Dim, EDim, SpaceDim>(                                                 \
      const Mesh<T, Dim, SpaceDim>&, const DerivedMesh<T, EDim, SpaceDim>&, Index, PointsIn<T, EDim>, Index);
FE_FOR_EACH_ENTITIES_OF(FE_INSTANTIATE_SOURCE_MAP, float)
FE_FOR_EACH_ENTITIES_OF(FE_INSTANTIATE_SOURCE_MAP, double)
#undef FE_INSTANTIATE_SOURCE_MAP

#define FE_INSTANTIATE_EXTRUDE(NewSpaceDim, T, Dim, SpaceDim)                        \
  template Mesh<T, Dim + 1, NewSpaceDim> extrude<NewSpaceDim, T, Dim, SpaceDim>(     \
      const Mesh<T, Dim, SpaceDim>&, const Eigen::Matrix<T, NewSpaceDim, 1>&, int, int);
FE_FOR_EACH_EXTRUDE_OF(FE_INSTANTIATE_EXTRUDE, float)
FE_FOR_EACH_EXTRUDE_OF(FE_INSTANTIATE_EXTRUDE, double)
#undef FE_INSTANTIATE_EXTRUDE

#define FE_INSTANTIATE_REFINE(T, Dim, SpaceDim)                                                \
  template Refinement<T, Dim, SpaceDim> refine<T, Dim, SpaceDim>(const Mesh<T, Dim, SpaceDim>&); \
  template Refinement<T, Dim, SpaceDim> refine<T, Dim, SpaceDim>(const Mesh<T, Dim, SpaceDim>&,  \
                                                                const std::vector<Index>&, Conformity, int); \
  template Index label_longest_edges<T, Dim, SpaceDim>(Mesh<T, Dim, SpaceDim>&);
FE_FOR_EACH_MESH(FE_INSTANTIATE_REFINE)
#undef FE_INSTANTIATE_REFINE

}  // namespace fe
