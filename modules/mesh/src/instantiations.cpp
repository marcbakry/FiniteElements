// Precompiled float and double instantiations of module 2 (compiled when FE_PRECOMPILED is ON).
#define FE_INSTANTIATION_UNIT

#include "fe/mesh/io.hpp"
#include "fe/mesh/mesh.hpp"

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

}  // namespace fe
