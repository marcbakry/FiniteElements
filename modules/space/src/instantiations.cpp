// Precompiled float and double instantiations of module 3 (compiled when FE_PRECOMPILED is ON).
#define FE_INSTANTIATION_UNIT

#include "fe/space/cell_values.hpp"
#include "fe/space/function_space.hpp"
#include "fe/space/operations.hpp"

namespace fe {

#define FE_INSTANTIATE_SPACE(T, Dim, SpaceDim)    \
  template class FunctionSpace<T, Dim, SpaceDim>; \
  template class CellValues<T, Dim, SpaceDim>;    \
  template class detail::Interpolation<T, Dim, SpaceDim>;
FE_FOR_EACH_SPACE(FE_INSTANTIATE_SPACE)
#undef FE_INSTANTIATE_SPACE

}  // namespace fe
