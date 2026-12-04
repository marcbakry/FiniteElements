// Precompiled float and double instantiations of module 3 (compiled when FE_PRECOMPILED is ON).
#define FE_INSTANTIATION_UNIT

#include "fe/space/cell_values.hpp"
#include "fe/space/function_space.hpp"
#include "fe/space/operations.hpp"
#include "fe/space/product_space.hpp"

namespace fe {

#define FE_INSTANTIATE_SPACE(T, Dim, SpaceDim)                  \
  template class FunctionSpace<T, Dim, SpaceDim>;               \
  template class CellValues<T, Dim, SpaceDim>;                  \
  template class detail::Interpolation<T, Dim, SpaceDim>;       \
  template Eigen::SparseMatrix<T> derivative_matrix<T, Dim, SpaceDim>( \
      const FunctionSpace<T, Dim, SpaceDim>&, const FunctionSpace<T, Dim, SpaceDim>&);
FE_FOR_EACH_SPACE(FE_INSTANTIATE_SPACE)
#undef FE_INSTANTIATE_SPACE

#define FE_INSTANTIATE_PRODUCT(T, Dim, SpaceDim)                                                 \
  template class ProductSpace<T, Dim, SpaceDim>;                                                \
  template class ProductValues<T, Dim, SpaceDim>;                                               \
  template Matrix<T> node_values<T, Dim, SpaceDim>(const ProductSpace<T, Dim, SpaceDim>&, int, \
                                                   detail::NonDeduced<Eigen::Ref<const Vector<T>>>);
FE_FOR_EACH_SPACE(FE_INSTANTIATE_PRODUCT)
#undef FE_INSTANTIATE_PRODUCT

#define FE_INSTANTIATE_TRACE(T, Dim, EDim, SpaceDim)                                                      \
  template Eigen::SparseMatrix<T> trace_matrix<T, Dim, EDim, SpaceDim>(                                  \
      const FunctionSpace<T, Dim, SpaceDim>&, const FunctionSpace<T, EDim, SpaceDim>&,                    \
      const DerivedMesh<T, EDim, SpaceDim>&);
FE_FOR_EACH_TRACE(FE_INSTANTIATE_TRACE)
#undef FE_INSTANTIATE_TRACE

}  // namespace fe
