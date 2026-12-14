// Precompiled instantiations of module linalg for float, double, std::complex<float> and std::complex<double>
// (compiled when FE_PRECOMPILED is ON).
#define FE_INSTANTIATION_UNIT

#include "fe/linalg/block_matrix.hpp"
#include "fe/linalg/decomposition.hpp"
#include "fe/linalg/dense_matrix.hpp"
#include "fe/linalg/generator.hpp"

namespace fe {

#define FE_INSTANTIATE_LINALG(S)                                                                                \
  template class MatrixGenerator<S>;                                                                            \
  template class DenseMatrix<S>;                                                                                \
  template void add<S>(detail::undeduced_t<S>, const DenseMatrix<S>&, DenseMatrix<S>&, const MatrixOptions&); \
  template class detail::DenseFactors<S>;                                                                       \
  template class BlockMatrix<S>;                                                                                \
  template void add<S>(detail::undeduced_t<S>, const BlockMatrix<S>&, BlockMatrix<S>&, const MatrixOptions&); \
  template class detail::BlockFactors<S>;                                                                       \
  template class Decomposition<S>;
FE_FOR_EACH_SCALAR(FE_INSTANTIATE_LINALG)
FE_FOR_EACH_COMPLEX(FE_INSTANTIATE_LINALG)
#undef FE_INSTANTIATE_LINALG

}  // namespace fe
