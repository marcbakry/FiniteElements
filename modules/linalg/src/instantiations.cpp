// Precompiled instantiations of module linalg for float, double, std::complex<float> and std::complex<double>
// (compiled when FE_PRECOMPILED is ON).
#define FE_INSTANTIATION_UNIT

#include "fe/linalg/block_matrix.hpp"
#include "fe/linalg/decomposition.hpp"
#include "fe/linalg/dense_matrix.hpp"
#include "fe/linalg/generator.hpp"
#include "fe/linalg/hmatrix.hpp"

namespace fe {

#define FE_INSTANTIATE_CLUSTER_TREE(T) template class ClusterTree<T>;
FE_FOR_EACH_SCALAR(FE_INSTANTIATE_CLUSTER_TREE)
#undef FE_INSTANTIATE_CLUSTER_TREE

#define FE_INSTANTIATE_LINALG(S)                                                                                \
  template class MatrixGenerator<S>;                                                                            \
  template class DenseMatrix<S>;                                                                                \
  template void add<S>(detail::undeduced_t<S>, const DenseMatrix<S>&, DenseMatrix<S>&, const MatrixOptions&); \
  template class HMatrix<S>;                                                                                    \
  template void add<S>(detail::undeduced_t<S>, const HMatrix<S>&, HMatrix<S>&, const MatrixOptions&);           \
  template void multiply<S>(detail::undeduced_t<S>, const HMatrix<S>&, const HMatrix<S>&, detail::undeduced_t<S>, \
                            HMatrix<S>&, const MatrixOptions&);                                                 \
  template Eigen::SparseMatrix<S> dense_leaves<S>(const HMatrix<S>&, int);                                      \
  template class detail::DenseFactors<S>;                                                                       \
  template class BlockMatrix<S>;                                                                                \
  template void add<S>(detail::undeduced_t<S>, const BlockMatrix<S>&, BlockMatrix<S>&, const MatrixOptions&); \
  template class detail::BlockFactors<S>;                                                                       \
  template class detail::HFactors<S>;                                                                           \
  template class Decomposition<S>;
FE_FOR_EACH_SCALAR(FE_INSTANTIATE_LINALG)
FE_FOR_EACH_COMPLEX(FE_INSTANTIATE_LINALG)
#undef FE_INSTANTIATE_LINALG

}  // namespace fe
