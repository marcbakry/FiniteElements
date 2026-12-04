// Precompiled instantiations of module 5 (compiled when FE_PRECOMPILED is ON): the parts of the assembly that do not
// depend on the callables of the user, for every scalar of the matrices.
#define FE_INSTANTIATION_UNIT

#include "fe/assembly/detail/storage.hpp"

namespace fe::detail {

#define FE_INSTANTIATE_ASSEMBLY_STORAGE(Scalar)                                                                 \
  template void set_pattern<Scalar, Eigen::ColMajor, int>(Eigen::SparseMatrix<Scalar, Eigen::ColMajor, int>&, \
                                                          const SparsityPattern&, const char*);               \
  template void set_pattern<Scalar, Eigen::RowMajor, int>(Eigen::SparseMatrix<Scalar, Eigen::RowMajor, int>&, \
                                                          const SparsityPattern&, const char*);               \
  template class CompressedSink<Scalar, int>;
FE_FOR_EACH_SCALAR(FE_INSTANTIATE_ASSEMBLY_STORAGE)
FE_FOR_EACH_COMPLEX(FE_INSTANTIATE_ASSEMBLY_STORAGE)
#undef FE_INSTANTIATE_ASSEMBLY_STORAGE

}  // namespace fe::detail
