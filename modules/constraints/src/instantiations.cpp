// Precompiled instantiations of module 4 for float, double, std::complex<float> and std::complex<double> (compiled when
// FE_PRECOMPILED is ON).
#define FE_INSTANTIATION_UNIT

#include "fe/constraints/affine_constraints.hpp"
#include "fe/constraints/linear_system.hpp"

namespace fe {

#define FE_INSTANTIATE_CONSTRAINTS(T)                                                                         \
  template class AffineConstraints<T>;                                                                        \
  template Matrix<T> reduce<T>(const AffineConstraints<T>&, detail::NoDeduction<Eigen::Ref<const Matrix<T>>>); \
  template void reduce_rhs<T>(const AffineConstraints<T>&, detail::NoDeduction<Eigen::Ref<const Matrix<T>>>,   \
                              detail::NoDeduction<Eigen::Ref<const Matrix<T>>>, detail::NoDeduction<MatrixOut<T>>); \
  template Matrix<T> reduce_rhs<T>(const AffineConstraints<T>&, detail::NoDeduction<Eigen::Ref<const Matrix<T>>>, \
                                   detail::NoDeduction<Eigen::Ref<const Matrix<T>>>);                          \
  template void expand<T>(const AffineConstraints<T>&, detail::NoDeduction<Eigen::Ref<const Matrix<T>>>,       \
                          detail::NoDeduction<MatrixOut<T>>);                                                  \
  template Matrix<T> expand<T>(const AffineConstraints<T>&, detail::NoDeduction<Eigen::Ref<const Matrix<T>>>); \
  template void eliminate<T>(const AffineConstraints<T>&, detail::NoDeduction<MatrixOut<T>>,                  \
                             detail::NoDeduction<MatrixOut<T>>);                                               \
  template void distribute<T>(const AffineConstraints<T>&, detail::NoDeduction<MatrixOut<T>>);
FE_FOR_EACH_SCALAR(FE_INSTANTIATE_CONSTRAINTS)
FE_FOR_EACH_COMPLEX(FE_INSTANTIATE_CONSTRAINTS)
#undef FE_INSTANTIATE_CONSTRAINTS

#define FE_INSTANTIATE_LINEAR_SYSTEM_SPARSE(T) FE_LINEAR_SYSTEM_SPARSE(, T)
FE_FOR_EACH_SCALAR(FE_INSTANTIATE_LINEAR_SYSTEM_SPARSE)
FE_FOR_EACH_COMPLEX(FE_INSTANTIATE_LINEAR_SYSTEM_SPARSE)
#undef FE_INSTANTIATE_LINEAR_SYSTEM_SPARSE

}  // namespace fe
