// Precompiled instantiations of module bem (compiled when FE_PRECOMPILED is ON): the media for the four scalars, the
// built-in kernels for float and double in 2D and 3D, the operators and their assembly for the models with the built-in
// media, with real and complex scalars, and the loop-star decompositions for float and double.
#define FE_INSTANTIATION_UNIT

#include "fe/bem/bem.hpp"

namespace fe {

#define FE_INSTANTIATE_MEDIUM(S) template class Medium<S>;
FE_FOR_EACH_SCALAR(FE_INSTANTIATE_MEDIUM)
FE_FOR_EACH_COMPLEX(FE_INSTANTIATE_MEDIUM)
#undef FE_INSTANTIATE_MEDIUM

#define FE_INSTANTIATE_KERNELS(T) \
  template class Laplace<T, 2>;   \
  template class Laplace<T, 3>;   \
  template class Helmholtz<T, 2>; \
  template class Helmholtz<T, 3>; \
  template class ModifiedHelmholtz<T, 2>; \
  template class ModifiedHelmholtz<T, 3>; \
  template class Lame<T, 2>; \
  template class Lame<T, 3>; \
  template class Stokes<T, 2>; \
  template class Stokes<T, 3>; \
  template class Navier<T, 2>; \
  template class Navier<T, 3>; \
  template class Maxwell<T>;
FE_FOR_EACH_SCALAR(FE_INSTANTIATE_KERNELS)
#undef FE_INSTANTIATE_KERNELS

#define FE_INSTANTIATE_BEM_OPERATOR(S, T, DIM, M)                                                      \
  template class BoundaryOperator<S, BemModel<T, DIM, M>>;                                              \
  template void assemble<S, BemModel<T, DIM, M>>(const BoundaryOperator<S, BemModel<T, DIM, M>>&, Matrix<S>&, \
                                                 const MatrixOptions&);                                \
  template void assemble<S, BemModel<T, DIM, M>>(const BoundaryOperator<S, BemModel<T, DIM, M>>&,      \
                                                 DenseMatrix<S>&, const MatrixOptions&);              \
  template void assemble<S, BemModel<T, DIM, M>>(const BoundaryOperator<S, BemModel<T, DIM, M>>&,      \
                                                 BlockMatrix<S>&, const std::vector<Format>&, const MatrixOptions&);
FE_FOR_EACH_BEM_OPERATOR(FE_INSTANTIATE_BEM_OPERATOR)
#undef FE_INSTANTIATE_BEM_OPERATOR

#define FE_INSTANTIATE_LOOP_STAR(T) template LoopStar<T> loop_star<T>(const FunctionSpace<T, 2, 3>&);
FE_FOR_EACH_SCALAR(FE_INSTANTIATE_LOOP_STAR)
#undef FE_INSTANTIATE_LOOP_STAR

}  // namespace fe
