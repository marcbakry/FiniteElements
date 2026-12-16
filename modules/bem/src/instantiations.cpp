// Precompiled instantiations of module bem (compiled when FE_PRECOMPILED is ON): the media for the four scalars, the
// built-in kernels for float and double in 2D and 3D, the operators, the potentials and their assembly for the models with the built-in
// media, with real and complex scalars, the loop-star decompositions and the sources for float and double, and the
// formulations for the built-in media.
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
                                                 HMatrix<S>&, const MatrixOptions&);                  \
  template void assemble<S, BemModel<T, DIM, M>>(const BoundaryOperator<S, BemModel<T, DIM, M>>&,      \
                                                 BlockMatrix<S>&, const std::vector<Format>&, const MatrixOptions&); \
  template std::shared_ptr<const MatrixGenerator<S>> block_generator<S, BemModel<T, DIM, M>>(          \
      const BoundaryOperator<S, BemModel<T, DIM, M>>&, int, int);
FE_FOR_EACH_BEM_OPERATOR(FE_INSTANTIATE_BEM_OPERATOR)
#undef FE_INSTANTIATE_BEM_OPERATOR

#define FE_INSTANTIATE_POTENTIAL(S, T, DIM, M)                                                                    \
  template class Potential<S, BemModel<T, DIM, M>>;                                                               \
  template void evaluate<S, BemModel<T, DIM, M>>(const Potential<S, BemModel<T, DIM, M>>&, PointsIn<T, DIM>,      \
                                                 Eigen::Ref<const Matrix<S>>, MatrixOut<S>, const EvaluationOptions&);
FE_FOR_EACH_BEM_OPERATOR(FE_INSTANTIATE_POTENTIAL)
#undef FE_INSTANTIATE_POTENTIAL
#define FE_INSTANTIATE_LOCATE(T, M)                                                                               \
  template std::vector<int> locate_media<BemModel<T, 2, M>>(const BemModel<T, 2, M>&, PointsIn<T, 2>,             \
                                                            const EvaluationOptions&);                            \
  template std::vector<int> locate_media<BemModel<T, 3, M>>(const BemModel<T, 3, M>&, PointsIn<T, 3>,             \
                                                            const EvaluationOptions&);
FE_FOR_EACH_WAVE_MEDIUM(FE_INSTANTIATE_LOCATE)
#undef FE_INSTANTIATE_LOCATE

#define FE_INSTANTIATE_LOOP_STAR(T) template LoopStar<T> loop_star<T>(const FunctionSpace<T, 2, 3>&);
FE_FOR_EACH_SCALAR(FE_INSTANTIATE_LOOP_STAR)
#undef FE_INSTANTIATE_LOOP_STAR

#define FE_INSTANTIATE_SOURCES(T)              \
  template class AcousticPlaneWave<T, 2>;      \
  template class AcousticPlaneWave<T, 3>;      \
  template class AcousticPointSource<T, 2>;    \
  template class AcousticPointSource<T, 3>;    \
  template class ElectromagneticPlaneWave<T>;  \
  template class ElectricDipole<T>;
FE_FOR_EACH_SCALAR(FE_INSTANTIATE_SOURCES)
#undef FE_INSTANTIATE_SOURCES

#define FE_INSTANTIATE_FORMULATIONS(T, M)               \
  template class AcousticFormulation<BemModel<T, 2, M>>; \
  template class AcousticFormulation<BemModel<T, 3, M>>; \
  template class MaxwellFormulation<BemModel<T, 3, M>>;
FE_FOR_EACH_WAVE_MEDIUM(FE_INSTANTIATE_FORMULATIONS)
#undef FE_INSTANTIATE_FORMULATIONS

}  // namespace fe
