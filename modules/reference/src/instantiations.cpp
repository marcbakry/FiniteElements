// Precompiled float and double instantiations of module 0 (compiled when FE_PRECOMPILED is ON).
#define FE_INSTANTIATION_UNIT

#include "fe/reference/orientation.hpp"
#include "fe/reference/polynomials.hpp"
#include "fe/reference/quadrature.hpp"
#include "fe/reference/reference_element.hpp"

namespace fe {

#define FE_INSTANTIATE_DIM(T, Dim)                                                                               \
  template class ReferenceElement<T, Dim>;                                                                       \
  template const ReferenceElement<T, Dim>& reference_element<T, Dim>(Shape);                                     \
  template void orthonormal_polynomials<T, Dim>(Shape, Orders, PolynomialSpace, PointsIn<T, Dim>, MatrixOut<T>, \
                                                int);                                                            \
  template class QuadratureRule<T, Dim>;                                                                         \
  template const QuadratureRule<T, Dim>& quadrature<T, Dim>(Shape, Orders, QuadratureFamily);                    \
  template const QuadratureRule<T, Dim>& entity_quadrature<T, Dim>(Shape, int, int, Orders, QuadratureFamily);
FE_FOR_EACH_SCALAR_AND_DIM(FE_INSTANTIATE_DIM)
#undef FE_INSTANTIATE_DIM

#define FE_INSTANTIATE_SCALAR(T)                                                     \
  template void jacobi<T>(int, T, T, Eigen::Ref<const Vector<T>>, MatrixOut<T>, int); \
  template void gauss_jacobi<T>(int, T, T, Vector<T>&, Vector<T>&);                    \
  template void gauss_lobatto_jacobi<T>(int, T, T, Vector<T>&, Vector<T>&);            \
  template const AffineMap<T, 0, 0>& orientation_map<T, 0>(Shape, int);               \
  template const AffineMap<T, 1, 1>& orientation_map<T, 1>(Shape, int);               \
  template const AffineMap<T, 2, 2>& orientation_map<T, 2>(Shape, int);
FE_FOR_EACH_SCALAR(FE_INSTANTIATE_SCALAR)
#undef FE_INSTANTIATE_SCALAR

}  // namespace fe
