// Precompiled float and double instantiations of module 1 (compiled when FE_PRECOMPILED is ON).
#define FE_INSTANTIATION_UNIT

#include "fe/elements/derivative_matrix.hpp"
#include "fe/elements/scalar_element.hpp"
#include "fe/elements/vector_elements.hpp"

namespace fe {

#define FE_INSTANTIATE_ELEMENT(T, Dim)                                                                           \
  template std::shared_ptr<const detail::ElementData<T, Dim>> detail::element_data<T, Dim>(const ElementKey&); \
  template class FiniteElement<T, Dim>;                                                                         \
  template class ScalarElement<T, Dim>;
FE_FOR_EACH_SCALAR_AND_DIM(FE_INSTANTIATE_ELEMENT)
#undef FE_INSTANTIATE_ELEMENT

#define FE_INSTANTIATE_VECTOR_ELEMENT(T, Dim)                                                                       \
  template class HdivElement<T, Dim>;                                                                            \
  template class HcurlElement<T, Dim>;                                                                           \
  template Matrix<T> derivative_matrix<T, Dim>(const ScalarElement<T, Dim>&, const HcurlElement<T, Dim>&); \
  template Matrix<T> derivative_matrix<T, Dim>(const HdivElement<T, Dim>&, const ScalarElement<T, Dim>&);
FE_INSTANTIATE_VECTOR_ELEMENT(float, 2)
FE_INSTANTIATE_VECTOR_ELEMENT(float, 3)
FE_INSTANTIATE_VECTOR_ELEMENT(double, 2)
FE_INSTANTIATE_VECTOR_ELEMENT(double, 3)
#undef FE_INSTANTIATE_VECTOR_ELEMENT

#define FE_INSTANTIATE_CURLS(T)                                                                     \
  template Matrix<T> derivative_matrix<T>(const ScalarElement<T, 2>&, const HdivElement<T, 2>&);  \
  template Matrix<T> derivative_matrix<T>(const HcurlElement<T, 2>&, const ScalarElement<T, 2>&); \
  template Matrix<T> derivative_matrix<T>(const HcurlElement<T, 3>&, const HdivElement<T, 3>&);
FE_FOR_EACH_SCALAR(FE_INSTANTIATE_CURLS)
#undef FE_INSTANTIATE_CURLS

}  // namespace fe
