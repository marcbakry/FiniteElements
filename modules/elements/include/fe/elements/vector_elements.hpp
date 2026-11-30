#pragma once
/// \file
/// Vector elements: H(div) (RT, RT_points, BDM, BDM_points) and H(curl) (N1, N1_points, N2, N2_points).

#include "fe/elements/finite_element.hpp"

namespace fe {

/// RT, RT_points, BDM, BDM_points (Dim = 2 or 3). Values size x (Dim*n), column Dim*q + a for component a at point
/// q; divergences size x n.
template <class T, int Dim>
class HdivElement final : public FiniteElement<T, Dim> {
  static_assert(Dim == 2 || Dim == 3, "HdivElement: Dim must be 2 or 3");

 public:
  /// Throws std::invalid_argument for an invalid key or a family that is not H(div).
  HdivElement(Family family, Shape shape, Orders orders, ElementOptions options = {})
      : HdivElement(ElementKey{family, shape, orders, options}) {}
  explicit HdivElement(const ElementKey& key) : FiniteElement<T, Dim>(checked(key)) {}

  /// Unnormalised direction of each DOF (scaled normals on facets; zero for the interior moments of BDM, whose test
  /// functions have no single direction): Dim x size().
  const PointMatrix<T, Dim>& dof_directions() const noexcept { return this->data_->dof_directions; }

  void bf(PointsIn<T, Dim> x, MatrixOut<T> out) const { this->data_->evaluate(detail::Quantity::value, 0, x, out); }
  void div_bf(PointsIn<T, Dim> x, MatrixOut<T> out) const {
    this->data_->evaluate(detail::Quantity::divergence, 0, x, out);
  }

  Matrix<T> bf(PointsIn<T, Dim> x) const {
    Matrix<T> out(this->size(), Dim * x.cols());
    bf(x, out);
    return out;
  }
  Matrix<T> div_bf(PointsIn<T, Dim> x) const {
    Matrix<T> out(this->size(), x.cols());
    div_bf(x, out);
    return out;
  }

 private:
  static const ElementKey& checked(const ElementKey& key) {
    if (!detail::is_hdiv(key.family))
      detail::invalid_argument(std::string("HdivElement: ") + detail::name(key.family) + " is not an H(div) family");
    return key;
  }
};

/// N1, N1_points, N2, N2_points (Dim = 2 or 3). Values size x (Dim*n); curls size x n in 2D (scalar curl
/// d u_y / dx - d u_x / dy), size x (3*n) in 3D.
template <class T, int Dim>
class HcurlElement final : public FiniteElement<T, Dim> {
  static_assert(Dim == 2 || Dim == 3, "HcurlElement: Dim must be 2 or 3");

 public:
  /// Throws std::invalid_argument for an invalid key or a family that is not H(curl).
  HcurlElement(Family family, Shape shape, Orders orders, ElementOptions options = {})
      : HcurlElement(ElementKey{family, shape, orders, options}) {}
  explicit HcurlElement(const ElementKey& key) : FiniteElement<T, Dim>(checked(key)) {}

  /// Unnormalised direction of each DOF (edge vectors, face tangents; zero for the interior moments of N2, whose
  /// test functions have no single direction): Dim x size().
  const PointMatrix<T, Dim>& dof_directions() const noexcept { return this->data_->dof_directions; }

  void bf(PointsIn<T, Dim> x, MatrixOut<T> out) const { this->data_->evaluate(detail::Quantity::value, 0, x, out); }
  void curl_bf(PointsIn<T, Dim> x, MatrixOut<T> out) const { this->data_->evaluate(detail::Quantity::curl, 0, x, out); }

  Matrix<T> bf(PointsIn<T, Dim> x) const {
    Matrix<T> out(this->size(), Dim * x.cols());
    bf(x, out);
    return out;
  }
  Matrix<T> curl_bf(PointsIn<T, Dim> x) const {
    Matrix<T> out(this->size(), (Dim == 3 ? 3 : 1) * x.cols());
    curl_bf(x, out);
    return out;
  }

 private:
  static const ElementKey& checked(const ElementKey& key) {
    if (!detail::is_hcurl(key.family))
      detail::invalid_argument(std::string("HcurlElement: ") + detail::name(key.family) + " is not an H(curl) family");
    return key;
  }
};

}  // namespace fe

#if FE_EXTERN_TEMPLATES
namespace fe {
extern template class HdivElement<float, 2>;
extern template class HdivElement<float, 3>;
extern template class HdivElement<double, 2>;
extern template class HdivElement<double, 3>;
extern template class HcurlElement<float, 2>;
extern template class HcurlElement<float, 3>;
extern template class HcurlElement<double, 2>;
extern template class HcurlElement<double, 3>;
}  // namespace fe
#endif
