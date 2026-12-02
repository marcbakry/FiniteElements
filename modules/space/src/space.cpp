// Non-template code of module 3.

#include <stdexcept>
#include <string>

#include "fe/elements/scalar_element.hpp"
#include "fe/elements/vector_elements.hpp"
#include "fe/space/function_space.hpp"

namespace fe::detail {

namespace {

/// DOF points of an element, in double precision.
template <int EDim>
PointMatrix<double, EDim> element_points(const ElementKey& key) {
  if constexpr (EDim >= 2) {
    if (is_hdiv(key.family)) return HdivElement<double, EDim>(key).dof_points();
    if (is_hcurl(key.family)) return HcurlElement<double, EDim>(key).dof_points();
  }
  return ScalarElement<double, EDim>(key).dof_points();
}

template <int EDim>
bool same_points(const ElementKey& a, const ElementKey& b) {
  const PointMatrix<double, EDim> x = element_points<EDim>(a);
  const PointMatrix<double, EDim> y = element_points<EDim>(b);
  return x.cols() == y.cols() && (x.cols() == 0 || (x - y).cwiseAbs().maxCoeff() <= 1e-12);
}

}  // namespace

ElementKey space_element_key(Family family, Shape shape, const Orders& orders, const ElementOptions& options) {
  ElementKey key{family, shape, orders, options};
  if (family == Family::Serendipity && shape != Shape::quadrangle && shape != Shape::hexahedron)
    key.family = Family::Lagrange;
  const NodeFamily nodes = options.nodes;
  if (!is_tensor(shape) && (nodes == NodeFamily::gauss_lobatto || nodes == NodeFamily::gauss || nodes == NodeFamily::padua))
    key.options.nodes = NodeFamily::standard;
  try {
    return normalize(key);
  } catch (const std::invalid_argument& error) {
    rethrow("", error);
  }
}

bool same_trace(const ElementKey& a, const ElementKey& b) {
  if (a == b) return true;
  if (a.family != b.family || a.shape != b.shape || a.orders != b.orders || a.options.space != b.options.space)
    return false;
  switch (dimension(a.shape)) {
    case 0:
      return true;  // the value at the vertex, whatever the points
    case 1:
      return same_points<1>(a, b);
    case 2:
      return same_points<2>(a, b);
    default:
      return false;
  }
}

void rethrow(const std::string& context, const std::invalid_argument& error) {
  std::string message = error.what();
  if (message.rfind("fe: ", 0) == 0) message.erase(0, 4);
  invalid_argument("FunctionSpace: " + context + message);
}

}  // namespace fe::detail
