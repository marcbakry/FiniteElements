#include "fe/elements/family.hpp"

#include <algorithm>
#include <array>
#include <string>

namespace fe {
namespace {

using detail::has_points;
using detail::is_scalar;
using detail::is_tensor;

bool second_family(Family f) {
  return f == Family::BDM || f == Family::BDM_points || f == Family::N2 || f == Family::N2_points;
}

/// DG_points with the total-degree space on a quadrangle or a hexahedron: only the Padua-based points.
bool padua_space(Family f, Shape s, PolynomialSpace space) {
  return f == Family::DG_points && (s == Shape::quadrangle || s == Shape::hexahedron) &&
         space == PolynomialSpace::total_degree;
}

NodeFamily default_nodes(Family f, bool padua) {
  if (padua) return NodeFamily::padua;
  switch (f) {
    case Family::Lagrange:
    case Family::Serendipity:
    case Family::BDM_points:
    case Family::N2_points:
      return NodeFamily::equispaced;
    default:
      return NodeFamily::equispaced_open;
  }
}

bool allowed_nodes(Family f, Shape s, bool padua, NodeFamily nodes) {
  if (padua || nodes == NodeFamily::padua) return padua && nodes == NodeFamily::padua;
  const bool tensor = is_tensor(s) || s == Shape::point;
  switch (f) {
    case Family::Lagrange:
    case Family::Serendipity:
      return nodes == NodeFamily::equispaced || (nodes == NodeFamily::gauss_lobatto && tensor);
    case Family::DG_points:
      return nodes == NodeFamily::equispaced || nodes == NodeFamily::equispaced_open ||
             ((nodes == NodeFamily::gauss_lobatto || nodes == NodeFamily::gauss) && tensor);
    case Family::RT_points:
    case Family::N1_points:
      return nodes == NodeFamily::equispaced_open || (nodes == NodeFamily::gauss && is_tensor(s));
    case Family::BDM_points:
    case Family::N2_points:
      return nodes == NodeFamily::equispaced;
    default:
      return false;
  }
}

const char* node_name(NodeFamily n) {
  switch (n) {
    case NodeFamily::standard:
      return "standard";
    case NodeFamily::equispaced:
      return "equispaced";
    case NodeFamily::equispaced_open:
      return "equispaced_open";
    case NodeFamily::gauss_lobatto:
      return "gauss_lobatto";
    case NodeFamily::gauss:
      return "gauss";
    default:
      return "padua";
  }
}

}  // namespace

bool operator==(const ElementOptions& a, const ElementOptions& b) noexcept {
  return a.nodes == b.nodes && a.space == b.space;
}
bool operator!=(const ElementOptions& a, const ElementOptions& b) noexcept { return !(a == b); }
bool operator==(const ElementKey& a, const ElementKey& b) noexcept {
  return a.family == b.family && a.shape == b.shape && a.orders == b.orders && a.options == b.options;
}
bool operator!=(const ElementKey& a, const ElementKey& b) noexcept { return !(a == b); }

ElementKey normalize(const ElementKey& key) {
  const Family f = key.family;
  const Shape s = key.shape;
  const int dim = dimension(s);
  const std::string where = std::string(detail::name(f)) + " on the " + detail::name(s) + ": ";

  if ((s == Shape::prism || s == Shape::pyramid) && !is_scalar(f))
    detail::invalid_argument(where + "vector families are not available on prisms and pyramids");
  if (!is_scalar(f) && dim < 2) detail::invalid_argument(where + "vector families exist in 2D and 3D only");
  if (f == Family::Serendipity && s != Shape::quadrangle && s != Shape::hexahedron)
    detail::invalid_argument(where + "serendipity elements exist on the quadrangle and the hexahedron only (elsewhere "
                                     "the space is P_p: use Lagrange)");

  // Orders
  const Orders& orders = key.orders;
  if (orders.size() != 1 && orders.size() != dim) detail::invalid_argument(where + "give one order, or one per direction");
  std::array<int, 3> p{orders[0], orders[0], orders[0]};
  for (int d = 0; d < dim; ++d) p[static_cast<std::size_t>(d)] = orders[d];
  const int minimum = detail::is_h1(f) || second_family(f) ? 1 : 0;
  for (int d = 0; d < std::max(dim, 1); ++d)
    if (p[static_cast<std::size_t>(d)] < minimum)
      detail::invalid_argument(where + "the order must be at least " + std::to_string(minimum));
  const bool anisotropic = !orders.isotropic();

  // Polynomial space
  PolynomialSpace space = key.options.space;
  if (f == Family::DG || f == Family::DG_points) {
    // Prism and pyramid: the tensor space (the space of Lagrange) or P_p.
    if (!is_tensor(s) && s != Shape::prism && s != Shape::pyramid) space = PolynomialSpace::total_degree;
    if (s == Shape::line) space = PolynomialSpace::tensor;
  } else {
    // BDM, N2 and serendipity are not tensor-product spaces; their key keeps total_degree.
    const bool tensor_space =
        (is_tensor(s) || s == Shape::prism || s == Shape::pyramid) && !second_family(f) && f != Family::Serendipity;
    space = tensor_space ? PolynomialSpace::tensor : PolynomialSpace::total_degree;
  }
  if (anisotropic && !(is_tensor(s) && space == PolynomialSpace::tensor))
    detail::invalid_argument(where + "different orders per direction need the tensor space of a quadrangle or a hexahedron");

  // Points
  NodeFamily nodes = key.options.nodes;
  if (!has_points(f)) {
    if (nodes != NodeFamily::standard) detail::invalid_argument(where + "this family has no points");
  } else {
    const bool padua = padua_space(f, s, space);
    if (nodes == NodeFamily::standard) nodes = default_nodes(f, padua);
    if (!allowed_nodes(f, s, padua, nodes))
      detail::invalid_argument(where + "the node family " + node_name(nodes) + " is not available");
    if (nodes == NodeFamily::gauss_lobatto)
      for (int d = 0; d < dim; ++d)
        if (p[static_cast<std::size_t>(d)] < 1) detail::invalid_argument(where + "Gauss-Lobatto nodes need an order of at least 1");
  }

  Orders normalized = p[0];
  if (anisotropic) normalized = dim == 2 ? Orders{p[0], p[1]} : Orders{p[0], p[1], p[2]};
  return ElementKey{f, s, normalized, ElementOptions{nodes, space}};
}

namespace detail {

const char* name(Family family) noexcept {
  switch (family) {
    case Family::Lagrange:
      return "Lagrange";
    case Family::Serendipity:
      return "Serendipity";
    case Family::DG:
      return "DG";
    case Family::DG_points:
      return "DG_points";
    case Family::RT:
      return "RT";
    case Family::RT_points:
      return "RT_points";
    case Family::BDM:
      return "BDM";
    case Family::BDM_points:
      return "BDM_points";
    case Family::N1:
      return "N1";
    case Family::N1_points:
      return "N1_points";
    case Family::N2:
      return "N2";
    default:
      return "N2_points";
  }
}

std::size_t hash(const ElementKey& key) noexcept {
  std::size_t h = static_cast<std::size_t>(key.family);
  const auto mix = [&h](std::size_t v) { h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); };
  mix(static_cast<std::size_t>(key.shape));
  mix(static_cast<std::size_t>(key.orders.size()));
  for (int d = 0; d < key.orders.size(); ++d) mix(static_cast<std::size_t>(key.orders[d]));
  mix(static_cast<std::size_t>(key.options.nodes));
  mix(static_cast<std::size_t>(key.options.space));
  return h;
}

}  // namespace detail
}  // namespace fe
