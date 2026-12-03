#pragma once
/// \file
/// Families of finite elements, element keys and traces.
///
/// An element is described by four things, all given when it is constructed: its class (what can be evaluated, and
/// the dimension), its family (the space and its degrees of freedom, on every shape), its shape (the reference
/// element) and its orders and options (degrees and points).

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include "fe/reference/polynomials.hpp"
#include "fe/reference/shape.hpp"
#include "fe/reference/types.hpp"

namespace fe {

/// Families of finite elements. The plain name has integral degrees of freedom (mean values against orthonormal
/// polynomials); the suffix _points has point-value degrees of freedom.
/// On hexahedra, BDM and N2 are the serendipity spaces S_k Lambda^2 and S_k Lambda^1 of Arnold and Awanou (2014).
enum class Family : std::uint8_t {
  Lagrange,                        ///< H1 (point values by definition), degree p >= 1
  Serendipity,                     ///< H1 on the quadrangle and the hexahedron (Arnold-Awanou 2011): polynomials of
                                   ///< superlinear degree <= p, point values, degree p >= 1
  DG, DG_points,                   ///< L2: orthonormal modal / discontinuous Lagrange, degree p >= 0
  RT, RT_points, BDM, BDM_points,  ///< H(div): Raviart-Thomas (k >= 0), Brezzi-Douglas-Marini (k >= 1)
  N1, N1_points, N2, N2_points     ///< H(curl): Nedelec first kind (k >= 0), second kind (k >= 1)
};

/// Points used by Lagrange and by the point versions.
enum class NodeFamily : std::uint8_t {
  standard,         ///< default of the family (the points of the simplices, used on every shape for mixed meshes);
                    ///< replaced by its explicit value when the element is built
  equispaced,       ///< closed lattice, vertices included: default of Lagrange, BDM_points, N2_points
  equispaced_open,  ///< open lattice (Graglia-Wilton-Peterson points on edges): default of DG_points, RT_points,
                    ///< N1_points
  gauss_lobatto,    ///< line, quadrangle, hexahedron
  gauss,            ///< line, quadrangle, hexahedron: DG_points, RT_points, N1_points (closed direction:
                    ///< Gauss-Lobatto)
  padua             ///< total-degree space P_p on the quadrangle and the hexahedron: Padua points on the quadrangle,
                    ///< Leja-layered Padua points on the hexahedron; default and only choice of DG_points there
};

/// Map from the reference element to a physical element.
enum class MapType : std::uint8_t {
  identity,             ///< Lagrange, DG
  covariant_piola,      ///< H(curl)
  contravariant_piola,  ///< H(div)
  l2_piola              ///< used by the global space (project 3) for DG paired with an H(div) element
};

/// Options of an element.
struct ElementOptions {
  NodeFamily nodes = NodeFamily::standard;
  PolynomialSpace space = PolynomialSpace::tensor;  ///< DG on quadrangle/hexahedron: Q_p or P_p; on the prism and the
                                                    ///< pyramid: the space of Lagrange or P_p (simplices: P_p)
};

/// Complete description of an element, and key of the element cache (comparable, hashable).
/// Keys are normalised when an element is built: `standard` nodes become the family's explicit default, and
/// simplices always use the total-degree space, so that equal elements have equal keys. Families without points
/// (DG, RT, BDM, N1, N2) keep `standard`. On the prism and the pyramid, only Lagrange, DG and DG_points exist, with
/// one order and the equispaced points (closed, or open for DG_points); Lagrange uses the tensor space there, which is
/// P_p of the triangle times P_p of the line on the prism and the rational space of Bergot, Cohen and Durufle on the
/// pyramid. Its functions have no second derivatives at the apex (std::invalid_argument).
struct ElementKey {
  Family family;
  Shape shape;
  Orders orders;  ///< degree p (Lagrange, DG, BDM, N2) or index k (RT, N1)
  ElementOptions options;
};

/// Trace of an element on one of its sub-entities.
struct Trace {
  ElementKey element;     ///< element on the sub-entity's reference element, with explicit points
  std::vector<int> dofs;  ///< volume DOFs that give the trace DOFs, in the trace element's order;
                          ///< every other basis function has a zero trace (restriction = selection)
};

bool operator==(const ElementOptions& a, const ElementOptions& b) noexcept;
bool operator!=(const ElementOptions& a, const ElementOptions& b) noexcept;
bool operator==(const ElementKey& a, const ElementKey& b) noexcept;
bool operator!=(const ElementKey& a, const ElementKey& b) noexcept;

/// Normalised key (see ElementKey). Throws std::invalid_argument for an invalid family, shape, order or option.
ElementKey normalize(const ElementKey& key);

namespace detail {

/// Name of a family, for messages.
const char* name(Family family) noexcept;

/// Hash of a key.
std::size_t hash(const ElementKey& key) noexcept;

/// Classes of families.
constexpr bool is_scalar(Family f) noexcept {
  return f == Family::Lagrange || f == Family::Serendipity || f == Family::DG || f == Family::DG_points;
}
/// H1 families: point values at the vertices, conforming traces.
constexpr bool is_h1(Family f) noexcept { return f == Family::Lagrange || f == Family::Serendipity; }
constexpr bool is_hdiv(Family f) noexcept {
  return f == Family::RT || f == Family::RT_points || f == Family::BDM || f == Family::BDM_points;
}
constexpr bool is_hcurl(Family f) noexcept {
  return f == Family::N1 || f == Family::N1_points || f == Family::N2 || f == Family::N2_points;
}
/// True for the families whose degrees of freedom are point values.
constexpr bool has_points(Family f) noexcept {
  return f == Family::Lagrange || f == Family::Serendipity || f == Family::DG_points || f == Family::RT_points ||
         f == Family::BDM_points || f == Family::N1_points || f == Family::N2_points;
}

}  // namespace detail
}  // namespace fe

namespace std {
template <>
struct hash<fe::ElementKey> {
  std::size_t operator()(const fe::ElementKey& key) const noexcept { return fe::detail::hash(key); }
};
}  // namespace std
