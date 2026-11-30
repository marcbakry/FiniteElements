#pragma once
/// \file
/// Geometry and topology of the reference elements.
///
/// Reference elements: point; line [0,1]; triangle (0,0)-(1,0)-(0,1); quadrangle (0,0)-(1,0)-(1,1)-(0,1);
/// tetrahedron (0,0,0)-(1,0,0)-(0,1,0)-(0,0,1); hexahedron (0,0,0)-(1,0,0)-(1,1,0)-(0,1,0)-(0,0,1)-(1,0,1)-(1,1,1)-(0,1,1).
///
/// Numbering of the sub-entities, each given by its local vertices in the order that defines its orientation:
/// - simplices: reverse lexicographic order, oriented by increasing local vertex index; sub-entity i of dimension
///   Dim-1 lies opposite vertex i. Triangle edges (1,2), (0,2), (0,1); tetrahedron edges (2,3), (1,3), (1,2), (0,3),
///   (0,2), (0,1); tetrahedron faces (1,2,3), (0,2,3), (0,1,3), (0,1,2).
/// - quadrangle and hexahedron: grouped by direction, oriented along the positive axes. Quadrangle edges (0,1),
///   (3,2), (0,3), (1,2); hexahedron edges (0,1), (3,2), (4,5), (7,6), (0,3), (1,2), (4,7), (5,6), (0,4), (1,5), (3,7),
///   (2,6); hexahedron faces x=0 (0,3,7,4), x=1 (1,2,6,5), y=0 (0,1,5,4), y=1 (3,2,6,7), z=0 (0,1,2,3), z=1 (4,5,6,7).
/// - on every shape, the edges of a face keep the orientation they have in the parent element.

#include <tuple>
#include <vector>

#include "fe/reference/config.hpp"
#include "fe/reference/shape.hpp"
#include "fe/reference/types.hpp"

namespace fe {

/// Affine map x = origin + jacobian * xi from a reference element of dimension EDim into dimension Dim.
/// The columns of the Jacobian are the unnormalised tangents (edge vectors).
template <class T, int Dim, int EDim>
struct AffineMap {
  Eigen::Matrix<T, Dim, 1> origin;
  Eigen::Matrix<T, Dim, EDim> jacobian;
};

template <class T, int Dim>
class ReferenceElement;

/// Shared instance of a reference element. Throws std::invalid_argument if dimension(shape) != Dim.
template <class T, int Dim>
const ReferenceElement<T, Dim>& reference_element(Shape shape);

/// Geometry and topology of one reference element. One immutable instance exists per shape (see
/// reference_element()); it cannot be copied.
template <class T, int Dim>
class ReferenceElement {
  static_assert(Dim >= 0 && Dim <= 3, "ReferenceElement: Dim must be between 0 and 3");

 public:
  /// A point or a vector of the reference element.
  using Point = Eigen::Matrix<T, Dim, 1>;

  ReferenceElement(const ReferenceElement&) = delete;
  ReferenceElement& operator=(const ReferenceElement&) = delete;

  /// Shape of the element.
  Shape shape() const noexcept { return shape_; }

  // --- topology ---

  /// Number of sub-entities of dimension entity_dim (0 to Dim); the element itself is the only one of dimension Dim.
  int num_entities(int entity_dim) const noexcept;
  /// Shape of sub-entity (entity_dim, index).
  Shape entity_shape(int entity_dim, int index) const noexcept;
  /// Local vertices of sub-entity (entity_dim, index), in the order that defines its orientation.
  Indices entity_vertices(int entity_dim, int index) const noexcept;

  // --- geometry ---

  /// Vertex coordinates, Dim x num_vertices.
  const PointMatrix<T, Dim>& vertices() const noexcept { return vertices_; }
  /// Length, area or volume (1 for the point).
  T measure() const noexcept { return measure_; }
  /// Centroid (mean of the vertices).
  const Point& centroid() const noexcept { return centroid_; }
  /// True if x is inside the element, up to `tolerance` on the barycentric coordinates (simplices) or on the
  /// coordinates (quadrangle, hexahedron).
  bool contains(const Point& x, T tolerance) const;
  /// Simplices only (std::invalid_argument otherwise): barycentric coordinates of the points x, written into
  /// lambda, (Dim+1) x n. lambda_i(vertex j) = delta_ij, so lambda_i = 0 on sub-entity i of dimension Dim-1.
  void barycentric(PointsIn<T, Dim> x, MatrixOut<T> lambda) const;
  /// Map from the reference element of sub-entity (EDim, index) onto that sub-entity.
  template <int EDim>
  const AffineMap<T, Dim, EDim>& entity_map(int index) const;
  /// Unit outward normal of a facet (sub-entity of dimension Dim-1).
  const Point& outward_normal(int facet) const;
  /// Normal given by the facet's own orientation, scaled by the facet measure (used by the degrees of freedom).
  /// With the facet's tangents t1, ... (columns of its entity map), (n, t1, ...) is positively oriented, so n may
  /// point inwards.
  const Point& facet_normal(int facet) const;

  // --- symmetry group ---

  /// Order of the symmetry group: 1, 2, 6, 8, 24 or 48.
  int num_symmetries() const noexcept;
  /// Image of each vertex under symmetry s; s = 0 is the identity.
  Indices symmetry(int s) const noexcept;
  /// Affine map of symmetry s: it maps vertex j to vertex symmetry(s)[j].
  const AffineMap<T, Dim, Dim>& symmetry_map(int s) const;

 private:
  explicit ReferenceElement(Shape shape);
  template <class U, int D>
  friend const ReferenceElement<U, D>& reference_element(Shape shape);

  template <int EDim>
  void build_entity_maps();
  void build_normals();

  Shape shape_;
  PointMatrix<T, Dim> vertices_;
  T measure_;
  Point centroid_;
  std::tuple<std::vector<AffineMap<T, Dim, 0>>, std::vector<AffineMap<T, Dim, 1>>, std::vector<AffineMap<T, Dim, 2>>,
             std::vector<AffineMap<T, Dim, 3>>>
      entity_maps_;
  std::vector<Point> outward_normals_;
  std::vector<Point> facet_normals_;
  std::vector<AffineMap<T, Dim, Dim>> symmetry_maps_;
};

}  // namespace fe

#include "fe/reference/detail/reference_element_impl.hpp"

#if FE_EXTERN_TEMPLATES
namespace fe {
#define FE_DECLARE_REFERENCE_ELEMENT(T, Dim)     \
  extern template class ReferenceElement<T, Dim>; \
  extern template const ReferenceElement<T, Dim>& reference_element<T, Dim>(Shape);
FE_FOR_EACH_SCALAR_AND_DIM(FE_DECLARE_REFERENCE_ELEMENT)
#undef FE_DECLARE_REFERENCE_ELEMENT
}  // namespace fe
#endif
