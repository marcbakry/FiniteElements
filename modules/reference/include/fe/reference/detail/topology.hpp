#pragma once
/// \file
/// Internal: topology tables of the reference elements (non-template, compiled in the library).

#include "fe/reference/shape.hpp"

namespace fe::detail {

/// Sub-entities of one dimension of a reference element.
struct EntityTable {
  int count;            ///< number of sub-entities
  const Shape* shapes;  ///< shape of each sub-entity
  const int* offsets;   ///< count + 1 offsets into `vertices`
  const int* vertices;  ///< local vertices of each sub-entity, in the order that defines its orientation
};

/// Sub-entities of dimension entity_dim (0 to dimension(shape)).
const EntityTable& entities(Shape shape, int entity_dim) noexcept;

/// Vertex coordinates (0 or 1): num_vertices(shape) x dimension(shape) values, vertex after vertex.
const int* vertex_coordinates(Shape shape) noexcept;

/// For each reference axis, the vertex reached from vertex 0 (the origin) along that axis.
const int* axis_vertices(Shape shape) noexcept;

/// Order of the symmetry group: 1, 2, 6, 8, 24 or 48.
int num_symmetries(Shape shape) noexcept;

/// Image of each vertex under symmetry s; s = 0 is the identity.
const int* symmetry(Shape shape, int s) noexcept;

/// Measure of the reference element (1 for the point).
long double measure(Shape shape) noexcept;

/// Canonical position of each local vertex of a sub-entity for an orientation index (see orientation_map),
/// or nullptr if the shape cannot be oriented or the index is out of range.
const int* orientation_images(Shape entity, int orientation) noexcept;

}  // namespace fe::detail
