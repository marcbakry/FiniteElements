#pragma once
/// \file
/// Shapes of the reference elements.

#include <cstdint>

namespace fe {

/// Shape of a reference element. Prisms and pyramids may be added later.
enum class Shape : std::uint8_t { point, line, triangle, quadrangle, tetrahedron, hexahedron };

/// Dimension of a shape: 0 to 3.
constexpr int dimension(Shape shape) noexcept {
  switch (shape) {
    case Shape::point:
      return 0;
    case Shape::line:
      return 1;
    case Shape::triangle:
    case Shape::quadrangle:
      return 2;
    default:
      return 3;
  }
}

/// Number of vertices of a shape.
constexpr int num_vertices(Shape shape) noexcept {
  switch (shape) {
    case Shape::point:
      return 1;
    case Shape::line:
      return 2;
    case Shape::triangle:
      return 3;
    case Shape::quadrangle:
    case Shape::tetrahedron:
      return 4;
    default:
      return 8;
  }
}

/// True for the point, the line, the triangle and the tetrahedron.
constexpr bool is_simplex(Shape shape) noexcept {
  return shape != Shape::quadrangle && shape != Shape::hexahedron;
}

namespace detail {

/// Number of shapes.
constexpr int num_shapes = 6;

/// True for the tensor-product shapes: line, quadrangle, hexahedron.
constexpr bool is_tensor(Shape shape) noexcept {
  return shape == Shape::line || shape == Shape::quadrangle || shape == Shape::hexahedron;
}

/// Name of a shape, for messages.
constexpr const char* name(Shape shape) noexcept {
  switch (shape) {
    case Shape::point:
      return "point";
    case Shape::line:
      return "line";
    case Shape::triangle:
      return "triangle";
    case Shape::quadrangle:
      return "quadrangle";
    case Shape::tetrahedron:
      return "tetrahedron";
    default:
      return "hexahedron";
  }
}

}  // namespace detail
}  // namespace fe
