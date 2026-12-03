// Node orderings of the file formats, element types, and the permutations to the order of the framework.
//
// The orderings were checked against the formats themselves: the Gmsh rules against gmsh 4.12 (local node coordinates
// of every complete Lagrange element up to order 10, 9 for hexahedra), the VTK rules against VTK 9.3 (parametric
// coordinates of the linear, quadratic and Lagrange cells, curves and triangles up to order 7, tetrahedra up to 6,
// hexahedra with different orders per direction), the Medit rules against ViZiR 4 (the orderings of its user guide
// and of its sample files, up to order 4) and gmsh 4.12 (its Medit files of order 2). Prisms and pyramids: the Gmsh
// rules against gmsh 4.12 up to order 9 (the nodes of meshes of one reference prism, which getElementProperties does
// not describe beyond order 2, and the local node coordinates of the pyramids), the VTK rules against VTK 9.3 (the
// wedges of orders 1 to 7; VTK 9.3 has no Lagrange pyramid), the Medit rules against ViZiR 4 (its guide up to order 2,
// its sample files up to order 4).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

#include "fe/elements/scalar_element.hpp"
#include "formats.hpp"

namespace fe::detail {
namespace {

// --- lattice points: numerators of the coordinates, the denominators being the orders ---

using P = std::array<int, 3>;

P operator+(P a, const P& b) {
  for (int k = 0; k < 3; ++k) a[static_cast<std::size_t>(k)] += b[static_cast<std::size_t>(k)];
  return a;
}
P operator-(P a, const P& b) {
  for (int k = 0; k < 3; ++k) a[static_cast<std::size_t>(k)] -= b[static_cast<std::size_t>(k)];
  return a;
}
P operator*(int s, P a) {
  for (int& x : a) x *= s;
  return a;
}
P divide(P a, int n) {
  for (int& x : a) x /= n;  // exact: the points are lattice points
  return a;
}
/// a + i (b - a) / n.
P along(const P& a, const P& b, int i, int n) { return a + divide(i * (b - a), n); }

void append_edge(const P& a, const P& b, int n, std::vector<P>& out) {
  for (int i = 1; i < n; ++i) out.push_back(along(a, b, i, n));
}

// Gmsh: vertices, edges, faces, interior; the interior of a face or of the element is numbered recursively as an
// element of lower order. The same triangle rule holds for VTK.

void recursive_triangle(int n, const P& a, const P& b, const P& c, std::vector<P>& out) {
  if (n == 0) {
    out.push_back(a);
    return;
  }
  out.insert(out.end(), {a, b, c});
  append_edge(a, b, n, out);
  append_edge(b, c, n, out);
  append_edge(c, a, n, out);
  if (n >= 3) {
    const P u = divide(b - a, n), v = divide(c - a, n);
    recursive_triangle(n - 3, a + u + v, a + (n - 2) * u + v, a + u + (n - 2) * v, out);
  }
}

void gmsh_quadrangle(int n, const P& a, const P& b, const P& c, const P& d, std::vector<P>& out) {
  if (n == 0) {
    out.push_back(a);
    return;
  }
  out.insert(out.end(), {a, b, c, d});
  append_edge(a, b, n, out);
  append_edge(b, c, n, out);
  append_edge(c, d, n, out);
  append_edge(d, a, n, out);
  if (n >= 2) {
    const P u = divide(b - a, n), v = divide(d - a, n);
    const int m = n - 1;
    gmsh_quadrangle(n - 2, a + u + v, a + m * u + v, a + m * u + m * v, a + u + m * v, out);
  }
}

/// Interior of a face: the face numbered as a whole, without its vertices and edges.
void append_face_interior(const std::vector<P>& face, int vertices, int n, std::vector<P>& out) {
  out.insert(out.end(), face.begin() + vertices * n, face.end());  // vertices + vertices (n - 1) edge nodes
}

using Tetra = std::array<P, 4>;
using Hexa = std::array<P, 8>;
using TetraEdges = std::array<std::array<int, 2>, 6>;
using TetraFaces = std::array<std::array<int, 3>, 4>;
using HexaEdges = std::array<std::array<int, 2>, 12>;
using HexaFaces = std::array<std::array<int, 4>, 6>;

/// Tetrahedron numbered recursively with the given edges and faces (Gmsh, VTK and Medit differ only there).
void recursive_tetrahedron(int n, const Tetra& v, const TetraEdges& edges, const TetraFaces& faces,
                           std::vector<P>& out) {
  if (n == 0) {
    out.push_back(v[0]);
    return;
  }
  out.insert(out.end(), v.begin(), v.end());
  for (const auto& e : edges) append_edge(v[static_cast<std::size_t>(e[0])], v[static_cast<std::size_t>(e[1])], n, out);
  if (n >= 3)
    for (const auto& f : faces) {
      std::vector<P> face;
      recursive_triangle(n, v[static_cast<std::size_t>(f[0])], v[static_cast<std::size_t>(f[1])],
                         v[static_cast<std::size_t>(f[2])], face);
      append_face_interior(face, 3, n, out);
    }
  if (n >= 4) {
    const P e1 = divide(v[1] - v[0], n), e2 = divide(v[2] - v[0], n), e3 = divide(v[3] - v[0], n);
    const P o = v[0] + e1 + e2 + e3;
    recursive_tetrahedron(n - 4, {o, o + (n - 4) * e1, o + (n - 4) * e2, o + (n - 4) * e3}, edges, faces, out);
  }
}

/// Hexahedron numbered recursively with the given edges and faces (Gmsh and Medit differ only there): vertices, edges,
/// faces numbered as quadrangles from their first vertex, interior.
void recursive_hexahedron(int n, const Hexa& v, const HexaEdges& edges, const HexaFaces& faces, std::vector<P>& out) {
  if (n == 0) {
    out.push_back(v[0]);
    return;
  }
  out.insert(out.end(), v.begin(), v.end());
  for (const auto& e : edges) append_edge(v[static_cast<std::size_t>(e[0])], v[static_cast<std::size_t>(e[1])], n, out);
  if (n >= 2) {
    for (const auto& f : faces) {
      std::vector<P> face;
      gmsh_quadrangle(n, v[static_cast<std::size_t>(f[0])], v[static_cast<std::size_t>(f[1])],
                      v[static_cast<std::size_t>(f[2])], v[static_cast<std::size_t>(f[3])], face);
      append_face_interior(face, 4, n, out);
    }
    const P ex = divide(v[1] - v[0], n), ey = divide(v[3] - v[0], n), ez = divide(v[4] - v[0], n);
    const P o = v[0] + ex + ey + ez;
    const int m = n - 2;
    recursive_hexahedron(n - 2,
                         {o, o + m * ex, o + m * ex + m * ey, o + m * ey, o + m * ez, o + m * ex + m * ez,
                          o + m * ex + m * ey + m * ez, o + m * ey + m * ez},
                         edges, faces, out);
  }
}

using Edges = std::vector<std::array<int, 2>>;
using Faces = std::vector<std::vector<int>>;

/// Interiors of the faces of an element of order n: triangles and quadrangles numbered recursively from their first
/// vertex, as in Gmsh.
void append_faces(const P* v, int n, const Faces& faces, std::vector<P>& out) {
  for (const std::vector<int>& f : faces) {
    std::vector<P> face;
    const auto at = [&](std::size_t k) { return v[static_cast<std::size_t>(f[k])]; };
    if (f.size() == 3)
      recursive_triangle(n, at(0), at(1), at(2), face);
    else
      gmsh_quadrangle(n, at(0), at(1), at(2), at(3), face);
    append_face_interior(face, static_cast<int>(f.size()), n, out);
  }
}

/// Prism of order n: vertices, edges, faces, then the interior: the inner triangle of order n - 3 (numbered recursively
/// from its corner at vertex 0, along the axes) times the levels 1, n - 1, 2, ..., n - 2 (the interior of a Gmsh line),
/// the levels inside (Gmsh) or outside (Medit).
void prism_points(int n, const std::array<P, 6>& v, const Edges& edges, const Faces& faces, bool levels_outside,
                  std::vector<P>& out) {
  if (n == 0) {
    out.push_back(v[0]);
    return;
  }
  out.insert(out.end(), v.begin(), v.end());
  for (const auto& e : edges) append_edge(v[static_cast<std::size_t>(e[0])], v[static_cast<std::size_t>(e[1])], n, out);
  append_faces(v.data(), n, faces, out);
  if (n < 3) return;
  const P u = divide(v[1] - v[0], n), w = divide(v[2] - v[0], n), up = divide(v[3] - v[0], n);
  std::vector<P> triangle;
  recursive_triangle(n - 3, v[0] + u + w, v[0] + (n - 2) * u + w, v[0] + u + (n - 2) * w, triangle);
  std::vector<int> levels{1, n - 1};
  for (int k = 2; k <= n - 2; ++k) levels.push_back(k);
  if (levels_outside) {
    for (int k : levels)
      for (const P& t : triangle) out.push_back(t + k * up);
  } else {
    for (const P& t : triangle)
      for (int k : levels) out.push_back(t + k * up);
  }
}

/// Pyramid of order n (base v0 v1 v2 v3, apex v4 above v0): vertices, edges, faces, then the interior: the pyramid of
/// order n - 3 one step inside each face, numbered recursively.
void recursive_pyramid(int n, const std::array<P, 5>& v, const Edges& edges, const Faces& faces, std::vector<P>& out) {
  if (n == 0) {
    out.push_back(v[0]);
    return;
  }
  out.insert(out.end(), v.begin(), v.end());
  for (const auto& e : edges) append_edge(v[static_cast<std::size_t>(e[0])], v[static_cast<std::size_t>(e[1])], n, out);
  append_faces(v.data(), n, faces, out);
  if (n < 3) return;
  const P ex = divide(v[1] - v[0], n), ey = divide(v[3] - v[0], n), ez = divide(v[4] - v[0], n);
  const P o = v[0] + ex + ey + ez;
  const int m = n - 3;
  recursive_pyramid(m, {o, o + m * ex, o + m * ex + m * ey, o + m * ey, o + m * ez}, edges, faces, out);
}

// Prisms and pyramids of Gmsh and Medit (the VTK wedge has the edges of the Medit prism).
const Edges gmsh_prism_edges{{0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 4}, {2, 5}, {3, 4}, {3, 5}, {4, 5}};
const Faces gmsh_prism_faces{{0, 2, 1}, {3, 4, 5}, {0, 1, 4, 3}, {0, 3, 5, 2}, {1, 2, 5, 4}};
const Edges medit_prism_edges{{0, 1}, {1, 2}, {2, 0}, {3, 4}, {4, 5}, {5, 3}, {0, 3}, {1, 4}, {2, 5}};
const Faces medit_prism_faces{{0, 1, 2}, {3, 4, 5}, {0, 1, 4, 3}, {1, 2, 5, 4}, {2, 0, 3, 5}};
const Edges gmsh_pyramid_edges{{0, 1}, {0, 3}, {0, 4}, {1, 2}, {1, 4}, {2, 3}, {2, 4}, {3, 4}};
const Faces gmsh_pyramid_faces{{0, 1, 4}, {3, 0, 4}, {1, 2, 4}, {2, 3, 4}, {0, 3, 2, 1}};
const Edges medit_pyramid_edges{{0, 1}, {1, 2}, {2, 3}, {3, 0}, {0, 4}, {1, 4}, {2, 4}, {3, 4}};
const Faces medit_pyramid_faces{{0, 1, 2, 3}, {0, 1, 4}, {1, 2, 4}, {2, 3, 4}, {3, 0, 4}};

constexpr TetraEdges gmsh_tetrahedron_edges{{{0, 1}, {1, 2}, {2, 0}, {3, 0}, {3, 2}, {3, 1}}};
constexpr TetraFaces gmsh_tetrahedron_faces{{{0, 2, 1}, {0, 1, 3}, {0, 3, 2}, {3, 1, 2}}};
constexpr TetraEdges vtk_tetrahedron_edges{{{0, 1}, {1, 2}, {2, 0}, {0, 3}, {1, 3}, {2, 3}}};
constexpr TetraFaces vtk_tetrahedron_faces{{{0, 1, 3}, {2, 3, 1}, {0, 3, 2}, {0, 2, 1}}};
constexpr HexaEdges gmsh_hexahedron_edges{
    {{0, 1}, {0, 3}, {0, 4}, {1, 2}, {1, 5}, {2, 3}, {2, 6}, {3, 7}, {4, 5}, {4, 7}, {5, 6}, {6, 7}}};
constexpr HexaFaces gmsh_hexahedron_faces{{{0, 3, 2, 1}, {0, 1, 5, 4}, {0, 4, 7, 3}, {1, 2, 6, 5}, {2, 3, 7, 6}, {4, 5, 6, 7}}};

// Medit: the default order of ViZiR 4 (user guide of March 2023, section 5.6, and its sample files for the tetrahedra
// and hexahedra of orders 3 and 4); edges, triangles and quadrangles as in Gmsh.
constexpr TetraEdges medit_tetrahedron_edges{{{0, 1}, {1, 2}, {2, 0}, {0, 3}, {1, 3}, {2, 3}}};
constexpr TetraFaces medit_tetrahedron_faces{{{0, 1, 2}, {0, 1, 3}, {1, 2, 3}, {2, 0, 3}}};
constexpr HexaEdges medit_hexahedron_edges{
    {{0, 1}, {1, 2}, {2, 3}, {3, 0}, {4, 5}, {5, 6}, {6, 7}, {7, 4}, {0, 4}, {1, 5}, {2, 6}, {3, 7}}};
constexpr HexaFaces medit_hexahedron_faces{{{0, 1, 2, 3}, {4, 5, 6, 7}, {0, 1, 5, 4}, {1, 2, 6, 5}, {2, 3, 7, 6}, {3, 0, 4, 7}}};

/// Reference vertices of a shape, times n.
std::vector<P> scaled_vertices(Shape shape, const std::array<int, 3>& n) {
  switch (shape) {
    case Shape::point:
      return {{0, 0, 0}};
    case Shape::line:
      return {{0, 0, 0}, {n[0], 0, 0}};
    case Shape::triangle:
      return {{0, 0, 0}, {n[0], 0, 0}, {0, n[0], 0}};
    case Shape::quadrangle:
      return {{0, 0, 0}, {n[0], 0, 0}, {n[0], n[1], 0}, {0, n[1], 0}};
    case Shape::tetrahedron:
      return {{0, 0, 0}, {n[0], 0, 0}, {0, n[0], 0}, {0, 0, n[0]}};
    case Shape::prism:
      return {{0, 0, 0}, {n[0], 0, 0}, {0, n[0], 0}, {0, 0, n[0]}, {n[0], 0, n[0]}, {0, n[0], n[0]}};
    case Shape::pyramid:
      return {{0, 0, 0}, {n[0], 0, 0}, {n[0], n[0], 0}, {0, n[0], 0}, {0, 0, n[0]}};
    default:
      return {{0, 0, 0},       {n[0], 0, 0},    {n[0], n[1], 0},    {0, n[1], 0},
              {0, 0, n[2]},    {n[0], 0, n[2]}, {n[0], n[1], n[2]}, {0, n[1], n[2]}};
  }
}

/// Complete Gmsh element of order p, numerators over p.
std::vector<P> gmsh_points(Shape shape, int p) {
  const std::vector<P> v = scaled_vertices(shape, {p, p, p});
  std::vector<P> out;
  switch (shape) {
    case Shape::point:
      out = v;
      break;
    case Shape::line:
      out = v;
      append_edge(v[0], v[1], p, out);
      break;
    case Shape::triangle:
      recursive_triangle(p, v[0], v[1], v[2], out);
      break;
    case Shape::quadrangle:
      gmsh_quadrangle(p, v[0], v[1], v[2], v[3], out);
      break;
    case Shape::tetrahedron:
      recursive_tetrahedron(p, {v[0], v[1], v[2], v[3]}, gmsh_tetrahedron_edges, gmsh_tetrahedron_faces, out);
      break;
    case Shape::prism:
      prism_points(p, {v[0], v[1], v[2], v[3], v[4], v[5]}, gmsh_prism_edges, gmsh_prism_faces, false, out);
      break;
    case Shape::pyramid:
      recursive_pyramid(p, {v[0], v[1], v[2], v[3], v[4]}, gmsh_pyramid_edges, gmsh_pyramid_faces, out);
      break;
    default:
      recursive_hexahedron(p, {v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]}, gmsh_hexahedron_edges,
                           gmsh_hexahedron_faces, out);
      break;
  }
  return out;
}

/// VTK Lagrange cell (orders per direction for quadrangles and hexahedra), numerators over the orders.
std::vector<P> vtk_points(Shape shape, const std::array<int, 3>& o) {
  const std::vector<P> v = scaled_vertices(shape, o);
  std::vector<P> out;
  switch (shape) {
    case Shape::point:
      out = v;
      break;
    case Shape::line:
      out = v;
      append_edge(v[0], v[1], o[0], out);
      break;
    case Shape::triangle:
      recursive_triangle(o[0], v[0], v[1], v[2], out);
      break;
    case Shape::tetrahedron:
      recursive_tetrahedron(o[0], {v[0], v[1], v[2], v[3]}, vtk_tetrahedron_edges, vtk_tetrahedron_faces, out);
      break;
    case Shape::quadrangle:
      // Vertices, edges along increasing coordinates (0,1), (1,2), (3,2), (0,3), then the interior, x fastest.
      out = v;
      for (int i = 1; i < o[0]; ++i) out.push_back({i, 0, 0});
      for (int j = 1; j < o[1]; ++j) out.push_back({o[0], j, 0});
      for (int i = 1; i < o[0]; ++i) out.push_back({i, o[1], 0});
      for (int j = 1; j < o[1]; ++j) out.push_back({0, j, 0});
      for (int j = 1; j < o[1]; ++j)
        for (int i = 1; i < o[0]; ++i) out.push_back({i, j, 0});
      break;
    case Shape::pyramid:  // order 1 only
      out = v;
      break;
    case Shape::prism: {
      // Vertices; the edges of the Medit prism; the interiors of the bottom and top triangles, x fastest; the
      // quadrangles (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5), along their first edge fastest, level after level; the
      // interior, x fastest, then y, then z.
      const int n = o[0];
      out = v;
      for (const auto& e : medit_prism_edges)
        append_edge(v[static_cast<std::size_t>(e[0])], v[static_cast<std::size_t>(e[1])], n, out);
      std::vector<P> inner;
      for (int j = 1; j < n; ++j)
        for (int i = 1; i + j < n; ++i) inner.push_back({i, j, 0});
      out.insert(out.end(), inner.begin(), inner.end());
      for (const P& t : inner) out.push_back({t[0], t[1], n});
      for (int k = 1; k < n; ++k)
        for (int i = 1; i < n; ++i) out.push_back({i, 0, k});
      for (int k = 1; k < n; ++k)
        for (int i = 1; i < n; ++i) out.push_back({n - i, i, k});
      for (int k = 1; k < n; ++k)
        for (int i = 1; i < n; ++i) out.push_back({0, n - i, k});
      for (int k = 1; k < n; ++k)
        for (const P& t : inner) out.push_back({t[0], t[1], k});
      break;
    }
    default: {
      // Vertices; edges (0,1), (1,2), (3,2), (0,3), (4,5), (5,6), (7,6), (4,7), (0,4), (1,5), (2,6), (3,7) along
      // increasing coordinates; faces x = 0, x = 1, y = 0, y = 1, z = 0, z = 1, first remaining axis fastest; interior.
      static constexpr int edges[12][2] = {{0, 1}, {1, 2}, {3, 2}, {0, 3}, {4, 5}, {5, 6},
                                           {7, 6}, {4, 7}, {0, 4}, {1, 5}, {2, 6}, {3, 7}};
      out = v;
      for (const auto& e : edges) {
        const P& a = v[static_cast<std::size_t>(e[0])];
        const P& b = v[static_cast<std::size_t>(e[1])];
        int axis = 0;
        while (a[static_cast<std::size_t>(axis)] == b[static_cast<std::size_t>(axis)]) ++axis;
        for (int k = 1; k < o[static_cast<std::size_t>(axis)]; ++k) {
          P point = a;
          point[static_cast<std::size_t>(axis)] = k;
          out.push_back(point);
        }
      }
      for (int axis = 0; axis < 3; ++axis) {
        const int s_axis = axis == 0 ? 1 : 0, t_axis = axis == 2 ? 1 : 2;
        for (int side = 0; side < 2; ++side)
          for (int t = 1; t < o[static_cast<std::size_t>(t_axis)]; ++t)
            for (int s = 1; s < o[static_cast<std::size_t>(s_axis)]; ++s) {
              P point{};
              point[static_cast<std::size_t>(axis)] = side * o[static_cast<std::size_t>(axis)];
              point[static_cast<std::size_t>(s_axis)] = s;
              point[static_cast<std::size_t>(t_axis)] = t;
              out.push_back(point);
            }
      }
      for (int k = 1; k < o[2]; ++k)
        for (int j = 1; j < o[1]; ++j)
          for (int i = 1; i < o[0]; ++i) out.push_back({i, j, k});
      break;
    }
  }
  return out;
}

// --- element types ---

struct GmshCode {
  Shape shape;
  int order;
  bool serendipity;
  int type;
};
// Complete Lagrange elements, then serendipity elements (the first entry of a type gives its key).
constexpr GmshCode gmsh_codes[] = {
    {Shape::point, 1, false, 15},
    {Shape::line, 1, false, 1},         {Shape::line, 2, false, 8},          {Shape::line, 3, false, 26},
    {Shape::line, 4, false, 27},        {Shape::line, 5, false, 28},         {Shape::line, 6, false, 62},
    {Shape::line, 7, false, 63},        {Shape::line, 8, false, 64},         {Shape::line, 9, false, 65},
    {Shape::line, 10, false, 66},       {Shape::triangle, 1, false, 2},      {Shape::triangle, 2, false, 9},
    {Shape::triangle, 3, false, 21},    {Shape::triangle, 4, false, 23},     {Shape::triangle, 5, false, 25},
    {Shape::triangle, 6, false, 42},    {Shape::triangle, 7, false, 43},     {Shape::triangle, 8, false, 44},
    {Shape::triangle, 9, false, 45},    {Shape::triangle, 10, false, 46},    {Shape::quadrangle, 1, false, 3},
    {Shape::quadrangle, 2, false, 10},  {Shape::quadrangle, 3, false, 36},   {Shape::quadrangle, 4, false, 37},
    {Shape::quadrangle, 5, false, 38},  {Shape::quadrangle, 6, false, 47},   {Shape::quadrangle, 7, false, 48},
    {Shape::quadrangle, 8, false, 49},  {Shape::quadrangle, 9, false, 50},   {Shape::quadrangle, 10, false, 51},
    {Shape::tetrahedron, 1, false, 4},  {Shape::tetrahedron, 2, false, 11},  {Shape::tetrahedron, 3, false, 29},
    {Shape::tetrahedron, 4, false, 30}, {Shape::tetrahedron, 5, false, 31},  {Shape::tetrahedron, 6, false, 71},
    {Shape::tetrahedron, 7, false, 72}, {Shape::tetrahedron, 8, false, 73},  {Shape::tetrahedron, 9, false, 74},
    {Shape::tetrahedron, 10, false, 75}, {Shape::hexahedron, 1, false, 5},   {Shape::hexahedron, 2, false, 12},
    {Shape::hexahedron, 3, false, 92},  {Shape::hexahedron, 4, false, 93},   {Shape::hexahedron, 5, false, 94},
    {Shape::hexahedron, 6, false, 95},  {Shape::hexahedron, 7, false, 96},   {Shape::hexahedron, 8, false, 97},
    {Shape::hexahedron, 9, false, 98},  {Shape::prism, 1, false, 6},         {Shape::prism, 2, false, 13},
    {Shape::prism, 3, false, 90},       {Shape::prism, 4, false, 91},        {Shape::prism, 5, false, 106},
    {Shape::prism, 6, false, 107},      {Shape::prism, 7, false, 108},       {Shape::prism, 8, false, 109},
    {Shape::prism, 9, false, 110},      {Shape::pyramid, 1, false, 7},       {Shape::pyramid, 2, false, 14},
    {Shape::pyramid, 3, false, 118},    {Shape::pyramid, 4, false, 119},     {Shape::pyramid, 5, false, 120},
    {Shape::pyramid, 6, false, 121},    {Shape::pyramid, 7, false, 122},     {Shape::pyramid, 8, false, 123},
    {Shape::pyramid, 9, false, 124},    {Shape::quadrangle, 2, true, 16},    {Shape::quadrangle, 3, true, 39},
    {Shape::hexahedron, 2, true, 17},   {Shape::quadrangle, 1, true, 3},     {Shape::hexahedron, 1, true, 5},
};

// Every element type of gmsh 4.12 (generated with gmsh.model.mesh.getElementProperties), and the complete prisms of
// orders 3 to 9, which gmsh writes but getElementProperties does not describe: type, dimension, nodes.
struct GmshTypeInfo {
  int type, dim, nodes;
  const char* name;
};
constexpr GmshTypeInfo gmsh_types[] = {
    {1, 1, 2, "Line 2"}, {2, 2, 3, "Triangle 3"}, {3, 2, 4, "Quadrilateral 4"}, {4, 3, 4, "Tetrahedron 4"},
    {5, 3, 8, "Hexahedron 8"}, {6, 3, 6, "Prism 6"}, {7, 3, 5, "Pyramid 5"}, {8, 1, 3, "Line 3"},
    {9, 2, 6, "Triangle 6"}, {10, 2, 9, "Quadrilateral 9"}, {11, 3, 10, "Tetrahedron 10"},
    {12, 3, 27, "Hexahedron 27"}, {13, 3, 18, "Prism 18"}, {14, 3, 14, "Pyramid 14"}, {15, 0, 1, "Point"},
    {16, 2, 8, "Quadrilateral 8"}, {17, 3, 20, "Hexahedron 20"}, {18, 3, 15, "Prism 15"}, {19, 3, 13, "Pyramid 13"},
    {20, 2, 9, "Triangle 9"}, {21, 2, 10, "Triangle 10"}, {22, 2, 12, "Triangle 12"}, {23, 2, 15, "Triangle 15"},
    {24, 2, 15, "Triangle 15I"}, {25, 2, 21, "Triangle 21"}, {26, 1, 4, "Line 4"}, {27, 1, 5, "Line 5"},
    {28, 1, 6, "Line 6"}, {29, 3, 20, "Tetrahedron 20"}, {30, 3, 35, "Tetrahedron 35"},
    {31, 3, 56, "Tetrahedron 56"}, {32, 3, 22, "Tetrahedron 22"}, {33, 3, 28, "Tetrahedron 28"},
    {34, 2, 0, "Polygon"}, {35, 3, 0, "Polyhedron"}, {36, 2, 16, "Quadrilateral 16"},
    {37, 2, 25, "Quadrilateral 25"}, {38, 2, 36, "Quadrilateral 36"}, {39, 2, 12, "Quadrilateral 12"},
    {40, 2, 16, "Quadrilateral 16I"}, {41, 2, 20, "Quadrilateral 20"}, {42, 2, 28, "Triangle 28"},
    {43, 2, 36, "Triangle 36"}, {44, 2, 45, "Triangle 45"}, {45, 2, 55, "Triangle 55"}, {46, 2, 66, "Triangle 66"},
    {47, 2, 49, "Quadrilateral 49"}, {48, 2, 64, "Quadrilateral 64"}, {49, 2, 81, "Quadrilateral 81"},
    {50, 2, 100, "Quadrilateral 100"}, {51, 2, 121, "Quadrilateral 121"}, {52, 2, 18, "Triangle 18"},
    {53, 2, 21, "Triangle 21I"}, {54, 2, 24, "Triangle 24"}, {55, 2, 27, "Triangle 27"}, {56, 2, 30, "Triangle 30"},
    {57, 2, 24, "Quadrilateral 24"}, {58, 2, 28, "Quadrilateral 28"}, {59, 2, 32, "Quadrilateral 32"},
    {60, 2, 36, "Quadrilateral 36I"}, {61, 2, 40, "Quadrilateral 40"}, {62, 1, 7, "Line 7"}, {63, 1, 8, "Line 8"},
    {64, 1, 9, "Line 9"}, {65, 1, 10, "Line 10"}, {66, 1, 11, "Line 11"}, {69, 2, 0, "Polygon Border"},
    {71, 3, 84, "Tetrahedron 84"}, {72, 3, 120, "Tetrahedron 120"}, {73, 3, 165, "Tetrahedron 165"},
    {74, 3, 220, "Tetrahedron 220"}, {75, 3, 286, "Tetrahedron 286"}, {79, 3, 34, "Tetrahedron 34"},
    {80, 3, 40, "Tetrahedron 40"}, {81, 3, 46, "Tetrahedron 46"}, {82, 3, 52, "Tetrahedron 52"},
    {83, 3, 58, "Tetrahedron 58"}, {84, 1, 1, "Line 1"}, {85, 2, 1, "Triangle 1"}, {86, 2, 1, "Quadrilateral 1"},
    {87, 3, 1, "Tetrahedron 1"}, {88, 3, 1, "Hexahedron 1"}, {89, 3, 1, "Prism 1"}, {90, 3, 40, "Prism 40"}, {91, 3, 75, "Prism 75"},
    {92, 3, 64, "Hexahedron 64"},
    {93, 3, 125, "Hexahedron 125"}, {94, 3, 216, "Hexahedron 216"}, {95, 3, 343, "Hexahedron 343"},
    {96, 3, 512, "Hexahedron 512"}, {97, 3, 729, "Hexahedron 729"}, {98, 3, 1000, "Hexahedron 1000"},
    {99, 3, 32, "Hexahedron 32"}, {100, 3, 44, "Hexahedron 44"}, {101, 3, 56, "Hexahedron 56"},
    {102, 3, 68, "Hexahedron 68"}, {103, 3, 80, "Hexahedron 80"}, {104, 3, 92, "Hexahedron 92"},
    {105, 3, 104, "Hexahedron 104"}, {106, 3, 126, "Prism 126"}, {107, 3, 196, "Prism 196"},
    {108, 3, 288, "Prism 288"}, {109, 3, 405, "Prism 405"}, {110, 3, 550, "Prism 550"}, {118, 3, 30, "Pyramid 30"}, {119, 3, 55, "Pyramid 55"},
    {120, 3, 91, "Pyramid 91"}, {121, 3, 140, "Pyramid 140"}, {122, 3, 204, "Pyramid 204"},
    {123, 3, 285, "Pyramid 285"}, {124, 3, 385, "Pyramid 385"}, {125, 3, 21, "Pyramid 21"},
    {126, 3, 29, "Pyramid 29"}, {127, 3, 37, "Pyramid 37"}, {128, 3, 45, "Pyramid 45"}, {129, 3, 53, "Pyramid 53"},
    {130, 3, 61, "Pyramid 61"}, {131, 3, 69, "Pyramid 69"}, {132, 3, 1, "Pyramid 1"}, {133, 0, 0, "Point Xfem"},
    {134, 1, 0, "Line Xfem"}, {135, 2, 0, "Triangle Xfem"}, {136, 3, 0, "Tetrahedron Xfem"},
    {137, 3, 16, "Tetrahedron 16"},
};

/// True if the nodes of a key are equispaced (Gauss-Lobatto nodes of order 1 and 2 are).
bool equispaced(const ElementKey& key) {
  if (key.options.nodes == NodeFamily::equispaced) return true;
  if (key.options.nodes != NodeFamily::gauss_lobatto) return false;
  for (int a = 0; a < std::max(fe::dimension(key.shape), 1); ++a)
    if (key.orders[a] > 2) return false;
  return true;
}

/// Equispaced key of a shape, order and family, normalised.
ElementKey key_of(Shape shape, int order, bool serendipity) {
  return normalize(ElementKey{serendipity ? Family::Serendipity : Family::Lagrange, shape, order,
                              ElementOptions{NodeFamily::equispaced, PolynomialSpace::tensor}});
}

/// Isotropic order of a key of the given family with equispaced nodes, or 0.
int equispaced_order(const ElementKey& key, Family family) {
  if (key.family != family || !equispaced(key) || !key.orders.isotropic()) return 0;
  return key.orders[0];
}

// --- permutations, cached ---

struct CacheKey {
  ElementKey key;
  MeshFormat format;
  friend bool operator==(const CacheKey& a, const CacheKey& b) noexcept {
    return a.key == b.key && a.format == b.format;
  }
};
struct CacheKeyHash {
  std::size_t operator()(const CacheKey& k) const noexcept {
    return std::hash<ElementKey>()(k.key) * 31u + static_cast<std::size_t>(k.format);
  }
};

template <int Dim>
std::vector<int> match(const ElementKey& key, const std::vector<P>& theirs, const std::array<int, 3>& denominators) {
  const ScalarElement<double, Dim> element(key);
  const PointMatrix<double, Dim>& ours = element.dof_points();
  std::vector<int> permutation;
  if (static_cast<Eigen::Index>(theirs.size()) != ours.cols()) return permutation;
  std::vector<char> taken(theirs.size(), 0);
  for (Eigen::Index i = 0; i < ours.cols(); ++i) {
    int found = -1;
    for (std::size_t j = 0; j < theirs.size() && found < 0; ++j) {
      double distance = 0;
      for (int a = 0; a < Dim; ++a)
        distance += std::abs(ours(a, i) - double(theirs[j][static_cast<std::size_t>(a)]) / denominators[static_cast<std::size_t>(a)]);
      if (distance < 1e-9 && !taken[j]) found = static_cast<int>(j);
    }
    if (found < 0) return {};
    taken[static_cast<std::size_t>(found)] = 1;
    permutation.push_back(found);
  }
  return permutation;
}

/// Points of an element in the order of a format, or empty.
std::vector<P> format_points(const ElementKey& key, MeshFormat format, std::array<int, 3>& denominators) {
  const int dim = fe::dimension(key.shape);
  for (int a = 0; a < 3; ++a) denominators[static_cast<std::size_t>(a)] = std::max(1, a < dim ? key.orders[a] : 1);
  switch (format) {
    case MeshFormat::gmsh: {
      const int type = gmsh_type(key);
      if (type == 0) return {};
      const int p = denominators[0];
      std::vector<P> points = gmsh_points(key.shape, p);
      if (key.family == Family::Serendipity) {
        const int nv = fe::num_vertices(key.shape);
        const int edges = key.shape == Shape::quadrangle ? 4 : 12;
        points.resize(static_cast<std::size_t>(nv + edges * (p - 1)));
      }
      return points;
    }
    case MeshFormat::vtk:
    case MeshFormat::vtu: {
      if (vtk_type(key) == 0) return {};
      std::vector<P> points = vtk_points(key.shape, denominators);
      if (key.family == Family::Serendipity && key.orders[0] == 2)
        points.resize(static_cast<std::size_t>(key.shape == Shape::quadrangle ? 8 : 20));
      return points;
    }
    default:  // Medit: ViZiR 4's default order
      if (!MeditFormat::storable(key)) return {};
      return medit_points(key.shape, denominators[0]);
  }
}

/// Permutation from points of a format (numerators over the orders) to ours, for an element of any dimension.
std::vector<int> match_points(const ElementKey& key, const std::vector<P>& theirs) {
  std::array<int, 3> denominators{1, 1, 1};
  for (int a = 0; a < fe::dimension(key.shape); ++a)
    denominators[static_cast<std::size_t>(a)] = std::max(1, key.orders[a]);
  switch (fe::dimension(key.shape)) {
    case 0:
      return match<0>(key, theirs, denominators);
    case 1:
      return match<1>(key, theirs, denominators);
    case 2:
      return match<2>(key, theirs, denominators);
    default:
      return match<3>(key, theirs, denominators);
  }
}

}  // namespace

// --- Medit ---

std::vector<std::array<int, 3>> medit_points(Shape shape, int order) {
  const std::vector<P> v = scaled_vertices(shape, {order, order, order});
  std::vector<P> out;
  switch (shape) {
    case Shape::tetrahedron:
      recursive_tetrahedron(order, {v[0], v[1], v[2], v[3]}, medit_tetrahedron_edges, medit_tetrahedron_faces, out);
      return out;
    case Shape::hexahedron:
      recursive_hexahedron(order, {v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]}, medit_hexahedron_edges,
                           medit_hexahedron_faces, out);
      return out;
    case Shape::prism:
      prism_points(order, {v[0], v[1], v[2], v[3], v[4], v[5]}, medit_prism_edges, medit_prism_faces, true, out);
      return out;
    case Shape::pyramid:
      recursive_pyramid(order, {v[0], v[1], v[2], v[3], v[4]}, medit_pyramid_edges, medit_pyramid_faces, out);
      return out;
    default:
      return gmsh_points(shape, order);
  }
}

int medit_order(const ElementKey& key) {
  if (key.shape == Shape::point || !key.orders.isotropic()) return 0;
  if (key.orders[0] == 1) return key.family == Family::Lagrange || key.family == Family::Serendipity ? 1 : 0;
  const int order = equispaced_order(key, Family::Lagrange);
  return order <= 4 ? order : 0;
}

std::vector<int> lattice_permutation(const ElementKey& key, const std::vector<std::array<int, 3>>& points) {
  return match_points(key, points);
}

// --- element types ---

ElementKey lagrange_key(Shape shape, Orders orders) {
  return normalize(ElementKey{Family::Lagrange, shape, orders, ElementOptions{NodeFamily::equispaced, PolynomialSpace::tensor}});
}

int gmsh_type(const ElementKey& key) {
  const bool serendipity = key.family == Family::Serendipity;
  if (key.family != Family::Lagrange && !serendipity) return 0;
  const int order = equispaced_order(key, key.family);
  if (order == 0) return 0;
  for (const GmshCode& code : gmsh_codes)
    if (code.shape == key.shape && code.order == order && code.serendipity == serendipity) return code.type;
  return 0;
}

std::optional<ElementKey> gmsh_key(int type) {
  for (const GmshCode& code : gmsh_codes)
    if (code.type == type) return key_of(code.shape, code.order, code.serendipity);
  return std::nullopt;
}

bool gmsh_type_info(int type, int& dim, int& nodes, const char*& name) {
  for (const GmshTypeInfo& info : gmsh_types)
    if (info.type == type) {
      dim = info.dim;
      nodes = info.nodes;
      name = info.name;
      return true;
    }
  return false;
}

int vtk_type(const ElementKey& key) {
  if (!equispaced(key)) return 0;
  const bool isotropic = key.orders.isotropic();
  const int order = key.orders[0];
  if (key.family == Family::Serendipity) {
    if (!isotropic) return 0;
    if (order == 1) return key.shape == Shape::quadrangle ? 9 : 12;
    if (order == 2) return key.shape == Shape::quadrangle ? 23 : 25;
    return 0;
  }
  if (key.family != Family::Lagrange) return 0;
  switch (key.shape) {
    case Shape::point:
      return 1;
    case Shape::line:
      return order == 1 ? 3 : order == 2 ? 21 : 68;
    case Shape::triangle:
      return order == 1 ? 5 : order == 2 ? 22 : 69;
    case Shape::quadrangle:
      return !isotropic ? 70 : order == 1 ? 9 : order == 2 ? 28 : 70;
    case Shape::tetrahedron:
      return order == 1 ? 10 : order == 2 ? 24 : 71;
    case Shape::prism:
      return order == 1 ? 13 : order == 2 ? 32 : 73;
    case Shape::pyramid:  // VTK 9.3 has no Lagrange pyramid
      return order == 1 ? 14 : 0;
    default:
      return !isotropic ? 72 : order == 1 ? 12 : order == 2 ? 29 : 72;
  }
}

std::optional<ElementKey> vtk_key(int type, Index n, const std::array<int, 3>& degrees) {
  // Key of a cell with a fixed number of points.
  const auto fixed = [n](const ElementKey& key, Index count) -> std::optional<ElementKey> {
    if (n != count) return std::nullopt;
    return key;
  };
  // Isotropic Lagrange element whose number of points count(p) is n.
  const auto lagrange = [n](Shape shape, auto count) -> std::optional<ElementKey> {
    for (int p = 1; p <= 64; ++p)
      if (count(p) == n) return lagrange_key(shape, p);
    return std::nullopt;
  };
  switch (type) {
    case 1:
      return fixed(lagrange_key(Shape::point, 1), 1);
    case 3:
      return fixed(lagrange_key(Shape::line, 1), 2);
    case 5:
      return fixed(lagrange_key(Shape::triangle, 1), 3);
    case 8:  // pixel
    case 9:
      return fixed(lagrange_key(Shape::quadrangle, 1), 4);
    case 10:
      return fixed(lagrange_key(Shape::tetrahedron, 1), 4);
    case 11:  // voxel
    case 12:
      return fixed(lagrange_key(Shape::hexahedron, 1), 8);
    case 13:
      return fixed(lagrange_key(Shape::prism, 1), 6);
    case 14:
      return fixed(lagrange_key(Shape::pyramid, 1), 5);
    case 21:
      return fixed(lagrange_key(Shape::line, 2), 3);
    case 22:
      return fixed(lagrange_key(Shape::triangle, 2), 6);
    case 23:
      return fixed(key_of(Shape::quadrangle, 2, true), 8);
    case 24:
      return fixed(lagrange_key(Shape::tetrahedron, 2), 10);
    case 25:
      return fixed(key_of(Shape::hexahedron, 2, true), 20);
    case 28:
      return fixed(lagrange_key(Shape::quadrangle, 2), 9);
    case 29:
      return fixed(lagrange_key(Shape::hexahedron, 2), 27);
    case 32:
      return fixed(lagrange_key(Shape::prism, 2), 18);
    case 68:
      return lagrange(Shape::line, [](int p) { return Index(p + 1); });
    case 69:
      return lagrange(Shape::triangle, [](int p) { return Index((p + 1) * (p + 2) / 2); });
    case 70:
      if (degrees[0] > 0 && degrees[1] > 0 && Index(degrees[0] + 1) * (degrees[1] + 1) == n)
        return lagrange_key(Shape::quadrangle, Orders{degrees[0], degrees[1]});
      return lagrange(Shape::quadrangle, [](int p) { return Index(p + 1) * (p + 1); });
    case 71:
      return lagrange(Shape::tetrahedron, [](int p) { return Index((p + 1) * (p + 2) * (p + 3) / 6); });
    case 72:
      if (degrees[0] > 0 && degrees[1] > 0 && degrees[2] > 0 &&
          Index(degrees[0] + 1) * (degrees[1] + 1) * (degrees[2] + 1) == n)
        return lagrange_key(Shape::hexahedron, Orders{degrees[0], degrees[1], degrees[2]});
      return lagrange(Shape::hexahedron, [](int p) { return Index(p + 1) * (p + 1) * (p + 1); });
    case 73:  // a prism has a single order
      if (degrees[0] > 0 && (degrees[1] != degrees[0] || degrees[2] != degrees[0])) return std::nullopt;
      return lagrange(Shape::prism, [](int p) { return Index(p + 1) * (p + 1) * (p + 2) / 2; });
    default:
      return std::nullopt;
  }
}

int vtk_type_dimension(int type) {
  switch (type) {
    case 1:
    case 2:
      return 0;
    case 3:
    case 4:
    case 21:
    case 35:
    case 68:
    case 75:
      return 1;
    case 5:
    case 6:
    case 7:
    case 8:
    case 9:
    case 22:
    case 23:
    case 28:
    case 30:
    case 34:
    case 36:
    case 69:
    case 70:
    case 76:
    case 77:
      return 2;
    case 10:
    case 11:
    case 12:
    case 13:
    case 14:
    case 15:
    case 16:
    case 24:
    case 25:
    case 26:
    case 27:
    case 29:
    case 31:
    case 32:
    case 33:
    case 37:
    case 42:
    case 71:
    case 72:
    case 73:
    case 74:
    case 78:
    case 79:
    case 80:
    case 81:
      return 3;
    default:
      return -1;
  }
}

std::array<int, 3> vtk_degrees(const ElementKey& key) {
  std::array<int, 3> degrees{0, 0, 0};
  for (int a = 0; a < fe::dimension(key.shape); ++a) degrees[static_cast<std::size_t>(a)] = key.orders[a];
  return degrees;
}

void swap_hexahedron_edges(const std::array<int, 3>& degrees, long long* points) {
  // Edges 0 to 7 run along x and y, edges 8 to 11 along z; edges 10 and 11 follow 8 and 9.
  const long long nx = degrees[0] - 1, ny = degrees[1] - 1, nz = degrees[2] - 1;
  if (nz <= 0) return;
  long long* edge10 = points + 8 + 4 * nx + 4 * ny + 2 * nz;
  std::swap_ranges(edge10, edge10 + nz, edge10 + nz);
}

std::optional<ElementKey> written_key(const ElementKey& key, MeshFormat format) {
  if (storable(key, format)) return key;
  const ElementKey same_orders = lagrange_key(key.shape, key.orders);
  if (storable(same_orders, format)) return same_orders;
  int largest = 1;
  for (int a = 0; a < fe::dimension(key.shape); ++a) largest = std::max(largest, key.orders[a]);
  const ElementKey isotropic = lagrange_key(key.shape, largest);
  if (storable(isotropic, format)) return isotropic;
  return std::nullopt;
}

// --- permutations ---

const std::vector<int>& permutation(const ElementKey& key, MeshFormat format) {
  static std::mutex mutex;
  static std::unordered_map<CacheKey, std::vector<int>, CacheKeyHash> cache;
  const CacheKey cache_key{key, format == MeshFormat::vtu ? MeshFormat::vtk : format};
  std::lock_guard<std::mutex> lock(mutex);
  const auto found = cache.find(cache_key);
  if (found != cache.end()) return found->second;
  std::array<int, 3> denominators{1, 1, 1};
  const std::vector<P> theirs = format_points(key, cache_key.format, denominators);
  std::vector<int> result;
  if (!theirs.empty()) result = match_points(key, theirs);
  return cache.emplace(cache_key, std::move(result)).first->second;
}

const std::vector<int>& vertex_positions(const ElementKey& key) {
  static std::mutex mutex;
  static std::unordered_map<ElementKey, std::vector<int>> cache;
  std::lock_guard<std::mutex> lock(mutex);
  const auto found = cache.find(key);
  if (found != cache.end()) return found->second;
  std::vector<int> positions;
  const auto collect = [&](const auto& element) {
    for (int v = 0; v < fe::num_vertices(key.shape); ++v) positions.push_back(element.entity_dofs(0, v)[0]);
  };
  switch (fe::dimension(key.shape)) {
    case 0:
      collect(ScalarElement<double, 0>(key));
      break;
    case 1:
      collect(ScalarElement<double, 1>(key));
      break;
    case 2:
      collect(ScalarElement<double, 2>(key));
      break;
    default:
      collect(ScalarElement<double, 3>(key));
      break;
  }
  return cache.emplace(key, std::move(positions)).first->second;
}

bool storable(const ElementKey& key, MeshFormat format) {
  switch (format) {
    case MeshFormat::gmsh:
      return GmshFormat::storable(key);
    case MeshFormat::medit:
      return MeditFormat::storable(key);
    case MeshFormat::vtk:
      return VtkFormat::storable(key);
    default:
      return VtuFormat::storable(key);
  }
}

}  // namespace fe::detail

namespace fe {

Indices node_permutation(const ElementKey& key, MeshFormat format) {
  const ElementKey normalized = normalize(key);
  if (!detail::storable(normalized, format))
    detail::invalid_argument("node_permutation: this format has no element of this kind");
  const std::vector<int>& result = detail::permutation(normalized, format);
  if (result.empty()) detail::invalid_argument("node_permutation: this format has no element of this kind");
  return Indices(result.data(), static_cast<int>(result.size()));
}

}  // namespace fe
