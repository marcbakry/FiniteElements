#pragma once
// Internal to the library: lattices and grids of nodes, with the sub-entity that owns each node.

#include <algorithm>
#include <array>
#include <functional>
#include <vector>

#include "builder.hpp"

namespace fe::detail {

template <int Dim>
struct Node {
  RPoint<Dim> x;
  std::array<int, 4> index{};  ///< barycentric multi-index (simplex lattice) or index per direction (tensor grid)
  std::array<int, 2> owner{};  ///< (dimension, index) of the sub-entity that owns the node
  int lex = 0;                 ///< position in lexicographic order (first direction fastest)
};

/// Calls f(j) for the multi-indices j of the simplex lattice of degree p in lexicographic order (j[0] fastest),
/// j[d] being the index along x_d; the barycentric index of vertex 0 is p - sum(j).
template <int Dim, class F>
void for_each_lattice_index(int p, F f) {
  std::array<int, 3> j{0, 0, 0};
  std::function<void(int, int)> loop = [&](int d, int remaining) {
    if (d < 0) {
      f(j);
      return;
    }
    for (int v = 0; v <= remaining; ++v) {
      j[static_cast<std::size_t>(d)] = v;
      loop(d - 1, remaining - v);
    }
  };
  loop(Dim - 1, p);
}

/// Simplex lattice of degree p: lambda_v = j_v / p (closed; the centroid for p = 0) or (j_v + 1) / (p + Dim + 1)
/// (open). With owners, each node belongs to the sub-entity spanned by the vertices v with j_v > 0.
template <int Dim>
std::vector<Node<Dim>> simplex_lattice(Shape shape, int p, bool open, bool owners) {
  constexpr int nv = Dim + 1;
  std::vector<Node<Dim>> nodes;
  for_each_lattice_index<Dim>(p, [&](const std::array<int, 3>& j) {
    Node<Dim> node;
    int sum = 0;
    for (int d = 0; d < Dim; ++d) {
      node.index[static_cast<std::size_t>(d + 1)] = j[static_cast<std::size_t>(d)];
      sum += j[static_cast<std::size_t>(d)];
    }
    node.index[0] = p - sum;
    for (int d = 0; d < Dim; ++d) {
      const R jd = R(node.index[static_cast<std::size_t>(d + 1)]);
      node.x(d) = open ? (jd + 1) / R(p + nv) : (p == 0 ? R(1) / R(nv) : jd / R(p));
    }
    node.owner = {Dim, 0};
    if (owners) {
      std::vector<int> vertices;
      for (int v = 0; v < nv; ++v)
        if (node.index[static_cast<std::size_t>(v)] > 0) vertices.push_back(v);
      node.owner = find_entity(shape, vertices);
    }
    node.lex = static_cast<int>(nodes.size());
    nodes.push_back(node);
  });
  return nodes;
}

/// Tensor grid of 1D nodes (first direction fastest). With owners, each node belongs to the sub-entity whose
/// vertices share its coordinates that are 0 or 1.
template <int Dim>
std::vector<Node<Dim>> tensor_grid(Shape shape, const std::array<std::vector<R>, 3>& nodes_1d, bool owners) {
  std::array<int, 3> n{1, 1, 1};
  for (int d = 0; d < Dim; ++d) n[static_cast<std::size_t>(d)] = static_cast<int>(nodes_1d[static_cast<std::size_t>(d)].size());
  const int* coordinates = vertex_coordinates(shape);
  const int nvertices = num_vertices(shape);
  std::vector<Node<Dim>> nodes;
  for (int k = 0; k < n[2]; ++k)
    for (int j = 0; j < n[1]; ++j)
      for (int i = 0; i < n[0]; ++i) {
        Node<Dim> node;
        const std::array<int, 3> idx{i, j, k};
        for (int d = 0; d < Dim; ++d) {
          node.index[static_cast<std::size_t>(d)] = idx[static_cast<std::size_t>(d)];
          node.x(d) = nodes_1d[static_cast<std::size_t>(d)][static_cast<std::size_t>(idx[static_cast<std::size_t>(d)])];
        }
        node.owner = {Dim, 0};
        if (owners) {
          std::vector<int> vertices;
          for (int v = 0; v < nvertices; ++v) {
            bool match = true;
            for (int d = 0; d < Dim; ++d) {
              const R x = node.x(d);
              if ((x == 0 || x == 1) && coordinates[Dim * v + d] != static_cast<int>(x)) match = false;
            }
            if (match) vertices.push_back(v);
          }
          node.owner = find_entity(shape, vertices);
        }
        node.lex = static_cast<int>(nodes.size());
        nodes.push_back(node);
      }
  return nodes;
}

/// Orders the nodes by owner (vertices, edges, faces, interior), keeping the lexicographic order inside each owner.
template <int Dim>
void sort_by_owner(std::vector<Node<Dim>>& nodes) {
  std::stable_sort(nodes.begin(), nodes.end(), [](const Node<Dim>& a, const Node<Dim>& b) { return a.owner < b.owner; });
}

/// lexicographic[l] = position of the node of lexicographic index l.
template <int Dim>
std::vector<int> lexicographic_order(const std::vector<Node<Dim>>& nodes) {
  std::vector<int> order(nodes.size());
  for (std::size_t i = 0; i < nodes.size(); ++i) order[static_cast<std::size_t>(nodes[i].lex)] = static_cast<int>(i);
  return order;
}

}  // namespace fe::detail
