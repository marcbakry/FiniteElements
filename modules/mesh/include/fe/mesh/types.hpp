#pragma once
/// \file
/// Common types of the mesh module: views, connectivity, colours and links between meshes.

#include <Eigen/Core>

#include <vector>

#include "fe/reference/types.hpp"

/// Calls MACRO(T, Dim, SpaceDim) for each precompiled mesh: T = float and double, 0 <= Dim <= SpaceDim <= 3,
/// SpaceDim >= 1.
#define FE_FOR_EACH_MESH(MACRO) FE_FOR_EACH_MESH_OF(MACRO, float) FE_FOR_EACH_MESH_OF(MACRO, double)
/// Calls MACRO(T, Dim, SpaceDim) for each precompiled mesh of scalar type T.
#define FE_FOR_EACH_MESH_OF(MACRO, T)                                                                   \
  MACRO(T, 0, 1) MACRO(T, 1, 1) MACRO(T, 0, 2) MACRO(T, 1, 2) MACRO(T, 2, 2) MACRO(T, 0, 3) MACRO(T, 1, 3) \
  MACRO(T, 2, 3) MACRO(T, 3, 3)

namespace fe {

/// Read-only view on contiguous data owned by a mesh (C++17 has no std::span).
/// Valid as long as the mesh lives and its connectivity is not modified.
template <class V>
class Span {
 public:
  constexpr Span() noexcept = default;
  /// View on `size` values starting at `data`.
  constexpr Span(const V* data, Index size) noexcept : data_(data), size_(size) {}
  constexpr const V* begin() const noexcept { return data_; }
  constexpr const V* end() const noexcept { return data_ + size_; }
  constexpr Index size() const noexcept { return size_; }
  /// Value i (unchecked).
  constexpr const V& operator[](Index i) const noexcept { return data_[i]; }

 private:
  const V* data_ = nullptr;
  Index size_ = 0;
};

/// Connectivity given by the user: one column per cell, one row per node of the cell.
using IndexMatrix = Eigen::Matrix<Index, Eigen::Dynamic, Eigen::Dynamic>;

/// Colour of the cells, faces, edges and nodes outside every physical group. Every other int is a valid colour.
constexpr int no_color = -1;

/// A cell and one of its local sub-entities (local numbering of module 0).
struct CellEntity {
  Index cell;
  int entity;
};

/// Link from a mesh built by a function of this module to its source mesh(es).
struct MeshLink {
  std::vector<Index> cell;  ///< source cell of each new cell
  std::vector<int> entity;  ///< local sub-entity of the source cell that the new cell is (boundary, entities); empty
                            ///< otherwise
  std::vector<int> mesh;    ///< index of the source mesh of each new cell (concatenate); empty otherwise
  std::vector<Index> node;  ///< source node of each new node, or -1 for a node created by the function
};

template <class T, int Dim, int SpaceDim = Dim>
class Mesh;

/// A mesh built from another one, with its link.
template <class T, int Dim, int SpaceDim>
struct DerivedMesh {
  Mesh<T, Dim, SpaceDim> mesh;
  MeshLink link;
};

}  // namespace fe
