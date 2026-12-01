#pragma once
/// \file
/// Internal: the content of a mesh file whatever its format, and the readers and writers of the formats (compiled in
/// the library, one class per format in src/io).

#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "fe/elements/family.hpp"
#include "fe/mesh/types.hpp"

namespace fe {
enum class MeshFormat : std::uint8_t;
struct ReadOptions;
struct WriteOptions;
}  // namespace fe

namespace fe::detail {

/// Elements of one kind, in the node order of the framework.
struct ElementBlock {
  ElementKey key;               ///< normalised Lagrange or serendipity element of module 1
  int nodes_per_element = 0;
  std::vector<Index> nodes;     ///< nodes of each element (indices of MeshData nodes), element after element
  std::vector<int> colors;      ///< one per element

  Index size() const noexcept { return static_cast<Index>(colors.size()); }
};

/// Values on the nodes or on the cells: components per item, item after item.
struct DataField {
  std::string name;
  bool on_cells = false;
  int components = 1;
  std::vector<double> values;
};

/// Elements of a file that the framework does not support.
struct UnsupportedElements {
  int dim;
  std::string name;
  Index count;
};

/// Content of a mesh file, whatever its format.
struct MeshData {
  int space_dim = 3;                                ///< written: number of coordinates that matter (1 to 3)
  std::vector<double> coordinates;                  ///< 3 per node
  std::vector<int> node_colors;                     ///< one per node, or empty
  std::vector<ElementBlock> blocks;                 ///< elements of every dimension
  std::array<std::map<int, std::string>, 4> names;  ///< physical names, per dimension
  int cell_dim = -1;                                ///< written: dimension of the cells (the other blocks colour entities)
  std::vector<DataField> fields;                    ///< written: cell fields follow the blocks of dimension cell_dim
  std::vector<UnsupportedElements> unsupported;     ///< read

  Index num_nodes() const noexcept { return static_cast<Index>(coordinates.size() / 3); }
};

/// Format of a file, from the extension of its name. Throws std::invalid_argument for another extension.
MeshFormat format_of(const std::string& path);
/// Reads a file. Throws std::invalid_argument if it cannot be read.
MeshData read_file(const std::string& path, const ReadOptions& options);
/// Writes a file; every block must be storable in its format.
void write_file(const MeshData& data, const std::string& path, const WriteOptions& options);
/// True if the format stores elements of this kind (normalised key) as they are.
bool storable(const ElementKey& key, MeshFormat format);
/// Local positions of the vertices in the node list of an element of this kind.
const std::vector<int>& vertex_positions(const ElementKey& key);
/// Key under which a cell of this kind is written in a format: the key itself if the format stores it, otherwise the
/// equispaced Lagrange element of the same orders, or of the largest order; nothing if the format stores none of them.
std::optional<ElementKey> written_key(const ElementKey& key, MeshFormat format);

}  // namespace fe::detail
