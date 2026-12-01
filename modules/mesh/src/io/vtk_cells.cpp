// Cells of the VTK formats (legacy and XML): from the cells of a file to blocks, and back.

#include <cmath>
#include <map>
#include <string>
#include <vector>

#include "formats.hpp"

namespace fe::detail {

void vtk_to_blocks(const VtkCells& cells, const std::vector<int>& colors, bool old_hexahedra, const Cursor& in,
                   MeshData& data) {
  // Points of pixels and voxels in the order of quadrangles and hexahedra.
  static constexpr int pixel[4] = {0, 1, 3, 2};
  static constexpr int voxel[8] = {0, 1, 3, 2, 4, 5, 7, 6};
  const Index num_nodes = data.num_nodes();
  std::map<int, Index> unsupported;
  std::vector<long long> theirs;
  int last_type = -1;
  Index last_count = -1;
  std::array<int, 3> last_degrees{-1, -1, -1};
  std::optional<ElementKey> key;
  const std::vector<int>* order = nullptr;
  for (Index c = 0; c < cells.size(); ++c) {
    const int type = cells.types[static_cast<std::size_t>(c)];
    const long long first = cells.offsets[static_cast<std::size_t>(c)];
    const Index count = cells.offsets[static_cast<std::size_t>(c) + 1] - first;
    if (type == 0) continue;  // empty cell
    const std::array<int, 3> degrees =
        cells.degrees.empty() ? std::array<int, 3>{0, 0, 0} : cells.degrees[static_cast<std::size_t>(c)];
    if (type != last_type || count != last_count || degrees != last_degrees) {
      last_type = type;
      last_count = count;
      last_degrees = degrees;
      key = vtk_key(type, count, degrees);
      if (key) order = &permutation(*key, MeshFormat::vtk);
    }
    if (!key) {
      if (vtk_type_dimension(type) < 0) in.fail_file("unknown VTK cell type " + std::to_string(type));
      ++unsupported[type];
      continue;
    }
    if (data.blocks.empty() || data.blocks.back().key != *key)
      data.blocks.push_back(ElementBlock{*key, static_cast<int>(count), {}, {}});
    ElementBlock& block = data.blocks.back();
    theirs.assign(cells.connectivity.begin() + first, cells.connectivity.begin() + first + count);
    for (long long node : theirs)
      if (node < 0 || node >= num_nodes)
        in.fail_file("cell " + std::to_string(c) + ": point " + std::to_string(node) + " out of range");
    if (type == 8 || type == 11) {
      const std::vector<long long> lexicographic = theirs;
      for (Index k = 0; k < count; ++k)
        theirs[static_cast<std::size_t>(k)] = lexicographic[static_cast<std::size_t>(type == 8 ? pixel[k] : voxel[k])];
    }
    if (old_hexahedra && type == 72) swap_hexahedron_edges(vtk_degrees(*key), theirs.data());
    for (int position : *order) block.nodes.push_back(theirs[static_cast<std::size_t>(position)]);
    block.colors.push_back(colors.empty() ? no_color : colors[static_cast<std::size_t>(c)]);
  }
  for (const auto& [type, n] : unsupported)
    data.unsupported.push_back({vtk_type_dimension(type), "VTK cell type " + std::to_string(type), n});
}

std::pair<Index, Index> vtk_sizes(const MeshData& data) {
  Index cells = 0, points = 0;
  for (const ElementBlock& block : data.blocks) {
    cells += block.size();
    points += block.size() * block.nodes_per_element;
  }
  return {cells, points};
}

bool vtk_needs_degrees(const MeshData& data) {
  for (const ElementBlock& block : data.blocks)
    if (!block.key.orders.isotropic()) return true;
  return false;
}

int vtk_color(double value) {
  if (std::isnan(value)) return no_color;
  return static_cast<int>(std::lround(value));
}

}  // namespace fe::detail
