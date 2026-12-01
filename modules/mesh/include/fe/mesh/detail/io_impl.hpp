#pragma once
/// \file
/// Internal: definitions of read_mesh and write_mesh (included by fe/mesh/io.hpp). The formats themselves are compiled
/// in the library (src/io); these templates convert between a mesh and the content of a file (detail::MeshData).

#include <algorithm>
#include <cmath>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "fe/mesh/detail/mesh_data.hpp"
#include "fe/reference/warning.hpp"

namespace fe {
namespace detail {

inline const char* format_name(MeshFormat format) noexcept {
  switch (format) {
    case MeshFormat::gmsh:
      return "Gmsh";
    case MeshFormat::medit:
      return "Medit";
    case MeshFormat::vtk:
      return "legacy VTK";
    default:
      return "VTU";
  }
}

/// "Lagrange triangle of order 2", for messages.
inline std::string describe(const ElementKey& key) {
  std::string orders;
  const int dim = fe::dimension(key.shape);
  for (int a = 0; a < (key.orders.isotropic() ? 1 : dim); ++a)
    orders += (a > 0 ? " x " : "") + std::to_string(key.orders[a]);
  return std::string(detail::name(key.family)) + " " + detail::name(key.shape) + " of order " + orders;
}

/// The mesh made of the elements of dimension Dim of a file, coloured by the other elements. Consumes `data`.
template <class T, int Dim, int SpaceDim>
Mesh<T, Dim, SpaceDim> mesh_of(MeshData& data, const std::string& path) {
  const std::string where = "read_mesh: " + path + ": ";
  for (const UnsupportedElements& u : data.unsupported)
    if (u.dim <= Dim)
      invalid_argument(where + std::to_string(u.count) + " elements " + u.name +
                       ": the framework does not support this kind of element");

  // Cells: the blocks of dimension Dim
  std::array<bool, 4> present{false, false, false, false};
  for (const ElementBlock& block : data.blocks) present[static_cast<std::size_t>(fe::dimension(block.key.shape))] = true;
  if (!data.blocks.empty() && !present[Dim]) {
    std::string dims;
    for (int d = 0; d < 4; ++d)
      if (present[static_cast<std::size_t>(d)]) dims += (dims.empty() ? "" : ", ") + std::to_string(d);
    invalid_argument(where + "no element of dimension " + std::to_string(Dim) + " (the file has elements of dimension " +
                     dims + ")");
  }

  // The nodes of the cells, in the order of the file
  const Index file_nodes = data.num_nodes();
  std::vector<Index> number(static_cast<std::size_t>(file_nodes), -1);
  for (const ElementBlock& block : data.blocks)
    if (fe::dimension(block.key.shape) == Dim)
      for (Index node : block.nodes) number[static_cast<std::size_t>(node)] = 0;
  Index used = 0;
  for (Index& n : number)
    if (n == 0) n = used++;

  // Coordinates: those beyond SpaceDim must be zero, up to round-off
  double largest = 0;
  for (Index i = 0; i < file_nodes; ++i)
    if (number[static_cast<std::size_t>(i)] >= 0)
      for (int c = 0; c < 3; ++c) largest = std::max(largest, std::abs(data.coordinates[static_cast<std::size_t>(3 * i + c)]));
  const double tolerance = 1e-10 * largest;
  PointMatrix<T, SpaceDim> nodes(SpaceDim, used);
  for (Index i = 0; i < file_nodes; ++i) {
    const Index n = number[static_cast<std::size_t>(i)];
    if (n < 0) continue;
    const double* x = data.coordinates.data() + 3 * i;
    for (int c = 0; c < SpaceDim; ++c) nodes(c, n) = static_cast<T>(x[c]);
    for (int c = SpaceDim; c < 3; ++c)
      if (std::abs(x[c]) > tolerance)
        invalid_argument(where + "a node has a nonzero coordinate " + std::to_string(c) + " (" + std::to_string(x[c]) +
                         "): read the mesh into a space of dimension " + std::to_string(c + 1));
  }
  Mesh<T, Dim, SpaceDim> mesh(std::move(nodes));
  for (ElementBlock& block : data.blocks) {
    if (fe::dimension(block.key.shape) != Dim) continue;
    for (Index& node : block.nodes) node = number[static_cast<std::size_t>(node)];
    const Eigen::Map<const IndexMatrix> cells(block.nodes.data(), block.nodes_per_element, block.size());
    mesh.add_cells(block.key, cells, block.colors);
  }
  for (int d = 0; d <= Dim; ++d) mesh.color_names(d) = std::move(data.names[static_cast<std::size_t>(d)]);

  if constexpr (Dim >= 1) {
    std::array<Index, 4> unmatched{0, 0, 0, 0};
    // Nodes: the colours of the file nodes, then the point elements
    {
      Eigen::Ref<Eigen::VectorXi> node_colors = mesh.colors(0);
      if (!data.node_colors.empty())
        for (Index i = 0; i < file_nodes; ++i)
          if (number[static_cast<std::size_t>(i)] >= 0)
            node_colors[number[static_cast<std::size_t>(i)]] = data.node_colors[static_cast<std::size_t>(i)];
      for (const ElementBlock& block : data.blocks) {
        if (block.key.shape != Shape::point) continue;
        for (Index e = 0; e < block.size(); ++e) {
          const Index n = number[static_cast<std::size_t>(block.nodes[static_cast<std::size_t>(e)])];
          if (n < 0)
            ++unmatched[0];
          else
            node_colors[n] = block.colors[static_cast<std::size_t>(e)];
        }
      }
    }
    // Edges and faces: found by their vertices
    for (int d = 1; d < Dim; ++d) {
      if (!present[static_cast<std::size_t>(d)]) continue;
      std::unordered_map<EntityKey, Index, EntityKeyHash> entities;
      entities.reserve(static_cast<std::size_t>(mesh.num_entities(d)));
      for (Index e = 0; e < mesh.num_entities(d); ++e) {
        EntityKey key;
        const Span<Index> vertices = mesh.entity_vertices(d, e);
        std::copy(vertices.begin(), vertices.end(), key.vertices.begin());
        entities.emplace(key, e);
      }
      Eigen::Ref<Eigen::VectorXi> colors = mesh.colors(d);
      for (const ElementBlock& block : data.blocks) {
        if (fe::dimension(block.key.shape) != d) continue;
        const std::vector<int>& positions = vertex_positions(block.key);
        const auto nv = positions.size();
        for (Index e = 0; e < block.size(); ++e) {
          EntityKey key;
          bool inside = true;
          for (std::size_t k = 0; k < nv; ++k) {
            const Index node = block.nodes[static_cast<std::size_t>(e * block.nodes_per_element + positions[k])];
            key.vertices[k] = number[static_cast<std::size_t>(node)];
            inside = inside && key.vertices[k] >= 0;
          }
          std::sort(key.vertices.begin(), key.vertices.begin() + static_cast<std::ptrdiff_t>(nv));
          const auto found = inside ? entities.find(key) : entities.end();
          if (found == entities.end())
            ++unmatched[static_cast<std::size_t>(d)];
          else
            colors[found->second] = block.colors[static_cast<std::size_t>(e)];
        }
      }
    }
    static constexpr const char* kinds[] = {"nodes", "edges", "faces"};
    for (int d = 0; d < Dim; ++d)
      if (unmatched[static_cast<std::size_t>(d)] > 0)
        warn(where + std::to_string(unmatched[static_cast<std::size_t>(d)]) + " elements of dimension " +
             std::to_string(d) + " are not " + kinds[d] + " of the cells: their colours are ignored");
  }
  return mesh;
}

/// The content of the file of a mesh. Cells the format cannot store are written as equispaced Lagrange cells, with
/// new nodes (the vertices excepted), where the point data are interpolated.
template <class T, int Dim, int SpaceDim>
void data_of(const Mesh<T, Dim, SpaceDim>& mesh, const std::string& path, MeshFormat format,
             const std::vector<DataArray<T>>& arrays, const WriteOptions& options, MeshData& data) {
  const std::string where = "write_mesh: " + path + ": ";
  const Index num_nodes = mesh.num_nodes(), num_cells = mesh.num_cells();

  // Data arrays: one column per item (components = rows), or one value per item
  std::vector<int> components;
  std::vector<bool> by_columns;
  for (const DataArray<T>& a : arrays) {
    const Index items = a.on_cells ? num_cells : num_nodes;
    if (a.name.empty()) invalid_argument(where + "a data array has no name");
    if ((format == MeshFormat::vtk || format == MeshFormat::vtu) && a.name == options.color_array)
      invalid_argument(where + "the data array \"" + a.name + "\" has the name of the colour arrays (WriteOptions::color_array)");
    if (a.cols == items && a.rows >= 1) {
      components.push_back(static_cast<int>(a.rows));
      by_columns.push_back(true);
    } else if (a.cols == 1 && a.rows == items) {
      components.push_back(1);
      by_columns.push_back(false);
    } else {
      invalid_argument(where + "the data array \"" + a.name + "\" is " + std::to_string(a.rows) + " x " +
                       std::to_string(a.cols) + ": expected one column (or one value) per " +
                       (a.on_cells ? "cell (" : "node (") + std::to_string(items) + ")");
    }
  }

  // Kinds of cells, and how they are written
  struct Kind {
    ElementKey key;
    ScalarElement<T, Dim> written;
    bool resampled;
    Matrix<T> basis;               ///< resampled: basis of the cell at the nodes of the written element
    std::vector<int> cell_vertex;  ///< resampled: for each node of the written element, the cell node of the same
                                   ///< vertex, or -1
  };
  std::vector<Kind> kinds;
  std::vector<int> kind_of(static_cast<std::size_t>(num_cells));
  Index resampled_cells = 0;
  for (Index c = 0; c < num_cells; ++c) {
    const ElementKey& key = mesh.cell_key(c);
    std::size_t k = 0;
    while (k < kinds.size() && kinds[k].key != key) ++k;
    if (k == kinds.size()) {
      const std::optional<ElementKey> written = written_key(key, format);
      if (!written) invalid_argument(where + "the " + format_name(format) + " format cannot store " + describe(key) + " cells");
      const ScalarElement<T, Dim> element(*written);
      const bool resampled = *written != key;
      Matrix<T> basis;
      std::vector<int> cell_vertex;
      if (resampled) {
        const ScalarElement<T, Dim>& source = mesh.cell_element(c);
        basis = source.bf(element.dof_points());
        cell_vertex.assign(static_cast<std::size_t>(element.size()), -1);
        for (int v = 0; v < fe::num_vertices(key.shape); ++v)
          cell_vertex[static_cast<std::size_t>(element.entity_dofs(0, v)[0])] = source.entity_dofs(0, v)[0];
      }
      kinds.push_back(Kind{key, element, resampled, std::move(basis), std::move(cell_vertex)});
    }
    kind_of[static_cast<std::size_t>(c)] = static_cast<int>(k);
    if (kinds[k].resampled) ++resampled_cells;
  }

  // Nodes: those of the mesh, then the new nodes of the resampled cells
  data.space_dim = SpaceDim;
  data.cell_dim = Dim;
  data.coordinates.assign(static_cast<std::size_t>(3 * num_nodes), 0.0);
  const PointMatrix<T, SpaceDim>& x = mesh.nodes();
  for (Index i = 0; i < num_nodes; ++i)
    for (int c = 0; c < SpaceDim; ++c) data.coordinates[static_cast<std::size_t>(3 * i + c)] = static_cast<double>(x(c, i));
  struct NewNode {
    Index cell;
    int point;  ///< node of the written element of the cell
  };
  std::vector<NewNode> created;
  std::vector<Index> written_nodes;   ///< nodes of the resampled cells, cell after cell
  std::vector<Index> written_offset;  ///< first of them for each cell, or -1
  if (resampled_cells > 0) {
    written_offset.assign(static_cast<std::size_t>(num_cells), -1);
    Eigen::Matrix<T, SpaceDim, Eigen::Dynamic> X;
    for (Index c = 0; c < num_cells; ++c) {
      const Kind& kind = kinds[static_cast<std::size_t>(kind_of[static_cast<std::size_t>(c)])];
      if (!kind.resampled) continue;
      const Span<Index> cell_nodes = mesh.cell_nodes(c);
      X.resize(SpaceDim, cell_nodes.size());
      for (Index k = 0; k < cell_nodes.size(); ++k) X.col(k) = x.col(cell_nodes[k]);
      written_offset[static_cast<std::size_t>(c)] = static_cast<Index>(written_nodes.size());
      for (int p = 0; p < kind.written.size(); ++p) {
        const int vertex = kind.cell_vertex[static_cast<std::size_t>(p)];
        if (vertex >= 0) {
          written_nodes.push_back(cell_nodes[vertex]);
          continue;
        }
        written_nodes.push_back(num_nodes + static_cast<Index>(created.size()));
        created.push_back({c, p});
        const Eigen::Matrix<T, SpaceDim, 1> point = X * kind.basis.col(p);
        for (int a = 0; a < SpaceDim; ++a) data.coordinates.push_back(static_cast<double>(point(a)));
        for (int a = SpaceDim; a < 3; ++a) data.coordinates.push_back(0.0);
      }
    }
    warn(where + std::to_string(resampled_cells) + " cells are written as equispaced Lagrange cells, which the " +
         format_name(format) + " format stores, with new nodes for each cell");
  }
  // Nodes of cell c as written: a pointer to them
  const auto nodes_of = [&](Index c) -> const Index* {
    if (!written_offset.empty() && written_offset[static_cast<std::size_t>(c)] >= 0)
      return written_nodes.data() + written_offset[static_cast<std::size_t>(c)];
    return mesh.cell_nodes(c).begin();
  };

  // Cells: runs of cells written with the same key
  const std::vector<int>& cell_colors = mesh.colors(Dim);
  const auto append = [&data](const ElementKey& key, int size, const Index* nodes, int color) {
    if (data.blocks.empty() || data.blocks.back().key != key) data.blocks.push_back(ElementBlock{key, size, {}, {}});
    ElementBlock& block = data.blocks.back();
    block.nodes.insert(block.nodes.end(), nodes, nodes + size);
    block.colors.push_back(color);
  };
  for (Index c = 0; c < num_cells; ++c) {
    const Kind& kind = kinds[static_cast<std::size_t>(kind_of[static_cast<std::size_t>(c)])];
    append(kind.written.key(), kind.written.size(), nodes_of(c), cell_colors[static_cast<std::size_t>(c)]);
  }

  // Coloured faces and edges: the traces of their first cell
  std::vector<Index> entity_nodes;
  for (int d = Dim - 1; d >= 1; --d) {
    const std::vector<int>& colors = mesh.colors(d);
    for (std::size_t e = 0; e < colors.size(); ++e) {
      if (colors[e] == no_color) continue;
      const CellEntity owner = mesh.entity_cells(d, static_cast<Index>(e))[0];
      const Kind& kind = kinds[static_cast<std::size_t>(kind_of[static_cast<std::size_t>(owner.cell)])];
      const Trace& trace = kind.written.trace(d, owner.entity);
      const ElementKey key = normalize(trace.element);
      if (!storable(key, format))
        invalid_argument(where + "the " + format_name(format) + " format cannot store " + describe(key) + " elements");
      const Index* cell_nodes = nodes_of(owner.cell);
      entity_nodes.clear();
      for (int dof : trace.dofs) entity_nodes.push_back(cell_nodes[dof]);
      append(key, static_cast<int>(entity_nodes.size()), entity_nodes.data(), colors[e]);
    }
  }

  // Colours of the nodes, names
  if constexpr (Dim >= 1) {
    const std::vector<int>& node_colors = mesh.colors(0);
    if (std::any_of(node_colors.begin(), node_colors.end(), [](int c) { return c != no_color; })) {
      data.node_colors = node_colors;
      data.node_colors.resize(static_cast<std::size_t>(data.num_nodes()), no_color);
    }
  }
  for (int d = 0; d <= Dim; ++d) data.names[static_cast<std::size_t>(d)] = mesh.color_names(d);

  // Data arrays; the point data of the new nodes are interpolated
  for (std::size_t k = 0; k < arrays.size(); ++k) {
    const DataArray<T>& a = arrays[k];
    const auto m = static_cast<std::size_t>(components[k]);
    const Index items = a.on_cells ? num_cells : num_nodes;
    const auto value = [&a](Index row, Index col) {
      return static_cast<double>(a.row_major ? a.data[row * a.cols + col] : a.data[col * a.rows + row]);
    };
    DataField field{a.name, a.on_cells, components[k], {}};
    field.values.resize(static_cast<std::size_t>(items) * m + (a.on_cells ? 0 : created.size() * m));
    for (Index j = 0; j < items; ++j)
      for (std::size_t i = 0; i < m; ++i)
        field.values[static_cast<std::size_t>(j) * m + i] = by_columns[k] ? value(static_cast<Index>(i), j) : value(j, 0);
    if (!a.on_cells)
      for (std::size_t n = 0; n < created.size(); ++n) {
        const Kind& kind = kinds[static_cast<std::size_t>(kind_of[static_cast<std::size_t>(created[n].cell)])];
        const Span<Index> cell_nodes = mesh.cell_nodes(created[n].cell);
        for (std::size_t i = 0; i < m; ++i) {
          double sum = 0;
          for (Index s = 0; s < cell_nodes.size(); ++s)
            sum += field.values[static_cast<std::size_t>(cell_nodes[s]) * m + i] *
                   static_cast<double>(kind.basis(s, created[n].point));
          field.values[static_cast<std::size_t>(items + static_cast<Index>(n)) * m + i] = sum;
        }
      }
    data.fields.push_back(std::move(field));
  }
}

}  // namespace detail

template <class T, int Dim, int SpaceDim>
Mesh<T, Dim, SpaceDim> read_mesh(const std::string& path, const ReadOptions& options) {
  detail::MeshData data = detail::read_file(path, options);
  return detail::mesh_of<T, Dim, SpaceDim>(data, path);
}

template <class T, int Dim, int SpaceDim>
void write_mesh(const Mesh<T, Dim, SpaceDim>& mesh, const std::string& path, const std::vector<DataArray<T>>& data,
                const WriteOptions& options) {
  const MeshFormat format = detail::format_of(path);
  detail::MeshData content;
  detail::data_of(mesh, path, format, data, options, content);
  detail::write_file(content, path, options);
}

}  // namespace fe

#if FE_EXTERN_TEMPLATES
namespace fe {
#define FE_DECLARE_MESH_IO(T, Dim, SpaceDim)                                                                      \
  extern template Mesh<T, Dim, SpaceDim> read_mesh<T, Dim, SpaceDim>(const std::string&, const ReadOptions&); \
  extern template void write_mesh<T, Dim, SpaceDim>(const Mesh<T, Dim, SpaceDim>&, const std::string&,          \
                                                    const std::vector<DataArray<T>>&, const WriteOptions&);
FE_FOR_EACH_MESH(FE_DECLARE_MESH_IO)
#undef FE_DECLARE_MESH_IO
}  // namespace fe
#endif
