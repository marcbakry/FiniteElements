#pragma once
/// \file
/// Reading and writing meshes: Gmsh (.msh), Medit (.mesh), legacy VTK (.vtk) and VTU (.vtu) files.

#include <Eigen/Core>

#include <cstdint>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "fe/mesh/mesh.hpp"

namespace fe {

/// File formats, chosen from the extension of the file name.
enum class MeshFormat : std::uint8_t {
  gmsh,   ///< .msh: read 2.2, 4.1 and 4.2, text and binary; written 4.1
  medit,  ///< .mesh: text, elements of orders 1 to 4 (libMeshb keywords: TrianglesP2, HexahedraQ4, ...); the node
          ///< order of the high-order elements comes from the *Ordering keywords, ViZiR 4's default order without them
  vtk,    ///< .vtk: legacy VTK unstructured grid, text and binary; written in the classic 4.2 layout
  vtu     ///< .vtu: XML VTK unstructured grid, text, base64 or appended data, without compression
};

/// Options of read_mesh.
struct ReadOptions {
  std::string color_array = "color";  ///< VTK and VTU: cell and point arrays holding the colours
  bool elementary_tags = false;       ///< Gmsh: colour = elementary tag instead of physical tag
};

/// Options of write_mesh.
struct WriteOptions {
  bool binary = false;                ///< Gmsh 4.1 binary, legacy VTK binary, VTU base64; ignored for Medit
  std::string color_array = "color";  ///< VTK and VTU
};

/// A named array written with a mesh, referenced without copy: one value per node (or per cell) for a vector, one
/// column per node (or per cell) for a matrix. `values` must stay alive during the call to write_mesh.
template <class T>
struct DataArray {
  template <class Derived>
  DataArray(std::string name, const Eigen::PlainObjectBase<Derived>& values, bool on_cells = false)
      : name(std::move(name)),
        data(values.data()),
        rows(values.rows()),
        cols(values.cols()),
        row_major(Derived::IsRowMajor),
        on_cells(on_cells) {
    static_assert(std::is_same_v<typename Derived::Scalar, T>, "DataArray: the values must have the scalar type T");
  }

  std::string name;
  const T* data;
  Eigen::Index rows, cols;
  bool row_major;
  bool on_cells;
};

/// Reads a file (format from the extension). Its elements of dimension Dim become the cells; its elements of lower
/// dimension colour the faces, edges and nodes of those cells (an element of lower dimension that is not an entity of
/// the cells is ignored with a warning), and elements of higher dimension are ignored. Only the nodes used by the
/// cells are kept, in the order of the file. Colours: Gmsh physical tag (or elementary tag on request), Medit
/// reference, VTK and VTU arrays named options.color_array; an entity outside every physical group, or a file without
/// colours, gives fe::no_color. Medit: the *Ordering keywords may come before or after their elements. Throws
/// std::invalid_argument for a file that cannot be read, an element the framework does not support among the
/// dimensions read, coordinates beyond SpaceDim that are not zero, or a Medit file of Bezier control points
/// (BezierBasis 1).
template <class T, int Dim, int SpaceDim = Dim>
Mesh<T, Dim, SpaceDim> read_mesh(const std::string& path, const ReadOptions& options = {});

/// Writes a mesh, its colours and data arrays (format from the extension). The coloured faces and edges are written
/// as elements of lower dimension (in VTK and VTU, extra cells, which get NaN in the cell data arrays, or 0 with a
/// warning in legacy VTK text files, where VTK cannot read NaN), and the colours of the nodes as Gmsh point elements,
/// Medit references or a VTK and VTU point array. Data arrays go to VTK and VTU
/// (point and cell data) and to Gmsh ($NodeData, $ElementData, padded to 1, 3 or 9 components); Medit ignores them
/// with a warning. A cell the format cannot store is written as the equispaced Lagrange element of its largest order
/// (new nodes for each cell), with a warning; throws std::invalid_argument if even that is impossible. Medit: the
/// elements of order 2 or more are written in ViZiR 4's default order, each kind preceded by its *Ordering keyword;
/// the elements of order 1 are written without ordering keyword. VTK and VTU store pyramids of order 1 only (VTK 9.3
/// has no Lagrange pyramid), so a pyramid of higher order throws there; prisms of any order are Lagrange wedges. The hanging facets of a non-conforming mesh are not
/// written: a mesh read back is conforming, its hanging facets being boundary facets.
template <class T, int Dim, int SpaceDim>
void write_mesh(const Mesh<T, Dim, SpaceDim>& mesh, const std::string& path,
                const std::vector<DataArray<T>>& data = {}, const WriteOptions& options = {});

/// Permutation from the node order of a file format to ours for one kind of cell: ours[i] = theirs[permutation[i]].
/// Used by the readers and writers, public for users with their own readers; for Medit, ViZiR 4's default order (the
/// one written). Throws std::invalid_argument if the format has no such element.
Indices node_permutation(const ElementKey& key, MeshFormat format);

}  // namespace fe

#include "fe/mesh/detail/io_impl.hpp"
