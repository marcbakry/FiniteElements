#pragma once
// Private header of the mesh module: one class per file format, and the helpers they share.

#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "fe/mesh/detail/mesh_data.hpp"
#include "fe/mesh/io.hpp"

namespace fe::detail {

// --- formats ---

/// Gmsh .msh: reads 2.2, 4.1 and 4.2 (text and binary), writes 4.1.
class GmshFormat {
 public:
  static MeshData read(const std::string& path, const ReadOptions& options);
  static void write(const MeshData& data, const std::string& path, const WriteOptions& options);
  static bool storable(const ElementKey& key);
};

/// Medit .mesh: text, elements of orders 1 to 4 (libMeshb keywords), with the *Ordering keywords of libMeshb.
class MeditFormat {
 public:
  static MeshData read(const std::string& path, const ReadOptions& options);
  static void write(const MeshData& data, const std::string& path, const WriteOptions& options);
  static bool storable(const ElementKey& key);
};

/// Legacy VTK .vtk: unstructured grids, text and binary; reads the 4.2 and 5.1 layouts, writes 4.2.
class VtkFormat {
 public:
  static MeshData read(const std::string& path, const ReadOptions& options);
  static void write(const MeshData& data, const std::string& path, const WriteOptions& options);
  static bool storable(const ElementKey& key);
};

/// VTK XML .vtu: unstructured grids, text, base64 and appended data, without compression.
class VtuFormat {
 public:
  static MeshData read(const std::string& path, const ReadOptions& options);
  static void write(const MeshData& data, const std::string& path, const WriteOptions& options);
  static bool storable(const ElementKey& key);
};

// --- node orderings and element types (orderings.cpp) ---

/// Permutation from the node order of a format to ours: ours[i] = theirs[permutation[i]]; empty if the format has no
/// such element. For VTK, the order of VTK 9.1 and later (see swap_hexahedron_edges). Cached; the reference stays valid
/// until the end of the program.
const std::vector<int>& permutation(const ElementKey& key, MeshFormat format);

/// Gmsh element type of a key, or 0.
int gmsh_type(const ElementKey& key);
/// Key of a Gmsh element type, or nothing for a type the framework does not support.
std::optional<ElementKey> gmsh_key(int type);
/// Dimension, number of nodes and name of a Gmsh element type; false for an unknown type.
bool gmsh_type_info(int type, int& dim, int& nodes, const char*& name);

/// VTK cell type of a key (VTK 9 numbering: linear, quadratic or Lagrange cells), or 0.
int vtk_type(const ElementKey& key);
/// Key of a VTK cell with n points (degrees: the HigherOrderDegrees of the cell, or {0, 0, 0}), or nothing for a cell
/// the framework does not support. Pixels and voxels give quadrangles and hexahedra of order 1, whose points are in
/// lexicographic order (see vtk_lexicographic).
std::optional<ElementKey> vtk_key(int type, Index n, const std::array<int, 3>& degrees);
/// Dimension of a VTK cell type, -1 for an unknown type.
int vtk_type_dimension(int type);
/// Orders of a key per direction, padded with zeros: the HigherOrderDegrees of VTK.
std::array<int, 3> vtk_degrees(const ElementKey& key);
/// Before VTK 9.1 (legacy files before version 5.1, XML files before 2.1), the Lagrange hexahedra had their edges 10
/// and 11 swapped: swaps the points of these edges, VTK order, in place (the same call converts both ways).
void swap_hexahedron_edges(const std::array<int, 3>& degrees, long long* points);

/// Key of an equispaced Lagrange element (normalised).
ElementKey lagrange_key(Shape shape, Orders orders);

/// Order of the Medit element that stores a key as it is (1 to 4), or 0.
int medit_order(const ElementKey& key);
/// Default Medit order of the nodes of an element (ViZiR 4's): lattice points along the reference axes, numerators
/// over the order.
std::vector<std::array<int, 3>> medit_points(Shape shape, int order);
/// Permutation from nodes given by their lattice points (numerators over the orders, along the reference axes) to
/// ours: ours[i] = theirs[permutation[i]]; empty if the points are not those of the element, each once.
std::vector<int> lattice_permutation(const ElementKey& key, const std::vector<std::array<int, 3>>& points);

// --- VTK cells (vtk_cells.cpp), shared by the legacy and XML formats ---

class Cursor;

/// Cells of a VTK file.
struct VtkCells {
  std::vector<int> types;
  std::vector<long long> offsets{0};  ///< cell c: points offsets[c] to offsets[c + 1] - 1 of connectivity
  std::vector<long long> connectivity;
  std::vector<std::array<int, 3>> degrees;  ///< HigherOrderDegrees of each cell, or empty

  Index size() const noexcept { return static_cast<Index>(types.size()); }
};

/// Appends the cells to data.blocks (runs of cells of one kind, in the order of the file) with their colours (one per
/// cell, or none), and records the cells the framework does not support. old_hexahedra: Lagrange hexahedra in the
/// order of VTK before 9.1. Errors name the file of `in`.
void vtk_to_blocks(const VtkCells& cells, const std::vector<int>& colors, bool old_hexahedra, const Cursor& in,
                   MeshData& data);

/// Number of VTK cells of the blocks, and number of their points.
std::pair<Index, Index> vtk_sizes(const MeshData& data);

/// Calls f(type, points, n, degrees) for each element of the blocks, its n points in the order of VTK (that of VTK
/// 9.1 and later, or the older one if old_hexahedra).
template <class F>
void for_each_vtk_cell(const MeshData& data, bool old_hexahedra, F&& f) {
  std::vector<long long> theirs;
  for (const ElementBlock& block : data.blocks) {
    const int type = vtk_type(block.key);
    const std::vector<int>& order = permutation(block.key, MeshFormat::vtk);
    const std::array<int, 3> degrees = vtk_degrees(block.key);
    const auto npe = static_cast<std::size_t>(block.nodes_per_element);
    theirs.resize(npe);
    for (Index e = 0; e < block.size(); ++e) {
      const Index* nodes = block.nodes.data() + static_cast<std::size_t>(e) * npe;
      for (std::size_t i = 0; i < npe; ++i) theirs[static_cast<std::size_t>(order[i])] = nodes[i];
      if (old_hexahedra && type == 72) swap_hexahedron_edges(degrees, theirs.data());
      f(type, theirs.data(), npe, degrees);
    }
  }
}

/// True if some block needs the HigherOrderDegrees of VTK (orders that differ per direction).
bool vtk_needs_degrees(const MeshData& data);
/// Colour from a value of a colour array: NaN gives no_color.
int vtk_color(double value);

// --- reading ---

/// Cursor over the bytes of a file, for text and binary parsing.
class Cursor {
 public:
  /// Reads the whole file; throws std::invalid_argument if it cannot be opened.
  Cursor(const std::string& path, const char* what);

  bool at_end() noexcept;
  /// Next word (skips white space); empty at the end.
  std::string_view word();
  /// Next word, which must be `expected`.
  void expect(std::string_view expected);
  /// Rest of the current line, without the end of line; moves to the next line.
  std::string_view line();
  /// Skips white space, then one end of line if present.
  void skip_line();
  double real();
  long long integer();
  /// Skips n bytes.
  void skip_bytes(std::size_t n);
  /// Raw value of sizeof(V) bytes, swapped if the file has the other byte order.
  template <class V>
  V binary() {
    if (position_ + sizeof(V) > buffer_.size()) fail("unexpected end of file");
    V value;
    char bytes[sizeof(V)];
    std::memcpy(bytes, buffer_.data() + position_, sizeof(V));
    if (swap)
      for (std::size_t k = 0; k < sizeof(V) / 2; ++k) std::swap(bytes[k], bytes[sizeof(V) - 1 - k]);
    std::memcpy(&value, bytes, sizeof(V));
    position_ += sizeof(V);
    return value;
  }
  /// Throws std::invalid_argument with the name of the file and the line.
  [[noreturn]] void fail(const std::string& message) const;
  /// Throws std::invalid_argument with the name of the file only.
  [[noreturn]] void fail_file(const std::string& message) const;

  const std::string& buffer() const noexcept { return buffer_; }
  std::size_t position() const noexcept { return position_; }
  void seek(std::size_t position) noexcept { position_ = position; }
  bool swap = false;  ///< the binary data has the other byte order

 private:
  void skip_space() noexcept;
  std::string path_;
  std::string what_;
  std::string buffer_;
  std::size_t position_ = 0;
};

/// Throws std::invalid_argument "<what>: <path>: <message>".
[[noreturn]] void file_error(const char* what, const std::string& path, const std::string& message);

/// Number at the start of `text` (white space first is skipped): parses it, stores it and returns the position after
/// it, or nullptr if there is no number there. The text must be followed by a character that ends a number (the
/// buffers of Cursor end with a null character).
const char* parse_number(const char* text, double& value) noexcept;
const char* parse_number(const char* text, long long& value) noexcept;

/// Version "major.minor" (white space first is skipped); returns false if there is no major number.
bool parse_version(const std::string& text, int& major, int& minor) noexcept;

/// Node numbers of a file (any integers) to indices 0, 1, ... in the order they were given.
class TagIndex {
 public:
  void add(long long tag) { tags_.push_back(tag); }
  /// Builds the index; returns false if a tag appears twice.
  bool build();
  /// Index of a tag, or -1.
  Index find(long long tag) const noexcept;
  Index size() const noexcept { return static_cast<Index>(tags_.size()); }

 private:
  std::vector<long long> tags_;
  long long first_ = 0;
  std::vector<Index> dense_;                     ///< tag - first_ -> index, when the tags are dense enough
  std::vector<std::pair<long long, Index>> sorted_;  ///< otherwise, (tag, index) sorted by tag
};

// --- writing ---

/// File written through a buffer; throws std::invalid_argument if it cannot be created or written.
class OutputFile {
 public:
  OutputFile(const std::string& path, const char* what);
  ~OutputFile();
  OutputFile(const OutputFile&) = delete;
  OutputFile& operator=(const OutputFile&) = delete;
  OutputFile& operator<<(std::string_view text);
  OutputFile& operator<<(const char* text) { return *this << std::string_view(text); }
  OutputFile& operator<<(const std::string& text) { return *this << std::string_view(text); }
  OutputFile& operator<<(char c);
  OutputFile& operator<<(long long value);
  OutputFile& operator<<(int value) { return *this << static_cast<long long>(value); }
  OutputFile& operator<<(long value) { return *this << static_cast<long long>(value); }
  OutputFile& operator<<(unsigned value) { return *this << static_cast<long long>(value); }
  OutputFile& operator<<(unsigned long value) { return *this << static_cast<long long>(value); }
  OutputFile& operator<<(unsigned long long value) { return *this << static_cast<long long>(value); }
  /// A real number with all its digits.
  OutputFile& operator<<(double value);
  /// Raw bytes of a value, in the byte order of the machine, or swapped.
  template <class V>
  void binary(V value, bool swap = false) {
    char bytes[sizeof(V)];
    std::memcpy(bytes, &value, sizeof(V));
    if (swap)
      for (std::size_t k = 0; k < sizeof(V) / 2; ++k) std::swap(bytes[k], bytes[sizeof(V) - 1 - k]);
    write(bytes, sizeof(V));
  }
  void write(const char* bytes, std::size_t n);
  /// Writes what remains and closes the file; throws std::invalid_argument on failure.
  void close();

 private:
  void flush();
  std::string path_;
  std::string what_;
  std::ofstream file_;
  std::string buffer_;
  bool closed_ = false;
};

/// True if the machine stores numbers with the least significant byte first.
bool little_endian() noexcept;

/// Base64 encoding (RFC 4648, with padding), written as the bytes come.
class Base64Writer {
 public:
  explicit Base64Writer(OutputFile& out) : out_(out) {}
  void write(const char* bytes, std::size_t n);
  template <class V>
  void value(V v) {
    char bytes[sizeof(V)];
    std::memcpy(bytes, &v, sizeof(V));
    write(bytes, sizeof(V));
  }
  /// Writes the last bytes, with padding.
  void finish();

 private:
  OutputFile& out_;
  unsigned char pending_[3] = {0, 0, 0};
  int count_ = 0;
};

/// Base64 decoding; a padding character ends a group, so that pieces encoded separately decode as one stream. Other
/// characters (white space) are skipped.
std::string base64_decode(std::string_view text);

}  // namespace fe::detail
