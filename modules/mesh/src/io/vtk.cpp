// Legacy VTK .vtk files: unstructured grids, text and binary (big-endian). Reads the layouts of the versions up to 4.2
// (cells as lists) and of version 5.1 (offsets and connectivity); writes version 4.2.

#include <algorithm>
#include <cctype>
#include <climits>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

#include "fe/reference/warning.hpp"
#include "formats.hpp"

namespace fe::detail {
namespace {

constexpr const char* reading = "read_mesh";
constexpr const char* writing = "write_mesh";

std::string upper(std::string_view word) {
  std::string out(word);
  std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
  return out;
}

/// Decodes the %XX escapes of VTK names.
std::string decode_name(std::string_view name) {
  std::string out;
  for (std::size_t i = 0; i < name.size(); ++i) {
    if (name[i] == '%' && i + 2 < name.size() && std::isxdigit(static_cast<unsigned char>(name[i + 1])) &&
        std::isxdigit(static_cast<unsigned char>(name[i + 2]))) {
      out += static_cast<char>(std::stoi(std::string(name.substr(i + 1, 2)), nullptr, 16));
      i += 2;
    } else {
      out += name[i];
    }
  }
  return out;
}

/// Escapes the characters that VTK names cannot hold.
std::string encode_name(const std::string& name) {
  std::string out;
  for (const char c : name) {
    const auto u = static_cast<unsigned char>(c);
    if (u <= ' ' || u > '~' || c == '%' || c == '"') {
      char text[4];
      std::snprintf(text, sizeof(text), "%%%02X", u);
      out += text;
    } else {
      out += c;
    }
  }
  return out.empty() ? std::string("unnamed") : out;
}

double ascii_value(Cursor& in, double) { return in.real(); }
long long ascii_value(Cursor& in, long long) { return in.integer(); }

/// Reads n values of a legacy array of the given type; binary data starts on the next line.
template <class Out>
void read_values(Cursor& in, bool binary, const std::string& type, std::size_t n, std::vector<Out>& out) {
  out.resize(n);
  if (!binary) {
    for (Out& value : out) value = ascii_value(in, Out());
    return;
  }
  in.skip_line();
  const auto read = [&](auto tag) {
    using V = decltype(tag);
    for (Out& value : out) value = static_cast<Out>(in.binary<V>());
  };
  if (type == "unsigned_char" || type == "vtktypeuint8")
    read(std::uint8_t());
  else if (type == "char" || type == "signed_char" || type == "vtktypeint8")
    read(std::int8_t());
  else if (type == "unsigned_short" || type == "vtktypeuint16")
    read(std::uint16_t());
  else if (type == "short" || type == "vtktypeint16")
    read(std::int16_t());
  else if (type == "unsigned_int" || type == "vtktypeuint32")
    read(std::uint32_t());
  else if (type == "int" || type == "vtkIdType" || type == "vtktypeint32")
    read(std::int32_t());
  else if (type == "unsigned_long" || type == "unsigned_long_long" || type == "vtktypeuint64")
    read(std::uint64_t());
  else if (type == "long" || type == "long_long" || type == "vtktypeint64")
    read(std::int64_t());
  else if (type == "float" || type == "vtktypefloat32")
    read(float());
  else if (type == "double" || type == "vtktypefloat64")
    read(double());
  else if (type == "bit") {
    const std::size_t start = in.position();
    in.skip_bytes((n + 7) / 8);
    for (std::size_t i = 0; i < n; ++i)
      out[i] = static_cast<Out>((static_cast<unsigned char>(in.buffer()[start + i / 8]) >> (7 - i % 8)) & 1);
  } else {
    in.fail("unsupported data type \"" + type + "\"");
  }
}

class VtkReader {
 public:
  VtkReader(const std::string& path, const ReadOptions& options) : in_(path, reading), options_(options) {}

  MeshData read() {
    header();
    while (!in_.at_end()) {
      const std::string keyword = upper(in_.word());
      if (keyword == "POINTS")
        points();
      else if (keyword == "CELLS")
        cells();
      else if (keyword == "CELL_TYPES")
        cell_types();
      else if (keyword == "CELL_DATA" || keyword == "POINT_DATA")
        attribute_data(keyword == "CELL_DATA");
      else if (keyword == "FIELD")
        field();
      else if (keyword == "SCALARS")
        scalars();
      else if (keyword == "VECTORS" || keyword == "NORMALS")
        named_array(3);
      else if (keyword == "TENSORS")
        named_array(9);
      else if (keyword == "TENSORS6")
        named_array(6);
      else if (keyword == "GLOBAL_IDS" || keyword == "PEDIGREE_IDS" || keyword == "EDGE_FLAGS")
        named_array(1);
      else if (keyword == "TEXTURE_COORDINATES")
        texture_coordinates();
      else if (keyword == "COLOR_SCALARS")
        color_scalars();
      else if (keyword == "LOOKUP_TABLE")
        lookup_table();
      else if (keyword == "METADATA")
        metadata();
      else
        in_.fail("unexpected \"" + keyword + "\"");
    }
    if (cells_.offsets.size() != cell_types_.size() + 1)
      in_.fail_file("CELLS and CELL_TYPES give different numbers of cells");
    cells_.types = std::move(cell_types_);
    if (!cell_colors_.empty() && static_cast<Index>(cell_colors_.size()) != cells_.size()) cell_colors_.clear();
    if (!point_colors_.empty()) {
      if (static_cast<Index>(point_colors_.size()) != data_.num_nodes())
        in_.fail_file("the colour array of the points has the wrong size");
      data_.node_colors = std::move(point_colors_);
    }
    const bool old_hexahedra = major_ < 5 || (major_ == 5 && minor_ < 1);
    vtk_to_blocks(cells_, cell_colors_, old_hexahedra, in_, data_);
    return std::move(data_);
  }

 private:
  void header() {
    const std::string_view first = in_.line();
    const std::string_view prefix = "# vtk DataFile Version";
    if (first.substr(0, prefix.size()) != prefix) in_.fail("not a legacy VTK file");
    const std::string version(first.substr(prefix.size()));
    if (!parse_version(version, major_, minor_)) in_.fail("invalid version");
    in_.line();  // title
    const std::string format = upper(in_.word());
    if (format != "ASCII" && format != "BINARY") in_.fail("expected ASCII or BINARY");
    binary_ = format == "BINARY";
    in_.swap = little_endian();  // binary data are big-endian
    if (upper(in_.word()) != "DATASET") in_.fail("expected DATASET");
    const std::string dataset = upper(in_.word());
    if (dataset != "UNSTRUCTURED_GRID")
      in_.fail("only unstructured grids are supported, not " + dataset);
  }

  void points() {
    const long long n = in_.integer();
    const std::string type(in_.word());
    read_values(in_, binary_, type, static_cast<std::size_t>(3 * n), data_.coordinates);
  }

  void cells() {
    const long long a = in_.integer(), b = in_.integer();
    const std::size_t mark = in_.position();
    if (upper(in_.word()) == "OFFSETS") {  // version 5.1
      const std::string offsets_type(in_.word());
      read_values(in_, binary_, offsets_type, static_cast<std::size_t>(a), cells_.offsets);
      std::string keyword = upper(in_.word());
      if (keyword == "METADATA") {
        metadata();
        keyword = upper(in_.word());
      }
      if (keyword != "CONNECTIVITY") in_.fail("expected CONNECTIVITY");
      const std::string connectivity_type(in_.word());
      read_values(in_, binary_, connectivity_type, static_cast<std::size_t>(b), cells_.connectivity);
      if (cells_.offsets.empty() || cells_.offsets.front() != 0 || cells_.offsets.back() != b)
        in_.fail("invalid offsets");
      for (std::size_t c = 1; c < cells_.offsets.size(); ++c)
        if (cells_.offsets[c] < cells_.offsets[c - 1]) in_.fail("invalid offsets");
    } else {  // versions up to 4.2: for each cell, its number of points, then its points
      in_.seek(mark);
      std::vector<long long> list;
      read_values(in_, binary_, "int", static_cast<std::size_t>(b), list);
      cells_.offsets.assign(1, 0);
      cells_.connectivity.reserve(static_cast<std::size_t>(std::max(b - a, 0LL)));
      std::size_t p = 0;
      for (long long c = 0; c < a; ++c) {
        if (p >= list.size()) in_.fail("CELLS: too few values");
        const long long n = list[p++];
        if (n < 0 || p + static_cast<std::size_t>(n) > list.size()) in_.fail("CELLS: too few values");
        cells_.connectivity.insert(cells_.connectivity.end(), list.begin() + static_cast<std::ptrdiff_t>(p),
                                   list.begin() + static_cast<std::ptrdiff_t>(p + static_cast<std::size_t>(n)));
        p += static_cast<std::size_t>(n);
        cells_.offsets.push_back(static_cast<long long>(cells_.connectivity.size()));
      }
    }
  }

  void cell_types() {
    const long long n = in_.integer();
    std::vector<long long> types;
    read_values(in_, binary_, "int", static_cast<std::size_t>(n), types);
    cell_types_.resize(types.size());
    std::transform(types.begin(), types.end(), cell_types_.begin(), [](long long t) { return static_cast<int>(t); });
  }

  void attribute_data(bool on_cells) {
    on_cells_ = on_cells;
    count_ = in_.integer();
    attributes_ = true;
  }

  void check_attributes(const char* keyword) {
    if (!attributes_) in_.fail(std::string(keyword) + " outside CELL_DATA and POINT_DATA");
  }

  /// Reads an array of the attribute data; keeps it if it is the colour array.
  void array(const std::string& name, const std::string& type, long long components, long long tuples) {
    const auto n = static_cast<std::size_t>(components * tuples);
    if (attributes_ && components == 1 && decode_name(name) == options_.color_array) {
      std::vector<double> values;
      read_values(in_, binary_, type, n, values);
      std::vector<int>& colors = on_cells_ ? cell_colors_ : point_colors_;
      colors.resize(values.size());
      std::transform(values.begin(), values.end(), colors.begin(), vtk_color);
    } else {
      read_values(in_, binary_, type, n, scratch_);
    }
  }

  void scalars() {
    check_attributes("SCALARS");
    const std::string name(in_.word());
    const std::string type(in_.word());
    long long components = 1;
    std::size_t mark = in_.position();
    std::string next(in_.word());
    if (!next.empty() && std::isdigit(static_cast<unsigned char>(next[0]))) {
      components = std::stoll(next);
      mark = in_.position();
      next = std::string(in_.word());
    }
    if (upper(next) == "LOOKUP_TABLE")
      in_.word();  // name of the table
    else
      in_.seek(mark);
    array(name, type, components, count_);
  }

  void named_array(long long components) {
    check_attributes("attribute");
    const std::string name(in_.word());
    const std::string type(in_.word());
    array(name, type, components, count_);
  }

  void texture_coordinates() {
    check_attributes("TEXTURE_COORDINATES");
    const std::string name(in_.word());
    const long long components = in_.integer();
    const std::string type(in_.word());
    array(name, type, components, count_);
  }

  void color_scalars() {
    check_attributes("COLOR_SCALARS");
    in_.word();
    const long long components = in_.integer();
    read_values(in_, binary_, binary_ ? "unsigned_char" : "float", static_cast<std::size_t>(components * count_), scratch_);
  }

  void lookup_table() {
    in_.word();
    const long long size = in_.integer();
    read_values(in_, binary_, binary_ ? "unsigned_char" : "float", static_cast<std::size_t>(4 * size), scratch_);
  }

  void field() {
    in_.word();  // name of the field
    const long long arrays = in_.integer();
    for (long long k = 0; k < arrays; ++k) {
      std::string name(in_.word());
      if (upper(name) == "METADATA") {
        metadata();
        name = std::string(in_.word());
      }
      if (name == "NULL_ARRAY") continue;
      const long long components = in_.integer();
      const long long tuples = in_.integer();
      const std::string type(in_.word());
      if (type == "string" || type == "utf8_string") in_.fail("string arrays are not supported");
      array(name, type, components, tuples);
    }
  }

  /// Skips a METADATA block: its lines up to an empty line.
  void metadata() {
    in_.line();
    while (in_.position() < in_.buffer().size()) {
      const std::string_view text = in_.line();
      if (std::all_of(text.begin(), text.end(), [](char c) { return std::isspace(static_cast<unsigned char>(c)); }))
        break;
    }
  }

  Cursor in_;
  const ReadOptions& options_;
  int major_ = 0, minor_ = 0;
  bool binary_ = false;
  MeshData data_;
  VtkCells cells_;
  std::vector<int> cell_types_;
  bool attributes_ = false;
  bool on_cells_ = false;
  long long count_ = 0;
  std::vector<int> cell_colors_, point_colors_;
  std::vector<double> scratch_;
};

// --- writing ---

class VtkWriter {
 public:
  VtkWriter(const MeshData& data, const std::string& path, const WriteOptions& options)
      : data_(data), path_(path), out_(path, writing), binary_(options.binary), color_array_(options.color_array) {}

  void write() {
    out_ << "# vtk DataFile Version 4.2\nfe mesh\n" << (binary_ ? "BINARY" : "ASCII") << "\nDATASET UNSTRUCTURED_GRID\n";
    const Index n = data_.num_nodes();
    out_ << "POINTS " << n << " double\n";
    for (Index i = 0; i < n; ++i) {
      for (int c = 0; c < 3; ++c) {
        real(data_.coordinates[static_cast<std::size_t>(3 * i + c)]);
        if (c < 2) sep();
      }
      end_line();
    }
    end_data();

    // Version 4.2: Lagrange hexahedra in the order of VTK before 9.1.
    const auto [cells, points] = vtk_sizes(data_);
    if (cells + points > INT_MAX) invalid_argument("write_mesh: the mesh is too large for a legacy VTK file: use .vtu");
    out_ << "CELLS " << cells << " " << cells + points << "\n";
    for_each_vtk_cell(data_, true, [&](int, const long long* p, std::size_t size, const std::array<int, 3>&) {
      integer(static_cast<int>(size));
      for (std::size_t k = 0; k < size; ++k) {
        sep();
        integer(static_cast<int>(p[k]));
      }
      end_line();
    });
    end_data();
    out_ << "CELL_TYPES " << cells << "\n";
    for_each_vtk_cell(data_, false, [&](int type, const long long*, std::size_t, const std::array<int, 3>&) {
      integer(type);
      end_line();
    });
    end_data();

    // Cell data: the colours of every cell, then the fields of the cells of dimension cell_dim (the first cells), NaN
    // on the others.
    bool colored = false;
    for (const ElementBlock& block : data_.blocks)
      colored = colored || std::any_of(block.colors.begin(), block.colors.end(), [](int c) { return c != no_color; });
    std::vector<const DataField*> cell_fields, point_fields;
    for (const DataField& field : data_.fields) (field.on_cells ? cell_fields : point_fields).push_back(&field);
    const int cell_arrays = (colored ? 1 : 0) + static_cast<int>(cell_fields.size());
    if (cell_arrays > 0) {
      out_ << "CELL_DATA " << cells << "\nFIELD FieldData " << cell_arrays << "\n";
      if (colored) {
        out_ << encode_name(color_array_) << " 1 " << cells << " int\n";
        for (const ElementBlock& block : data_.blocks)
          for (int color : block.colors) {
            integer(color);
            end_line();
          }
        end_data();
      }
      for (const DataField* field : cell_fields) write_field(*field, cells);
    }
    const bool colored_nodes =
        std::any_of(data_.node_colors.begin(), data_.node_colors.end(), [](int c) { return c != no_color; });
    const int point_arrays = (colored_nodes ? 1 : 0) + static_cast<int>(point_fields.size());
    if (point_arrays > 0) {
      out_ << "POINT_DATA " << n << "\nFIELD FieldData " << point_arrays << "\n";
      if (colored_nodes) {
        out_ << encode_name(color_array_) << " 1 " << n << " int\n";
        for (int color : data_.node_colors) {
          integer(color);
          end_line();
        }
        end_data();
      }
      for (const DataField* field : point_fields) write_field(*field, n);
    }
    out_.close();
    if (padded_)
      warn("write_mesh: " + path_ +
           ": VTK cannot read NaN in legacy text files: the cell data of the faces and edges written as cells are 0 "
           "(NaN in binary files)");
  }

 private:
  void integer(int value) {
    if (binary_)
      out_.binary<std::int32_t>(value, swap_);
    else
      out_ << value;
  }
  void real(double value) {
    if (binary_)
      out_.binary<double>(value, swap_);
    else
      out_ << value;
  }
  void sep() {
    if (!binary_) out_ << ' ';
  }
  void end_line() {
    if (!binary_) out_ << '\n';
  }
  void end_data() {
    if (binary_) out_ << '\n';
  }

  /// A field with `items` tuples: its values, then NaN (0 in text files: the text reader of VTK cannot read NaN, and
  /// loses every array after one).
  void write_field(const DataField& field, Index items) {
    const auto components = static_cast<std::size_t>(std::max(field.components, 1));
    out_ << encode_name(field.name) << " " << components << " " << items << " double\n";
    const double padding = binary_ ? std::numeric_limits<double>::quiet_NaN() : 0.0;
    if (!binary_ && field.values.size() < static_cast<std::size_t>(items) * components) padded_ = true;
    for (std::size_t i = 0; i < static_cast<std::size_t>(items); ++i) {
      for (std::size_t c = 0; c < components; ++c) {
        const std::size_t k = i * components + c;
        real(k < field.values.size() ? field.values[k] : padding);
        if (c + 1 < components) sep();
      }
      end_line();
    }
    end_data();
  }

  const MeshData& data_;
  std::string path_;
  OutputFile out_;
  bool binary_;
  bool swap_ = little_endian();
  std::string color_array_;
  bool padded_ = false;
};

}  // namespace

MeshData VtkFormat::read(const std::string& path, const ReadOptions& options) { return VtkReader(path, options).read(); }

void VtkFormat::write(const MeshData& data, const std::string& path, const WriteOptions& options) {
  VtkWriter(data, path, options).write();
}

bool VtkFormat::storable(const ElementKey& key) { return vtk_type(key) != 0 && key.orders.isotropic(); }

}  // namespace fe::detail
