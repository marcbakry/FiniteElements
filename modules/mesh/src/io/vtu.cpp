// VTK XML .vtu files: unstructured grids with text, base64 or appended (raw or base64) data, without compression.
// Writes version 2.2, with 64-bit headers.

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <limits>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "formats.hpp"

namespace fe::detail {
namespace {

constexpr const char* reading = "read_mesh";
constexpr const char* writing = "write_mesh";

// --- a small XML parser: elements, attributes and the text before the first child ---

struct XmlElement {
  std::string_view name;
  std::vector<std::pair<std::string_view, std::string>> attributes;
  std::string_view text;  ///< content up to the first child or the end tag
  std::vector<XmlElement> children;

  const std::string* attribute(std::string_view key) const {
    for (const auto& [name_, value] : attributes)
      if (name_ == key) return &value;
    return nullptr;
  }
  const XmlElement* child(std::string_view key) const {
    for (const XmlElement& c : children)
      if (c.name == key) return &c;
    return nullptr;
  }
};

class XmlParser {
 public:
  explicit XmlParser(const Cursor& in) : in_(in), text_(in.buffer()) {}

  /// Parses the document up to the end of the root element, or up to the start of the appended data.
  XmlElement parse() {
    skip_misc();
    if (position_ >= text_.size() || text_[position_] != '<') in_.fail_file("not an XML file");
    return element();
  }

  /// Position of the first byte of the appended data (after the '_'), or npos.
  std::size_t appended() const noexcept { return appended_; }

 private:
  [[noreturn]] void fail(const std::string& message) const { in_.fail_file("XML: " + message); }

  void skip_space() {
    while (position_ < text_.size() && std::isspace(static_cast<unsigned char>(text_[position_]))) ++position_;
  }
  bool starts(std::string_view s) const { return text_.compare(position_, s.size(), s) == 0; }
  void skip_past(std::string_view end) {
    const std::size_t found = text_.find(end, position_);
    if (found == std::string::npos) fail("unterminated markup");
    position_ = found + end.size();
  }
  /// White space, declarations, comments and processing instructions.
  void skip_misc() {
    for (;;) {
      skip_space();
      if (starts("<?"))
        skip_past("?>");
      else if (starts("<!--"))
        skip_past("-->");
      else if (starts("<!"))
        skip_past(">");
      else
        return;
    }
  }

  static std::string decode(std::string_view value) {
    std::string out;
    for (std::size_t i = 0; i < value.size(); ++i) {
      if (value[i] != '&') {
        out += value[i];
        continue;
      }
      const std::size_t end = value.find(';', i);
      if (end == std::string_view::npos) {
        out += value[i];
        continue;
      }
      const std::string_view entity = value.substr(i + 1, end - i - 1);
      if (entity == "lt")
        out += '<';
      else if (entity == "gt")
        out += '>';
      else if (entity == "amp")
        out += '&';
      else if (entity == "quot")
        out += '"';
      else if (entity == "apos")
        out += '\'';
      else if (!entity.empty() && entity[0] == '#')
        out += static_cast<char>(entity.size() > 1 && entity[1] == 'x'
                                     ? std::strtol(std::string(entity.substr(2)).c_str(), nullptr, 16)
                                     : std::strtol(std::string(entity.substr(1)).c_str(), nullptr, 10));
      else
        out += std::string(value.substr(i, end - i + 1));
      i = end;
    }
    return out;
  }

  std::string_view name() {
    const std::size_t start = position_;
    while (position_ < text_.size() && !std::isspace(static_cast<unsigned char>(text_[position_])) &&
           text_[position_] != '>' && text_[position_] != '/' && text_[position_] != '=')
      ++position_;
    if (position_ == start) fail("expected a name");
    return std::string_view(text_.data() + start, position_ - start);
  }

  XmlElement element() {
    XmlElement e;
    ++position_;  // '<'
    e.name = name();
    for (;;) {
      skip_space();
      if (position_ >= text_.size()) fail("unterminated tag <" + std::string(e.name) + ">");
      if (starts("/>")) {
        position_ += 2;
        return e;
      }
      if (text_[position_] == '>') {
        ++position_;
        break;
      }
      const std::string_view key = name();
      skip_space();
      if (position_ >= text_.size() || text_[position_] != '=') fail("expected = after " + std::string(key));
      ++position_;
      skip_space();
      if (position_ >= text_.size() || (text_[position_] != '"' && text_[position_] != '\'')) fail("expected a quote");
      const char quote = text_[position_++];
      const std::size_t end = text_.find(quote, position_);
      if (end == std::string::npos) fail("unterminated attribute");
      e.attributes.emplace_back(key, decode(std::string_view(text_.data() + position_, end - position_)));
      position_ = end + 1;
    }
    if (e.name == "AppendedData") {
      // Raw bytes follow a '_': the parsing stops here.
      skip_space();
      if (position_ >= text_.size() || text_[position_] != '_') fail("the appended data must start with _");
      appended_ = position_ + 1;
      stop_ = true;
      return e;
    }
    bool text = false;
    for (;;) {
      const std::size_t start = position_;
      const std::size_t next = text_.find('<', position_);
      if (next == std::string::npos) fail("no end tag </" + std::string(e.name) + ">");
      if (!text) {
        e.text = std::string_view(text_.data() + start, next - start);
        text = true;
      }
      position_ = next;
      if (starts("</")) {
        position_ += 2;
        if (name() != e.name) fail("mismatched end tag in <" + std::string(e.name) + ">");
        skip_past(">");
        return e;
      }
      if (starts("<!--")) {
        skip_past("-->");
      } else if (starts("<?")) {
        skip_past("?>");
      } else {
        e.children.push_back(element());
        if (stop_) return e;
      }
    }
  }

  const Cursor& in_;
  const std::string& text_;
  std::size_t position_ = 0;
  std::size_t appended_ = std::string::npos;
  bool stop_ = false;
};

// --- reading ---

class VtuReader {
 public:
  VtuReader(const std::string& path, const ReadOptions& options) : in_(path, reading), options_(options) {}

  MeshData read() {
    XmlParser parser(in_);
    const XmlElement root = parser.parse();
    appended_ = parser.appended();
    if (root.name != "VTKFile") in_.fail_file("not a VTK XML file");
    const std::string* type = root.attribute("type");
    if (type == nullptr || *type != "UnstructuredGrid")
      in_.fail_file("only unstructured grids are supported, not " + (type ? *type : std::string("?")));
    int major = 0, minor = 0;
    if (const std::string* version = root.attribute("version")) parse_version(*version, major, minor);
    const bool old_hexahedra = major < 2 || (major == 2 && minor < 1);
    if (const std::string* order = root.attribute("byte_order")) in_.swap = (*order == "BigEndian") == little_endian();
    if (const std::string* header = root.attribute("header_type")) {
      if (*header == "UInt64")
        header_size_ = 8;
      else if (*header != "UInt32")
        in_.fail_file("unsupported header type " + *header);
    }
    if (const std::string* compressor = root.attribute("compressor")) compressed_ = !compressor->empty();
    if (appended_ != std::string::npos) {
      // Encoding of the appended data: attribute of the AppendedData element, the last child of the root.
      const XmlElement& last = root.children.back();
      if (const std::string* encoding = last.attribute("encoding")) raw_ = *encoding == "raw";
    }
    const XmlElement* grid = root.child("UnstructuredGrid");
    if (grid == nullptr) in_.fail_file("no UnstructuredGrid element");

    VtkCells cells;
    std::vector<int> cell_colors;
    std::vector<std::array<int, 3>> all_degrees;
    bool colored_cells = false, has_degrees = false;
    for (const XmlElement& piece : grid->children) {
      if (piece.name != "Piece") continue;
      const Index first_node = data_.num_nodes();
      const long long num_points = integer_attribute(piece, "NumberOfPoints");
      const long long num_cells = integer_attribute(piece, "NumberOfCells");
      // Points
      if (num_points > 0) {
        const XmlElement* points = piece.child("Points");
        if (points == nullptr || points->child("DataArray") == nullptr) in_.fail_file("a piece without points");
        std::vector<double> coordinates;
        read_array(*points->child("DataArray"), 3 * num_points, coordinates);
        data_.coordinates.insert(data_.coordinates.end(), coordinates.begin(), coordinates.end());
      }
      // Cells
      std::vector<long long> connectivity, offsets, types;
      if (num_cells > 0) {
        const XmlElement* list = piece.child("Cells");
        if (list == nullptr) in_.fail_file("a piece without cells");
        read_array(named(*list, "offsets"), num_cells, offsets);
        read_array(named(*list, "types"), num_cells, types);
        const long long size = offsets.back();
        read_array(named(*list, "connectivity"), size, connectivity);
      }
      const long long base = cells.offsets.back();
      for (long long c = 0; c < num_cells; ++c) {
        const long long begin = c == 0 ? 0 : offsets[static_cast<std::size_t>(c - 1)];
        const long long end = offsets[static_cast<std::size_t>(c)];
        if (end < begin || end > static_cast<long long>(connectivity.size())) in_.fail_file("invalid offsets");
        cells.types.push_back(static_cast<int>(types[static_cast<std::size_t>(c)]));
        cells.offsets.push_back(base + end);
      }
      for (long long node : connectivity) cells.connectivity.push_back(node + first_node);
      // Cell data: the HigherOrderDegrees and the colours
      std::vector<double> degrees, colors;
      if (const XmlElement* cell_data = piece.child("CellData")) {
        const std::string* degrees_name = cell_data->attribute("HigherOrderDegrees");
        if (const XmlElement* a = find(*cell_data, degrees_name ? *degrees_name : std::string("HigherOrderDegrees")))
          read_array(*a, 3 * num_cells, degrees);
        if (const XmlElement* a = find(*cell_data, options_.color_array); a != nullptr && components(*a) == 1) {
          read_array(*a, num_cells, colors);
          colored_cells = true;
        }
      }
      has_degrees = has_degrees || !degrees.empty();
      for (long long c = 0; c < num_cells; ++c) {
        const auto d = static_cast<std::size_t>(3 * c);
        all_degrees.push_back(degrees.empty() ? std::array<int, 3>{0, 0, 0}
                                              : std::array<int, 3>{static_cast<int>(degrees[d]), static_cast<int>(degrees[d + 1]),
                                                                   static_cast<int>(degrees[d + 2])});
        cell_colors.push_back(colors.empty() ? no_color : vtk_color(colors[static_cast<std::size_t>(c)]));
      }
      // Point data: the colours
      if (const XmlElement* point_data = piece.child("PointData")) {
        if (const XmlElement* a = find(*point_data, options_.color_array); a != nullptr && components(*a) == 1) {
          std::vector<double> values;
          read_array(*a, num_points, values);
          data_.node_colors.resize(static_cast<std::size_t>(first_node), no_color);
          for (double v : values) data_.node_colors.push_back(vtk_color(v));
        }
      }
      if (!data_.node_colors.empty()) data_.node_colors.resize(static_cast<std::size_t>(data_.num_nodes()), no_color);
    }
    if (!colored_cells) cell_colors.clear();
    if (has_degrees) cells.degrees = std::move(all_degrees);
    vtk_to_blocks(cells, cell_colors, old_hexahedra, in_, data_);
    return std::move(data_);
  }

 private:
  long long integer_attribute(const XmlElement& e, std::string_view key) {
    const std::string* value = e.attribute(key);
    if (value == nullptr) in_.fail_file("<" + std::string(e.name) + "> without " + std::string(key));
    return std::stoll(*value);
  }

  static int components(const XmlElement& array) {
    const std::string* value = array.attribute("NumberOfComponents");
    return value ? std::stoi(*value) : 1;
  }

  /// DataArray of a given name among the children, or nullptr.
  static const XmlElement* find(const XmlElement& parent, const std::string& name) {
    for (const XmlElement& c : parent.children)
      if (c.name == "DataArray") {
        const std::string* n = c.attribute("Name");
        if (n != nullptr && *n == name) return &c;
      }
    return nullptr;
  }
  const XmlElement& named(const XmlElement& parent, const std::string& name) {
    const XmlElement* found = find(parent, name);
    if (found == nullptr) in_.fail_file("no DataArray named " + name);
    return *found;
  }

  /// Bytes of a binary or appended array (after its header).
  std::string array_bytes(const XmlElement& array, const std::string& format) {
    if (compressed_) in_.fail_file("compressed data are not supported: write the file without compression");
    const std::string& buffer = in_.buffer();
    const auto header = [&](const char* bytes) {
      if (header_size_ == 8) {
        std::uint64_t n;
        std::memcpy(&n, bytes, 8);
        if (in_.swap) n = swap_bytes(n);
        return n;
      }
      std::uint32_t n;
      std::memcpy(&n, bytes, 4);
      if (in_.swap) n = swap_bytes(n);
      return static_cast<std::uint64_t>(n);
    };
    const auto hsize = static_cast<std::size_t>(header_size_);
    if (format == "binary") {
      const std::string bytes = base64_decode(array.text);
      if (bytes.size() < hsize) in_.fail_file("truncated binary data");
      const auto n = static_cast<std::size_t>(header(bytes.data()));
      if (bytes.size() < hsize + n) in_.fail_file("truncated binary data");
      return bytes.substr(hsize, n);
    }
    if (format != "appended") in_.fail_file("unknown data format " + format);
    if (appended_ == std::string::npos) in_.fail_file("appended data array without AppendedData");
    const std::string* offset_text = array.attribute("offset");
    if (offset_text == nullptr) in_.fail_file("appended data array without offset");
    const std::size_t start = appended_ + static_cast<std::size_t>(std::stoull(*offset_text));
    if (raw_) {
      if (start + hsize > buffer.size()) in_.fail_file("truncated appended data");
      const auto n = static_cast<std::size_t>(header(buffer.data() + start));
      if (start + hsize + n > buffer.size()) in_.fail_file("truncated appended data");
      return buffer.substr(start + hsize, n);
    }
    // base64: the header is encoded with the data (VTK), or alone, and then ends with padding
    const std::size_t header_chars = 4 * ((hsize + 2) / 3);
    if (start + header_chars > buffer.size()) in_.fail_file("truncated appended data");
    const std::string_view head(buffer.data() + start, header_chars);
    const std::string head_bytes = base64_decode(head);
    if (head_bytes.size() < hsize) in_.fail_file("invalid appended data");
    const auto n = static_cast<std::size_t>(header(head_bytes.data()));
    if (head.find('=') != std::string_view::npos) {
      const std::size_t chars = 4 * ((n + 2) / 3);
      if (start + header_chars + chars > buffer.size()) in_.fail_file("truncated appended data");
      return base64_decode(std::string_view(buffer.data() + start + header_chars, chars));
    }
    const std::size_t chars = 4 * ((hsize + n + 2) / 3);
    if (start + chars > buffer.size()) in_.fail_file("truncated appended data");
    const std::string bytes = base64_decode(std::string_view(buffer.data() + start, chars));
    if (bytes.size() < hsize + n) in_.fail_file("invalid appended data");
    return bytes.substr(hsize, n);
  }

  template <class V>
  static V swap_bytes(V value) {
    char bytes[sizeof(V)];
    std::memcpy(bytes, &value, sizeof(V));
    std::reverse(bytes, bytes + sizeof(V));
    std::memcpy(&value, bytes, sizeof(V));
    return value;
  }

  /// Reads a DataArray of `count` values (all components).
  template <class Out>
  void read_array(const XmlElement& array, long long count, std::vector<Out>& out) {
    const std::string* type = array.attribute("type");
    if (type == nullptr) in_.fail_file("DataArray without type");
    const std::string* format_attribute = array.attribute("format");
    const std::string format = format_attribute ? *format_attribute : std::string("ascii");
    out.clear();
    out.reserve(static_cast<std::size_t>(std::max(count, 0LL)));
    if (format == "ascii") {
      const char* p = array.text.data();
      const char* end = p + array.text.size();
      for (;;) {
        while (p < end && std::isspace(static_cast<unsigned char>(*p))) ++p;
        if (p >= end) break;
        double value = 0;
        const char* next = parse_number(p, value);
        if (next == nullptr || next > end) in_.fail_file("invalid number in a DataArray");
        out.push_back(static_cast<Out>(value));
        p = next;
      }
    } else {
      const std::string bytes = array_bytes(array, format);
      const auto convert = [&](auto tag) {
        using V = decltype(tag);
        const std::size_t n = bytes.size() / sizeof(V);
        for (std::size_t i = 0; i < n; ++i) {
          V value;
          std::memcpy(&value, bytes.data() + i * sizeof(V), sizeof(V));
          if (in_.swap) value = swap_bytes(value);
          out.push_back(static_cast<Out>(value));
        }
      };
      if (*type == "Int8")
        convert(std::int8_t());
      else if (*type == "UInt8")
        convert(std::uint8_t());
      else if (*type == "Int16")
        convert(std::int16_t());
      else if (*type == "UInt16")
        convert(std::uint16_t());
      else if (*type == "Int32")
        convert(std::int32_t());
      else if (*type == "UInt32")
        convert(std::uint32_t());
      else if (*type == "Int64")
        convert(std::int64_t());
      else if (*type == "UInt64")
        convert(std::uint64_t());
      else if (*type == "Float32")
        convert(float());
      else if (*type == "Float64")
        convert(double());
      else
        in_.fail_file("unsupported DataArray type " + *type);
    }
    if (static_cast<long long>(out.size()) != count) {
      const std::string* name = array.attribute("Name");
      in_.fail_file("DataArray " + (name ? *name : std::string()) + ": " + std::to_string(out.size()) +
                    " values instead of " + std::to_string(count));
    }
  }

  Cursor in_;
  const ReadOptions& options_;
  MeshData data_;
  std::size_t appended_ = std::string::npos;
  bool raw_ = true;
  int header_size_ = 4;
  bool compressed_ = false;
};

// --- writing ---

std::string xml_escape(const std::string& text) {
  std::string out;
  for (const char c : text) {
    switch (c) {
      case '&':
        out += "&amp;";
        break;
      case '<':
        out += "&lt;";
        break;
      case '>':
        out += "&gt;";
        break;
      case '"':
        out += "&quot;";
        break;
      default:
        out += c;
    }
  }
  return out;
}

class VtuWriter {
 public:
  VtuWriter(const MeshData& data, const std::string& path, const WriteOptions& options)
      : data_(data), out_(path, writing), binary_(options.binary), color_array_(options.color_array) {}

  void write() {
    const Index n = data_.num_nodes();
    const auto [cells, points] = vtk_sizes(data_);
    const bool degrees = vtk_needs_degrees(data_);
    out_ << "<?xml version=\"1.0\"?>\n<VTKFile type=\"UnstructuredGrid\" version=\"2.2\" byte_order=\""
         << (little_endian() ? "LittleEndian" : "BigEndian") << "\" header_type=\"UInt64\">\n";
    out_ << "  <UnstructuredGrid>\n    <Piece NumberOfPoints=\"" << n << "\" NumberOfCells=\"" << cells << "\">\n";

    std::vector<const DataField*> cell_fields, point_fields;
    for (const DataField& field : data_.fields) (field.on_cells ? cell_fields : point_fields).push_back(&field);

    // Point data
    const bool colored_nodes =
        std::any_of(data_.node_colors.begin(), data_.node_colors.end(), [](int c) { return c != no_color; });
    if (colored_nodes || !point_fields.empty()) {
      out_ << "      <PointData>\n";
      if (colored_nodes)
        array<std::int32_t>("Int32", color_array_, 1, data_.node_colors.size(), [&](auto emit) {
          for (int color : data_.node_colors) emit(color);
        });
      for (const DataField* field : point_fields) write_field(*field, n);
      out_ << "      </PointData>\n";
    }

    // Cell data: colours of every cell, HigherOrderDegrees, then the fields of the cells of dimension cell_dim (the
    // first cells), NaN on the others
    bool colored = false;
    for (const ElementBlock& block : data_.blocks)
      colored = colored || std::any_of(block.colors.begin(), block.colors.end(), [](int c) { return c != no_color; });
    if (colored || degrees || !cell_fields.empty()) {
      out_ << "      <CellData" << (degrees ? " HigherOrderDegrees=\"HigherOrderDegrees\"" : "") << ">\n";
      if (colored)
        array<std::int32_t>("Int32", color_array_, 1, static_cast<std::size_t>(cells), [&](auto emit) {
          for (const ElementBlock& block : data_.blocks)
            for (int color : block.colors) emit(color);
        });
      if (degrees)
        array<std::int32_t>("Int32", "HigherOrderDegrees", 3, static_cast<std::size_t>(3 * cells), [&](auto emit) {
          for (const ElementBlock& block : data_.blocks) {
            const std::array<int, 3> d = vtk_degrees(block.key);
            for (Index e = 0; e < block.size(); ++e)
              for (int k : d) emit(k);
          }
        });
      for (const DataField* field : cell_fields) write_field(*field, cells);
      out_ << "      </CellData>\n";
    }

    // Points and cells
    out_ << "      <Points>\n";
    array<double>("Float64", "Points", 3, static_cast<std::size_t>(3 * n), [&](auto emit) {
      for (double x : data_.coordinates) emit(x);
    });
    out_ << "      </Points>\n      <Cells>\n";
    array<std::int64_t>("Int64", "connectivity", 1, static_cast<std::size_t>(points), [&](auto emit) {
      for_each_vtk_cell(data_, false, [&](int, const long long* p, std::size_t size, const std::array<int, 3>&) {
        for (std::size_t k = 0; k < size; ++k) emit(static_cast<std::int64_t>(p[k]));
      });
    });
    array<std::int64_t>("Int64", "offsets", 1, static_cast<std::size_t>(cells), [&](auto emit) {
      std::int64_t offset = 0;
      for (const ElementBlock& block : data_.blocks)
        for (Index e = 0; e < block.size(); ++e) emit(offset += block.nodes_per_element);
    });
    array<std::uint8_t>("UInt8", "types", 1, static_cast<std::size_t>(cells), [&](auto emit) {
      for (const ElementBlock& block : data_.blocks) {
        const auto type = static_cast<std::uint8_t>(vtk_type(block.key));
        for (Index e = 0; e < block.size(); ++e) emit(type);
      }
    });
    out_ << "      </Cells>\n    </Piece>\n  </UnstructuredGrid>\n</VTKFile>\n";
    out_.close();
  }

 private:
  /// One DataArray of `count` values of type V, given one after the other by produce(emit).
  template <class V, class Produce>
  void array(const char* type, const std::string& name, int components, std::size_t count, Produce produce) {
    out_ << "        <DataArray type=\"" << type << "\" Name=\"" << xml_escape(name) << "\"";
    if (components != 1) out_ << " NumberOfComponents=\"" << components << "\"";
    out_ << " format=\"" << (binary_ ? "binary" : "ascii") << "\">\n";
    if (binary_) {
      Base64Writer encoder(out_);
      encoder.value(static_cast<std::uint64_t>(count * sizeof(V)));
      produce([&](V value) { encoder.value(value); });
      encoder.finish();
      out_ << "\n";
    } else {
      std::size_t k = 0;
      const std::size_t per_line = components > 1 ? static_cast<std::size_t>(components) : 12;
      produce([&](V value) {
        if (k % per_line == 0) out_ << "          ";
        if constexpr (std::is_floating_point_v<V>)
          out_ << static_cast<double>(value);
        else
          out_ << static_cast<long long>(value);
        out_ << (++k % per_line == 0 ? '\n' : ' ');
      });
      if (k % per_line != 0) out_ << '\n';
    }
    out_ << "        </DataArray>\n";
  }

  /// A field with `items` tuples: its values, then NaN.
  void write_field(const DataField& field, Index items) {
    const auto components = static_cast<std::size_t>(std::max(field.components, 1));
    const std::size_t count = static_cast<std::size_t>(items) * components;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    array<double>("Float64", field.name, static_cast<int>(components), count, [&](auto emit) {
      for (std::size_t k = 0; k < count; ++k) emit(k < field.values.size() ? field.values[k] : nan);
    });
  }

  const MeshData& data_;
  OutputFile out_;
  bool binary_;
  std::string color_array_;
};

}  // namespace

MeshData VtuFormat::read(const std::string& path, const ReadOptions& options) { return VtuReader(path, options).read(); }

void VtuFormat::write(const MeshData& data, const std::string& path, const WriteOptions& options) {
  VtuWriter(data, path, options).write();
}

bool VtuFormat::storable(const ElementKey& key) { return vtk_type(key) != 0; }

}  // namespace fe::detail
