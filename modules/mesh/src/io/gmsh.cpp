// Gmsh .msh files: reads versions 2.2, 4.1 and 4.2, text and binary; writes version 4.1.

#include <algorithm>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "fe/reference/warning.hpp"
#include "formats.hpp"

namespace fe::detail {
namespace {

constexpr const char* reading = "read_mesh";
constexpr const char* writing = "write_mesh";

/// Reader of one file: the state shared by its sections.
class GmshReader {
 public:
  GmshReader(const std::string& path, const ReadOptions& options) : in_(path, reading), options_(options) {}

  MeshData read() {
    bool format = false;
    while (!in_.at_end()) {
      const std::string section(in_.word());
      if (section == "$MeshFormat") {
        read_format();
        format = true;
      } else if (!format) {
        in_.fail("not a Gmsh file (no $MeshFormat)");
      } else if (section == "$PhysicalNames") {
        read_names();
      } else if (section == "$Entities") {
        binary_section();
        read_entities();
      } else if (section == "$Nodes") {
        binary_section();
        major_ == 4 ? read_nodes_4() : read_nodes_2();
      } else if (section == "$Elements") {
        binary_section();
        major_ == 4 ? read_elements_4() : read_elements_2();
      } else if (section == "$Polytopes" && major_ == 4) {
        binary_section();
        read_polytopes();
      } else if (!section.empty() && section[0] == '$') {
        skip_section(section);
      } else {
        in_.fail("unexpected \"" + section + "\"");
      }
    }
    for (const auto& [type, count] : unsupported_) {
      int dim = 3, nodes = 0;
      const char* name = "unknown";
      gmsh_type_info(type, dim, nodes, name);
      data_.unsupported.push_back({dim, std::string(name) + " (Gmsh type " + std::to_string(type) + ")", count});
    }
    if (several_groups_ > 0)
      warn("read_mesh: " + std::to_string(several_groups_) +
           " Gmsh elements belong to several physical groups; they keep the colour of the first one");
    return std::move(data_);
  }

 private:
  // --- sections ---

  void read_format() {
    const double version = in_.real();
    binary_ = in_.integer() == 1;
    size_ = static_cast<int>(in_.integer());
    if (version >= 4.0 && version < 4.05)
      in_.fail("MSH 4.0 files are not supported: save the mesh in version 4.1 or 2.2");
    if (!(version >= 2.0 && version < 3.0) && !(version >= 4.05 && version < 4.25))
      in_.fail("unsupported MSH version " + std::to_string(version) + " (supported: 2.2, 4.1 and 4.2)");
    major_ = version < 3.0 ? 2 : 4;
    lists_embedded_ = version >= 4.15;
    if (size_ != 4 && size_ != 8) in_.fail("unsupported data size " + std::to_string(size_));
    if (binary_) {
      in_.skip_line();
      if (in_.binary<int>() != 1) {
        in_.swap = true;
        in_.seek(in_.position() - sizeof(int));
        if (in_.binary<int>() != 1) in_.fail("invalid binary header");
      }
    }
    in_.expect("$EndMeshFormat");
  }

  void read_names() {
    const long long count = in_.integer();
    for (long long k = 0; k < count; ++k) {
      const auto dim = static_cast<int>(in_.integer());
      const auto tag = static_cast<int>(in_.integer());
      const std::string_view rest = in_.line();
      const std::size_t first = rest.find('"'), last = rest.rfind('"');
      if (first == std::string_view::npos || last <= first) in_.fail("a physical name must be quoted");
      if (dim >= 0 && dim <= 3)
        data_.names[static_cast<std::size_t>(dim)][tag] = std::string(rest.substr(first + 1, last - first - 1));
    }
    in_.expect("$EndPhysicalNames");
  }

  /// The binary data of a section of versions 4.1 and 4.2 start on the line after its name.
  void binary_section() {
    if (binary_ && major_ == 4) in_.skip_line();
  }

  // Values of the binary and text files of versions 4.1 and 4.2.
  long long size_value() {
    if (!binary_) return in_.integer();
    return size_ == 8 ? static_cast<long long>(in_.binary<std::uint64_t>())
                      : static_cast<long long>(in_.binary<std::uint32_t>());
  }
  int int_value() { return binary_ ? in_.binary<int>() : static_cast<int>(in_.integer()); }
  double real_value() { return binary_ ? in_.binary<double>() : in_.real(); }

  void read_entities() {
    if (major_ != 4) in_.fail("$Entities in a file of version 2");
    long long counts[4];
    for (long long& count : counts) count = size_value();
    for (int dim = 0; dim < 4; ++dim)
      for (long long k = 0; k < counts[dim]; ++k) {
        const int tag = int_value();
        for (int c = 0; c < (dim == 0 ? 3 : 6); ++c) real_value();
        const long long physical = size_value();
        std::vector<int>& tags = physicals_[{dim, tag}];
        for (long long p = 0; p < physical; ++p) tags.push_back(int_value());
        if (dim > 0) {
          const long long bounding = size_value();
          for (long long b = 0; b < bounding; ++b) int_value();
          if (lists_embedded_) {  // version 4.2: the dimension and the tag of each embedded entity
            const long long embedded = size_value();
            for (long long e = 0; e < embedded; ++e) {
              int_value();
              int_value();
            }
          }
        }
      }
    in_.expect("$EndEntities");
  }

  void add_node(long long tag, double x, double y, double z) {
    tags_.add(tag);
    data_.coordinates.insert(data_.coordinates.end(), {x, y, z});
  }

  void index_nodes() {
    if (!tags_.build()) in_.fail("a node number appears twice");
  }

  void read_nodes_4() {
    const long long blocks = size_value();
    const long long count = size_value();
    size_value();  // smallest and largest node tags
    size_value();
    data_.coordinates.reserve(static_cast<std::size_t>(3 * count));
    std::vector<long long> tags;
    for (long long b = 0; b < blocks; ++b) {
      const int dim = int_value();
      int_value();  // entity tag
      const int parametric = int_value();
      const long long n = size_value();
      tags.resize(static_cast<std::size_t>(n));
      for (long long& tag : tags) tag = size_value();
      for (long long tag : tags) {
        const double x = real_value(), y = real_value(), z = real_value();
        if (parametric != 0)
          for (int u = 0; u < dim; ++u) real_value();
        add_node(tag, x, y, z);
      }
    }
    index_nodes();
    in_.expect("$EndNodes");
  }

  void read_nodes_2() {
    const long long count = in_.integer();
    if (binary_) in_.skip_line();
    data_.coordinates.reserve(static_cast<std::size_t>(3 * count));
    for (long long k = 0; k < count; ++k) {
      const long long tag = binary_ ? in_.binary<int>() : in_.integer();
      const double x = real_value(), y = real_value(), z = real_value();
      add_node(tag, x, y, z);
    }
    index_nodes();
    in_.expect("$EndNodes");
  }

  int nodes_of(int type) {
    int dim = 0, nodes = 0;
    const char* name = nullptr;
    if (!gmsh_type_info(type, dim, nodes, name)) in_.fail("unknown element type " + std::to_string(type));
    return nodes;
  }

  /// Adds an element given by the tags of its nodes, in the order of Gmsh. The elements of a kind that follow each
  /// other form one block, so that the elements keep the order of the file.
  void add_element(int type, const std::vector<long long>& tags, int color) {
    if (type != last_type_) {
      last_type_ = type;
      last_key_ = gmsh_key(type);
      if (last_key_) {
        data_.blocks.push_back(ElementBlock{*last_key_, static_cast<int>(tags.size()), {}, {}});
        last_order_ = &permutation(*last_key_, MeshFormat::gmsh);
      }
    }
    if (!last_key_) {
      ++unsupported_[type];
      return;
    }
    ElementBlock& block = data_.blocks.back();
    for (int position : *last_order_) {
      const long long tag = tags[static_cast<std::size_t>(position)];
      const Index node = tags_.find(tag);
      if (node < 0) in_.fail("unknown node " + std::to_string(tag));
      block.nodes.push_back(node);
    }
    block.colors.push_back(color);
  }

  /// Colour of the elements of an entity (versions 4.1 and 4.2).
  int entity_color(int dim, int tag, long long elements) {
    if (options_.elementary_tags) return tag;
    const auto found = physicals_.find({dim, tag});
    if (found == physicals_.end() || found->second.empty()) return no_color;
    if (found->second.size() > 1) several_groups_ += elements;
    return found->second.front();
  }

  void read_elements_4() {
    const long long blocks = size_value();
    size_value();  // number of elements, smallest and largest tags
    size_value();
    size_value();
    std::vector<long long> tags;
    for (long long b = 0; b < blocks; ++b) {
      const int dim = int_value();
      const int entity = int_value();
      const int type = int_value();
      const long long n = size_value();
      const int color = entity_color(dim, entity, n);
      tags.resize(static_cast<std::size_t>(nodes_of(type)));
      for (long long e = 0; e < n; ++e) {
        size_value();  // element tag
        for (long long& tag : tags) tag = size_value();
        add_element(type, tags, color);
      }
    }
    in_.expect("$EndElements");
  }

  /// Polygons and polyhedra (version 4.2), which the framework does not support: they are counted, so that read_mesh
  /// refuses them as it refuses the other unsupported elements.
  void read_polytopes() {
    const long long blocks = size_value();
    size_value();  // number of polytopes, smallest and largest tags
    size_value();
    size_value();
    for (long long b = 0; b < blocks; ++b) {
      int_value();  // entity dimension and tag
      int_value();
      const int type = int_value();
      const long long n = size_value();
      // The offsets of the n records, then their total size, in values, then the records
      for (long long k = 0; k < n; ++k) size_value();
      const long long values = size_value();
      for (long long k = 0; k < values; ++k) size_value();
      unsupported_[type] += static_cast<Index>(n);
    }
    in_.expect("$EndPolytopes");
  }

  void read_elements_2() {
    const long long count = in_.integer();
    std::vector<long long> tags, previous;
    int previous_type = 0;
    // Gmsh writes an element of several physical groups once per group, one copy after the other: the copies are
    // read once.
    const auto element = [&](int type, const std::vector<int>& element_tags) {
      if (type == previous_type && tags == previous) {
        ++several_groups_;
        return;
      }
      previous_type = type;
      previous = tags;
      int color = no_color;
      if (options_.elementary_tags) {
        if (element_tags.size() >= 2) color = element_tags[1];
      } else if (!element_tags.empty() && element_tags[0] != 0) {
        color = element_tags[0];
      }
      add_element(type, tags, color);
    };
    std::vector<int> element_tags;
    if (!binary_) {
      for (long long k = 0; k < count; ++k) {
        in_.integer();  // element number
        const auto type = static_cast<int>(in_.integer());
        element_tags.resize(static_cast<std::size_t>(in_.integer()));
        for (int& tag : element_tags) tag = static_cast<int>(in_.integer());
        tags.resize(static_cast<std::size_t>(nodes_of(type)));
        for (long long& tag : tags) tag = in_.integer();
        element(type, element_tags);
      }
    } else {
      in_.skip_line();
      long long read = 0;
      while (read < count) {
        const int type = in_.binary<int>();
        const int following = in_.binary<int>();
        element_tags.resize(static_cast<std::size_t>(in_.binary<int>()));
        tags.resize(static_cast<std::size_t>(nodes_of(type)));
        for (int e = 0; e < following; ++e) {
          in_.binary<int>();  // element number
          for (int& tag : element_tags) tag = in_.binary<int>();
          for (long long& tag : tags) tag = in_.binary<int>();
          element(type, element_tags);
        }
        read += following;
      }
    }
    in_.expect("$EndElements");
  }

  void skip_section(const std::string& section) {
    const std::string end = "$End" + section.substr(1);
    const std::size_t found = in_.buffer().find(end, in_.position());
    if (found == std::string::npos) in_.fail("no " + end);
    in_.seek(found + end.size());
  }

  Cursor in_;
  const ReadOptions& options_;
  bool binary_ = false;
  int major_ = 0;
  bool lists_embedded_ = false;  ///< version 4.2: the entities list those embedded in them
  int size_ = 8;
  MeshData data_;
  TagIndex tags_;
  std::map<std::pair<int, int>, std::vector<int>> physicals_;
  int last_type_ = 0;
  std::optional<ElementKey> last_key_;
  const std::vector<int>* last_order_ = nullptr;
  std::map<int, Index> unsupported_;
  Index several_groups_ = 0;
};

// --- writing ---

/// An entity of the written file: one per dimension and colour.
struct Entity {
  int dim;
  int tag;
  int color;
  double box[6] = {0, 0, 0, 0, 0, 0};
  bool empty = true;
};

class GmshWriter {
 public:
  GmshWriter(const MeshData& data, const std::string& path, const WriteOptions& options)
      : data_(data), path_(path), out_(path, writing), binary_(options.binary) {}

  void write() {
    collect_entities();
    out_ << "$MeshFormat\n4.1 " << (binary_ ? 1 : 0) << " 8\n";
    if (binary_) {
      out_.binary<int>(1);
      out_ << "\n";
    }
    out_ << "$EndMeshFormat\n";
    write_names();
    write_entities();
    write_nodes();
    write_elements();
    for (const DataField& field : data_.fields) write_field(field);
    out_.close();
    if (!unwritten_colors_.empty()) {
      std::string list;
      for (int color : unwritten_colors_) list += (list.empty() ? "" : ", ") + std::to_string(color);
      warn("write_mesh: " + path_ + ": Gmsh physical tags are positive: the entities of colour " + list +
           " are written outside every physical group");
    }
  }

 private:
  /// Entity of the elements of a dimension and colour.
  Entity& entity(int dim, int color) {
    const auto key = std::make_pair(dim, color);
    const auto found = entity_of_.find(key);
    if (found != entity_of_.end()) return entities_[found->second];
    const int tag = ++next_tag_[static_cast<std::size_t>(dim)];
    entities_.push_back({dim, tag, color});
    entity_of_.emplace(key, entities_.size() - 1);
    return entities_.back();
  }

  void extend(Entity& e, Index node) {
    const double* x = data_.coordinates.data() + 3 * node;
    if (e.empty) {
      for (int c = 0; c < 3; ++c) e.box[c] = e.box[c + 3] = x[c];
      e.empty = false;
    }
    for (int c = 0; c < 3; ++c) {
      e.box[c] = std::min(e.box[c], x[c]);
      e.box[c + 3] = std::max(e.box[c + 3], x[c]);
    }
  }

  void collect_entities() {
    for (const ElementBlock& block : data_.blocks) {
      const int dim = fe::dimension(block.key.shape);
      for (Index e = 0; e < block.size(); ++e) {
        Entity& ent = entity(dim, block.colors[static_cast<std::size_t>(e)]);
        for (int k = 0; k < block.nodes_per_element; ++k)
          extend(ent, block.nodes[static_cast<std::size_t>(e * block.nodes_per_element + k)]);
      }
    }
    for (std::size_t i = 0; i < data_.node_colors.size(); ++i)
      if (data_.node_colors[i] != no_color) extend(entity(0, data_.node_colors[i]), static_cast<Index>(i));
    if (entities_.empty() && data_.num_nodes() > 0) entity(std::max(data_.cell_dim, 0), no_color);
    for (const Entity& e : entities_)
      if (e.color != no_color && e.color <= 0) unwritten_colors_.insert(e.color);
  }

  void write_names() {
    std::vector<std::pair<int, int>> written;
    for (const Entity& e : entities_)
      if (e.color > 0 && data_.names[static_cast<std::size_t>(e.dim)].count(e.color) > 0)
        written.emplace_back(e.dim, e.color);
    std::sort(written.begin(), written.end());
    written.erase(std::unique(written.begin(), written.end()), written.end());
    if (written.empty()) return;
    out_ << "$PhysicalNames\n" << written.size() << "\n";
    for (const auto& [dim, color] : written)
      out_ << dim << " " << color << " \"" << data_.names[static_cast<std::size_t>(dim)].at(color) << "\"\n";
    out_ << "$EndPhysicalNames\n";
  }

  // Values of the file: binary, or text separated by spaces (sep) and ends of lines (end_line).
  void size_value(std::size_t value) {
    if (binary_)
      out_.binary<std::uint64_t>(value);
    else
      out_ << value;
  }
  void int_value(int value) {
    if (binary_)
      out_.binary<int>(value);
    else
      out_ << value;
  }
  void real_value(double value) {
    if (binary_)
      out_.binary<double>(value);
    else
      out_ << value;
  }
  void sep() {
    if (!binary_) out_ << ' ';
  }
  void end_line() {
    if (!binary_) out_ << '\n';
  }
  void end_section(const char* name) {
    if (binary_) out_ << '\n';
    out_ << name << '\n';
  }

  void write_entities() {
    out_ << "$Entities\n";
    std::size_t counts[4] = {0, 0, 0, 0};
    for (const Entity& e : entities_) ++counts[e.dim];
    for (int d = 0; d < 4; ++d) {
      size_value(counts[d]);
      if (d < 3) sep();
    }
    end_line();
    for (int d = 0; d < 4; ++d)
      for (const Entity& e : entities_) {
        if (e.dim != d) continue;
        int_value(e.tag);
        for (int c = 0; c < (d == 0 ? 3 : 6); ++c) {
          sep();
          real_value(e.box[c]);
        }
        sep();
        const bool physical = e.color > 0;
        size_value(physical ? 1 : 0);
        if (physical) {
          sep();
          int_value(e.color);
        }
        if (d > 0) {
          sep();
          size_value(0);
        }
        end_line();
      }
    end_section("$EndEntities");
  }

  void write_nodes() {
    const auto n = static_cast<std::size_t>(data_.num_nodes());
    out_ << "$Nodes\n";
    if (n == 0) {
      for (int k = 0; k < 4; ++k) {
        size_value(0);
        if (k < 3) sep();
      }
      end_line();
    } else {
      // One block, on the first entity of the highest dimension.
      const Entity* host = &entities_.front();
      for (const Entity& e : entities_)
        if (e.dim > host->dim) host = &e;
      size_value(1);
      sep();
      size_value(n);
      sep();
      size_value(1);
      sep();
      size_value(n);
      end_line();
      int_value(host->dim);
      sep();
      int_value(host->tag);
      sep();
      int_value(0);
      sep();
      size_value(n);
      end_line();
      for (std::size_t i = 0; i < n; ++i) {
        size_value(i + 1);
        end_line();
      }
      for (std::size_t i = 0; i < n; ++i) {
        for (int c = 0; c < 3; ++c) {
          real_value(data_.coordinates[3 * i + static_cast<std::size_t>(c)]);
          if (c < 2) sep();
        }
        end_line();
      }
    }
    end_section("$EndNodes");
  }

  void write_elements() {
    // Runs of elements of one block and entity, in the order of the blocks (the cells first, so that their tags are
    // 1 to the number of cells), then the coloured nodes as point elements.
    struct Run {
      int dim, tag, type;
      const ElementBlock* block;  ///< nullptr for coloured nodes
      Index first, count;
    };
    std::vector<Run> runs;
    std::size_t total = 0;
    for (const ElementBlock& block : data_.blocks) {
      const int dim = fe::dimension(block.key.shape);
      const int type = gmsh_type(block.key);
      for (Index e = 0; e < block.size(); ++e) {
        const int tag = entity(dim, block.colors[static_cast<std::size_t>(e)]).tag;
        if (!runs.empty() && runs.back().block == &block && runs.back().tag == tag)
          ++runs.back().count;
        else
          runs.push_back({dim, tag, type, &block, e, 1});
        ++total;
      }
    }
    for (std::size_t i = 0; i < data_.node_colors.size(); ++i)
      if (data_.node_colors[i] != no_color) {
        const int tag = entity(0, data_.node_colors[i]).tag;
        if (!runs.empty() && runs.back().block == nullptr && runs.back().tag == tag)
          ++runs.back().count;
        else
          runs.push_back({0, tag, 15, nullptr, static_cast<Index>(i), 1});
        ++total;
      }
    out_ << "$Elements\n";
    size_value(runs.size());
    sep();
    size_value(total);
    sep();
    size_value(total > 0 ? 1 : 0);
    sep();
    size_value(total);
    end_line();
    std::size_t tag = 0;
    std::vector<int> inverse;
    for (const Run& run : runs) {
      int_value(run.dim);
      sep();
      int_value(run.tag);
      sep();
      int_value(run.type);
      sep();
      size_value(static_cast<std::size_t>(run.count));
      end_line();
      if (run.block == nullptr) {
        // Coloured nodes of one colour, skipping the uncoloured nodes between them.
        Index node = run.first;
        for (Index k = 0; k < run.count; ++k, ++node) {
          while (data_.node_colors[static_cast<std::size_t>(node)] == no_color) ++node;
          size_value(++tag);
          sep();
          size_value(static_cast<std::size_t>(node) + 1);
          end_line();
        }
        continue;
      }
      const std::vector<int>& order = permutation(run.block->key, MeshFormat::gmsh);
      inverse.resize(order.size());
      for (std::size_t i = 0; i < order.size(); ++i) inverse[static_cast<std::size_t>(order[i])] = static_cast<int>(i);
      const auto npe = static_cast<std::size_t>(run.block->nodes_per_element);
      for (Index e = run.first; e < run.first + run.count; ++e) {
        size_value(++tag);
        const Index* nodes = run.block->nodes.data() + static_cast<std::size_t>(e) * npe;
        for (std::size_t k = 0; k < npe; ++k) {
          sep();
          size_value(static_cast<std::size_t>(nodes[inverse[k]]) + 1);
        }
        end_line();
      }
    }
    end_section("$EndElements");
  }

  void write_field(const DataField& field) {
    if (field.components > 9) {
      warn("write_mesh: " + path_ + ": the data array \"" + field.name +
           "\" has more than 9 components, which Gmsh cannot store: it is not written");
      return;
    }
    // Gmsh fields have 1, 3 or 9 components: padded with zeros.
    const int components = field.components <= 1 ? 1 : field.components <= 3 ? 3 : 9;
    const std::size_t items =
        field.components > 0 ? field.values.size() / static_cast<std::size_t>(field.components) : 0;
    const char* section = field.on_cells ? "ElementData" : "NodeData";
    out_ << "$" << section << "\n1\n\"" << field.name << "\"\n1\n0\n3\n0\n" << components << "\n" << items << "\n";
    for (std::size_t i = 0; i < items; ++i) {
      if (binary_)
        out_.binary<int>(static_cast<int>(i + 1));
      else
        out_ << i + 1;
      for (int c = 0; c < components; ++c) {
        const double value = c < field.components
                                 ? field.values[i * static_cast<std::size_t>(field.components) + static_cast<std::size_t>(c)]
                                 : 0.0;
        sep();
        real_value(value);
      }
      end_line();
    }
    if (binary_) out_ << '\n';
    out_ << "$End" << section << "\n";
  }

  const MeshData& data_;
  std::string path_;
  OutputFile out_;
  bool binary_;
  std::vector<Entity> entities_;
  std::map<std::pair<int, int>, std::size_t> entity_of_;
  int next_tag_[4] = {0, 0, 0, 0};
  std::set<int> unwritten_colors_;
};

}  // namespace

MeshData GmshFormat::read(const std::string& path, const ReadOptions& options) {
  return GmshReader(path, options).read();
}

void GmshFormat::write(const MeshData& data, const std::string& path, const WriteOptions& options) {
  GmshWriter(data, path, options).write();
}

bool GmshFormat::storable(const ElementKey& key) { return gmsh_type(key) != 0; }

}  // namespace fe::detail
