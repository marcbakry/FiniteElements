// Medit .mesh files (text): vertices and elements of orders 1 to 4 with their references (libMeshb keywords Edges,
// TrianglesP2, QuadrilateralsQ3, HexahedraQ4, ...).
//
// Node order of the elements of order 2 or more: libMeshb fixes none, and a file may give the order of each kind with
// an ordering keyword (TrianglesP2Ordering, ...), which lists for each node its Bezier indices, its coordinates times
// the order: barycentric coordinates for triangles and tetrahedra (index k for vertex k), coordinates along the axes for
// edges, quadrangles and hexahedra. A kind without ordering keyword has the default order of ViZiR 4 (medit_points),
// which gmsh follows for the elements of order 2 it writes. The writer uses that order and writes the ordering keyword
// of each kind of order 2 or more.

#include <algorithm>
#include <array>
#include <cctype>
#include <iterator>
#include <optional>
#include <string>
#include <vector>

#include "fe/reference/warning.hpp"
#include "formats.hpp"

namespace fe::detail {
namespace {

constexpr const char* reading = "read_mesh";
constexpr const char* writing = "write_mesh";
constexpr int max_order = 4;

std::string lower(std::string_view word) {
  std::string out(word);
  std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return out;
}

/// Shapes of the elements: shape, keyword stem, letter of the orders, Bezier indices per node in an ordering.
struct MeditShape {
  Shape shape;
  const char* stem;
  char letter;
  int indices;
};
constexpr MeditShape medit_shapes[] = {
    {Shape::line, "Edges", 'P', 1},          {Shape::triangle, "Triangles", 'P', 3},
    {Shape::quadrangle, "Quadrilaterals", 'Q', 2}, {Shape::tetrahedron, "Tetrahedra", 'P', 4},
    {Shape::hexahedron, "Hexahedra", 'Q', 3},
};
constexpr int num_medit_shapes = static_cast<int>(std::size(medit_shapes));

/// A kind of element: shape (index in medit_shapes) and order.
struct Kind {
  int shape;
  int order;

  const MeditShape& info() const { return medit_shapes[static_cast<std::size_t>(shape)]; }
  bool simplex() const { return info().shape == Shape::triangle || info().shape == Shape::tetrahedron; }
  int index() const { return shape * max_order + order - 1; }
  /// Edges, EdgesP2, ..., Quadrilaterals, QuadrilateralsQ2, ...
  std::string keyword() const {
    std::string name = info().stem;
    if (order > 1) name += info().letter + std::to_string(order);
    return name;
  }
  /// EdgesP1Ordering, EdgesP2Ordering, ...
  std::string ordering_keyword() const {
    return info().stem + std::string(1, info().letter) + std::to_string(order) + "Ordering";
  }
  int nodes() const {
    const int p = order;
    switch (info().shape) {
      case Shape::line:
        return p + 1;
      case Shape::triangle:
        return (p + 1) * (p + 2) / 2;
      case Shape::quadrangle:
        return (p + 1) * (p + 1);
      case Shape::tetrahedron:
        return (p + 1) * (p + 2) * (p + 3) / 6;
      default:
        return (p + 1) * (p + 1) * (p + 1);
    }
  }
};

/// Kind of an element keyword, or of an ordering keyword (in lower case); nothing for another keyword.
std::optional<Kind> find_kind(const std::string& keyword, bool ordering) {
  for (int s = 0; s < num_medit_shapes; ++s)
    for (int p = 1; p <= max_order; ++p) {
      const Kind kind{s, p};
      if (keyword == lower(ordering ? kind.ordering_keyword() : kind.keyword())) return kind;
    }
  return std::nullopt;
}

/// Elements the framework does not read: keyword (in lower case), name, dimension, nodes.
struct MeditOther {
  const char* keyword;
  const char* name;
  int dim;
  int nodes;
};
constexpr MeditOther medit_others[] = {
    {"prisms", "Prisms", 3, 6},          {"prismsp2", "PrismsP2", 3, 18},     {"prismsp3", "PrismsP3", 3, 40},
    {"prismsp4", "PrismsP4", 3, 75},     {"pyramids", "Pyramids", 3, 5},      {"pyramidsp2", "PyramidsP2", 3, 14},
    {"pyramidsp3", "PyramidsP3", 3, 30}, {"pyramidsp4", "PyramidsP4", 3, 55},
};

bool is_identity(const std::vector<int>& order) {
  for (std::size_t i = 0; i < order.size(); ++i)
    if (order[i] != static_cast<int>(i)) return false;
  return true;
}

class MeditReader {
 public:
  MeditReader(const std::string& path, const ReadOptions&) : in_(path, reading) {}

  MeshData read() {
    for (;;) {
      const std::string_view word = next_word();
      if (word.empty()) break;
      if (!std::isalpha(static_cast<unsigned char>(word.front())))
        in_.fail("number " + std::string(word) +
                 " where a keyword is expected: the section above has more numbers than its keyword allows");
      const std::string keyword = lower(word);
      if (keyword == "end") break;
      if (keyword == "meshversionformatted") {
        in_.integer();
      } else if (keyword == "dimension") {
        dimension_ = static_cast<int>(in_.integer());
        if (dimension_ < 1 || dimension_ > 3) in_.fail("invalid dimension " + std::to_string(dimension_));
      } else if (keyword == "vertices") {
        vertices();
      } else if (keyword == "bezierbasis") {
        if (in_.integer() != 0) in_.fail("Bezier control points (BezierBasis 1) are not supported");
      } else if (const std::optional<Kind> kind = find_kind(keyword, false)) {
        elements(*kind);
      } else if (const std::optional<Kind> ordered = find_kind(keyword, true)) {
        ordering(*ordered);
      } else if (const MeditOther* other = find_other(keyword)) {
        const long long n = in_.integer();
        for (long long k = 0; k < n * (other->nodes + 1); ++k) in_.integer();
        data_.unsupported.push_back({other->dim, other->name, static_cast<Index>(n)});
      } else {
        skip_numbers();  // corners, ridges, normals, orderings of prisms, ...: numbers up to the next keyword
      }
    }
    reorder();
    return std::move(data_);
  }

 private:
  /// Next word, skipping the comments (# to the end of the line).
  std::string_view next_word() {
    for (;;) {
      if (in_.at_end()) return {};
      if (in_.buffer()[in_.position()] == '#') {
        in_.line();
        continue;
      }
      return in_.word();
    }
  }

  static const MeditOther* find_other(const std::string& keyword) {
    for (const MeditOther& e : medit_others)
      if (keyword == e.keyword) return &e;
    return nullptr;
  }

  void skip_numbers() {
    for (;;) {
      if (in_.at_end()) return;
      const char c = in_.buffer()[in_.position()];
      if (std::isalpha(static_cast<unsigned char>(c))) return;
      if (c == '#')
        in_.line();
      else
        in_.word();
    }
  }

  void vertices() {
    if (dimension_ == 0) in_.fail("Vertices before Dimension");
    const long long n = in_.integer();
    if (n < 0) in_.fail("negative number of vertices");
    data_.coordinates.reserve(data_.coordinates.size() + static_cast<std::size_t>(3 * n));
    data_.node_colors.reserve(data_.node_colors.size() + static_cast<std::size_t>(n));
    for (long long k = 0; k < n; ++k) {
      for (int c = 0; c < 3; ++c) data_.coordinates.push_back(c < dimension_ ? in_.real() : 0.0);
      data_.node_colors.push_back(static_cast<int>(in_.integer()));
    }
  }

  /// Elements in the node order of the file: reorder() permutes them once the orderings are known.
  void elements(const Kind& kind) {
    const long long n = in_.integer();
    if (n < 0) in_.fail("negative number of elements");
    const int npe = kind.nodes();
    ElementBlock block{lagrange_key(kind.info().shape, kind.order), npe, {}, {}};
    block.nodes.reserve(static_cast<std::size_t>(n) * static_cast<std::size_t>(npe));
    block.colors.reserve(static_cast<std::size_t>(n));
    const Index num_nodes = data_.num_nodes();
    for (long long k = 0; k < n; ++k) {
      for (int j = 0; j < npe; ++j) {
        const long long v = in_.integer() - 1;
        if (v < 0 || v >= num_nodes) in_.fail("node " + std::to_string(v + 1) + " out of range");
        block.nodes.push_back(static_cast<Index>(v));
      }
      block.colors.push_back(static_cast<int>(in_.integer()));
    }
    if (n > 0) {
      data_.blocks.push_back(std::move(block));
      kinds_.push_back(kind);
    }
  }

  /// Ordering keyword: the lattice point of each node of the file order (numerators over the order, along the axes).
  void ordering(const Kind& kind) {
    const std::string name = kind.ordering_keyword();
    const long long n = in_.integer();
    if (n != kind.nodes()) in_.fail(name + ": " + std::to_string(n) + " nodes instead of " + std::to_string(kind.nodes()));
    const int dim = fe::dimension(kind.info().shape);
    const int first = kind.simplex() ? 1 : 0;  // barycentric coordinates: the first one goes with the vertex at 0
    std::vector<std::array<int, 3>> points;
    points.reserve(static_cast<std::size_t>(n));
    for (long long k = 0; k < n; ++k) {
      std::array<long long, 4> indices{0, 0, 0, 0};
      long long sum = 0;
      for (int j = 0; j < kind.info().indices; ++j) {
        const long long b = in_.integer();
        if (b < 0 || b > kind.order)
          in_.fail(name + ": Bezier index " + std::to_string(b) + " outside 0 to " + std::to_string(kind.order));
        indices[static_cast<std::size_t>(j)] = b;
        sum += b;
      }
      if (kind.simplex() && sum != kind.order)
        in_.fail(name + ": Bezier indices adding up to " + std::to_string(sum) + " instead of " +
                 std::to_string(kind.order));
      std::array<int, 3> point{0, 0, 0};
      for (int a = 0; a < dim; ++a)
        point[static_cast<std::size_t>(a)] = static_cast<int>(indices[static_cast<std::size_t>(a + first)]);
      if (std::find(points.begin(), points.end(), point) != points.end())
        in_.fail(name + ": two nodes with the same Bezier indices");
      points.push_back(point);
    }
    orderings_[static_cast<std::size_t>(kind.index())] = std::move(points);
  }

  /// Puts the nodes of the elements in our order, with the ordering of the file or the default one.
  void reorder() {
    std::vector<Index> theirs;
    for (std::size_t b = 0; b < data_.blocks.size(); ++b) {
      ElementBlock& block = data_.blocks[b];
      const Kind& kind = kinds_[b];
      const auto& points = orderings_[static_cast<std::size_t>(kind.index())];
      const std::vector<int>* order = &permutation(block.key, MeshFormat::medit);
      std::vector<int> given;
      if (points) {
        given = lattice_permutation(block.key, *points);
        if (given.empty()) in_.fail_file(kind.ordering_keyword() + ": these are not the nodes of the element");
        order = &given;
      }
      if (is_identity(*order)) continue;
      const auto npe = static_cast<std::size_t>(block.nodes_per_element);
      theirs.resize(npe);
      for (Index e = 0; e < block.size(); ++e) {
        Index* nodes = block.nodes.data() + static_cast<std::size_t>(e) * npe;
        std::copy(nodes, nodes + npe, theirs.begin());
        for (std::size_t i = 0; i < npe; ++i) nodes[i] = theirs[static_cast<std::size_t>((*order)[i])];
      }
    }
  }

  Cursor in_;
  int dimension_ = 0;
  MeshData data_;
  std::vector<Kind> kinds_;  ///< kind of each block
  std::array<std::optional<std::vector<std::array<int, 3>>>, num_medit_shapes * max_order> orderings_;
};

/// Ordering keyword of a kind, for the default order.
void write_ordering(const Kind& kind, OutputFile& out) {
  const std::vector<std::array<int, 3>> points = medit_points(kind.info().shape, kind.order);
  const int dim = fe::dimension(kind.info().shape);
  out << "\n" << kind.ordering_keyword() << "\n" << points.size() << "\n";
  for (const std::array<int, 3>& point : points) {
    if (kind.simplex()) {
      int first = kind.order;
      for (int a = 0; a < dim; ++a) first -= point[static_cast<std::size_t>(a)];
      out << first;
    }
    for (int a = 0; a < dim; ++a) out << (a == 0 && !kind.simplex() ? "" : " ") << point[static_cast<std::size_t>(a)];
    out << '\n';
  }
}

}  // namespace

MeshData MeditFormat::read(const std::string& path, const ReadOptions& options) {
  return MeditReader(path, options).read();
}

void MeditFormat::write(const MeshData& data, const std::string& path, const WriteOptions&) {
  OutputFile out(path, writing);
  const int dimension = std::max(data.space_dim, 2);
  out << "MeshVersionFormatted 2\n\nDimension " << dimension << "\n\nVertices\n" << data.num_nodes() << "\n";
  for (Index i = 0; i < data.num_nodes(); ++i) {
    for (int c = 0; c < dimension; ++c) out << data.coordinates[static_cast<std::size_t>(3 * i + c)] << ' ';
    out << (data.node_colors.empty() ? no_color : data.node_colors[static_cast<std::size_t>(i)]) << '\n';
  }
  // One section per kind of element (shape and order), gathering its blocks; the kinds of order 2 or more are preceded
  // by their ordering keyword.
  for (int s = 0; s < num_medit_shapes; ++s)
    for (int order = 1; order <= max_order; ++order) {
      const Kind kind{s, order};
      const auto of_kind = [&](const ElementBlock& block) {
        return block.key.shape == kind.info().shape && medit_order(block.key) == order;
      };
      Index count = 0;
      for (const ElementBlock& block : data.blocks)
        if (of_kind(block)) count += block.size();
      if (count == 0) continue;
      if (order > 1) write_ordering(kind, out);
      out << "\n" << kind.keyword() << "\n" << count << "\n";
      for (const ElementBlock& block : data.blocks) {
        if (!of_kind(block)) continue;
        const std::vector<int>& theirs = permutation(block.key, MeshFormat::medit);
        std::vector<int> inverse(theirs.size());
        for (std::size_t i = 0; i < theirs.size(); ++i) inverse[static_cast<std::size_t>(theirs[i])] = static_cast<int>(i);
        const auto npe = static_cast<std::size_t>(block.nodes_per_element);
        for (Index e = 0; e < block.size(); ++e) {
          const Index* nodes = block.nodes.data() + static_cast<std::size_t>(e) * npe;
          for (std::size_t k = 0; k < npe; ++k) out << nodes[inverse[k]] + 1 << ' ';
          out << block.colors[static_cast<std::size_t>(e)] << '\n';
        }
      }
    }
  out << "\nEnd\n";
  out.close();
  if (!data.fields.empty())
    warn("write_mesh: " + path + ": Medit files have no data arrays: " + std::to_string(data.fields.size()) +
         " arrays are not written");
}

bool MeditFormat::storable(const ElementKey& key) { return medit_order(key) != 0; }

}  // namespace fe::detail
