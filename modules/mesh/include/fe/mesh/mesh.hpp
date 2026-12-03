#pragma once
/// \file
/// Meshes made of cells of one dimension and of any order, in a space of dimension 1 to 3.

#include <Eigen/Geometry>

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "fe/elements/scalar_element.hpp"
#include "fe/mesh/detail/connectivity.hpp"
#include "fe/mesh/detail/tabulation.hpp"
#include "fe/mesh/geometry.hpp"
#include "fe/mesh/types.hpp"
#include "fe/reference/quadrature.hpp"

namespace fe {

namespace detail {
struct MeshAccess;
}  // namespace detail

/// Mesh made of cells of dimension Dim, with mixed shapes allowed (triangles and quadrangles, tetrahedra and
/// hexahedra), whose nodes have SpaceDim coordinates (0 <= Dim <= SpaceDim <= 3, SpaceDim >= 1): a BEM surface is a
/// Mesh<T, 2, 3>, a wire in the plane a Mesh<T, 1, 2>.
///
/// The geometry of a cell is a Lagrange (or serendipity) element of module 1: the nodes of the cell are numbered like
/// the degrees of freedom of that element (vertices, edges, faces, interior), and the map from the reference element
/// is F(xi) = sum_i x_i phi_i(xi). The cells, faces, edges and nodes carry colours, fe::no_color by default.
///
/// A mesh cannot be copied (clone() makes an explicit copy). Its const member functions are thread-safe; the topology
/// is built on first use.
template <class T, int Dim, int SpaceDim>
class Mesh {
  static_assert(0 <= Dim && Dim <= SpaceDim && 1 <= SpaceDim && SpaceDim <= 3,
                "Mesh: need 0 <= Dim <= SpaceDim <= 3 and SpaceDim >= 1");

 public:
  // --- construction ---

  /// Empty mesh (no node, no cell). An empty mesh is valid.
  Mesh() = default;
  /// Mesh with these nodes (moved in, not copied), SpaceDim x n, and no cell yet.
  explicit Mesh(PointMatrix<T, SpaceDim> nodes)
      : nodes_(std::move(nodes)), connectivity_(Dim, static_cast<Index>(nodes_.cols())) {}
  Mesh(Mesh&&) noexcept = default;
  Mesh& operator=(Mesh&&) noexcept = default;
  Mesh(const Mesh&) = delete;
  Mesh& operator=(const Mesh&) = delete;
  ~Mesh() = default;
  /// Explicit deep copy.
  Mesh clone() const { return Mesh(*this, CloneTag{}); }

  /// Appends cells of one kind. `cells`: one column per cell, its nodes in the order of `key` (the DOF order of the
  /// Lagrange or serendipity element of module 1: vertices, edges, faces, interior). `colors`: one per cell, or empty
  /// (fe::no_color). Throws std::invalid_argument, without changing the mesh, if the family is not Lagrange or
  /// Serendipity, if dimension(key.shape) != Dim, if the number of rows is not the number of nodes of the element, if
  /// a node number is out of range, if two vertices of a cell are the same node, or if the number of colours is wrong.
  void add_cells(const ElementKey& key, const Eigen::Ref<const IndexMatrix>& cells,
                 const std::vector<int>& colors = {});

  // --- sizes ---

  Index num_cells() const noexcept { return connectivity_.num_cells(); }
  /// Every node, used by a cell or not (a mesh read from a file has only the nodes its cells use).
  Index num_nodes() const noexcept { return static_cast<Index>(nodes_.cols()); }
  /// Distinct corner nodes of the cells: the nodes of the order-1 mesh.
  Index num_vertices() const { return static_cast<Index>(connectivity_.topology().vertex_nodes.size()); }
  /// Number of vertices (0), edges (1), faces (2) or cells (Dim). Throws unless 0 <= dim <= Dim.
  Index num_entities(int dim) const;
  /// True if the mesh has no cell.
  bool empty() const noexcept { return num_cells() == 0; }

  // --- nodes ---

  /// Coordinates of the nodes, SpaceDim x num_nodes().
  const PointMatrix<T, SpaceDim>& nodes() const noexcept { return nodes_; }
  /// Coordinates of the nodes as a writable view: they can be modified in place (the topology does not depend on
  /// them), but their number cannot change.
  Eigen::Ref<PointMatrix<T, SpaceDim>> nodes() noexcept { return nodes_; }
  /// Smallest box containing the nodes (a curved cell may go slightly outside it); empty for a mesh without nodes.
  Eigen::AlignedBox<T, SpaceDim> bounding_box() const;

  // --- cells ---

  /// Global node numbers of a cell, in the order of cell_key(cell).
  Span<Index> cell_nodes(Index cell) const {
    connectivity_.check_cell(cell, "Mesh::cell_nodes");
    return connectivity_.cell_nodes(cell);
  }
  /// Normalised key of the element that defines the geometry of a cell.
  const ElementKey& cell_key(Index cell) const {
    connectivity_.check_cell(cell, "Mesh::cell_key");
    return connectivity_.kind(connectivity_.cell_kind(cell)).key;
  }
  Shape cell_shape(Index cell) const { return cell_key(cell).shape; }
  const Orders& cell_orders(Index cell) const { return cell_key(cell).orders; }
  /// Element of module 1 that defines the geometric map of the cell (a light handle, shared by the cells of its kind).
  const ScalarElement<T, Dim>& cell_element(Index cell) const {
    connectivity_.check_cell(cell, "Mesh::cell_element");
    return *elements_[static_cast<std::size_t>(connectivity_.cell_kind(cell))];
  }

  // --- colours ---

  /// Colours of the entities of dimension `dim`: the cells for dim = Dim, the faces and edges numbered as in the
  /// topology, and for dim = 0 every node (vertices and high-order nodes), indexed by node number; the colour of
  /// vertex v is colors(0)[vertex_node(v)]. One int each, fe::no_color for an entity outside every physical group.
  /// Colours are attached to the entities, not to their numbers: they survive any change of the connectivity, but
  /// the colours of the edges and faces move to new storage when it changes (ask for them again). In a mesh of points
  /// (Dim = 0), dimension 0 is the cells. Throws unless 0 <= dim <= Dim.
  const std::vector<int>& colors(int dim = Dim) const { return connectivity_.colors(dim); }
  /// Writable view of the same colours: they can be modified in place, but their number cannot change.
  Eigen::Ref<Eigen::VectorXi> colors(int dim = Dim) {
    std::vector<int>& colors = connectivity_.colors(dim);
    Eigen::Map<Eigen::VectorXi> view(colors.data(), static_cast<Eigen::Index>(colors.size()));
    return Eigen::Ref<Eigen::VectorXi>(view);
  }
  /// Physical names of the colours of dimension `dim` (in Gmsh, a tag names one group per dimension).
  const std::map<int, std::string>& color_names(int dim = Dim) const { return connectivity_.color_names(dim); }
  std::map<int, std::string>& color_names(int dim = Dim) { return connectivity_.color_names(dim); }

  // --- topology (built on first use) ---

  /// Global numbers of the sub-entities of dimension `dim` of a cell, in the local order of module 0. dim = 0 gives
  /// vertex numbers (0 to num_vertices() - 1), not node numbers; dim = Dim gives the cell itself.
  Span<Index> cell_entities(Index cell, int dim) const;
  /// Orientation index (fe::orientation) of each sub-entity of dimension `dim` of a cell, in the local order.
  Span<std::uint8_t> cell_entity_orientations(Index cell, int dim) const;
  /// Vertices of entity (dim, e), as node numbers, in the reference order: increasing node numbers (orientation 0).
  Span<Index> entity_vertices(int dim, Index e) const;
  /// Every cell that contains entity (dim, e), with the local number of the entity in that cell.
  Span<CellEntity> entity_cells(int dim, Index e) const;
  /// Node of vertex v.
  Index vertex_node(Index v) const;
  /// Cells on the other side of facet `facet` of `cell`, with the local number of the facet there (Dim >= 1).
  /// Empty on the boundary; one cell in a conforming mesh (several where more than two cells meet, as at a junction
  /// of BEM panels). Across a hanging facet of a non-conforming mesh: from the coarse side, every fine cell whose
  /// facet covers part of it; from a fine side, the coarse cell.
  Span<CellEntity> neighbours(Index cell, int facet) const;
  /// True if no facet is hanging. Only non-conforming refinement creates hanging facets, so a mesh built from cells or
  /// read from a file is conforming.
  bool conforming() const noexcept { return connectivity_.hanging().empty(); }
  /// Across a hanging facet, from a fine side: the map from facet `facet` of `cell` (its reference coordinates eta, in
  /// the parametrization of module 0, entity_map<Dim - 1>(facet) of the cell's shape) into the reference coordinates of
  /// the coarse cell, the first cell of neighbours(cell, facet) whose facet is not this one (the only one, except at a
  /// junction of surface cells): xi = origin + jacobian * eta. Throws std::invalid_argument for a cell or a facet out of
  /// range, and for a facet that is not the fine side of a hanging facet.
  AffineMap<T, Dim, (Dim >= 1 ? Dim - 1 : 0)> hanging_map(Index cell, int facet) const;

  // --- geometry of one cell ---
  // The points are reference points of the cell, one per column (Dim x n). At arbitrary points, the basis of the
  // element of the cell is evaluated at each call. At the points of a quadrature rule of module 0 (on the shape of the
  // cell, or on one of its sub-entities from entity_quadrature), the mesh evaluates it once per kind of cell and rule,
  // on first use, and keeps it: later calls only multiply it by the coordinates of the nodes of the cell.

  /// Points x = F(xi): SpaceDim x n.
  void map(Index cell, PointsIn<T, Dim> xi, MatrixOut<T> x) const;
  void map(Index cell, const QuadratureRule<T, Dim>& rule, MatrixOut<T> x) const;
  Matrix<T> map(Index cell, PointsIn<T, Dim> xi) const;
  Matrix<T> map(Index cell, const QuadratureRule<T, Dim>& rule) const;
  /// Jacobian matrices dF/dxi, one per point. J is resized to n (no allocation once its capacity suffices).
  void jacobians(Index cell, PointsIn<T, Dim> xi, std::vector<Jacobian<T, SpaceDim, Dim>>& J) const;
  void jacobians(Index cell, const QuadratureRule<T, Dim>& rule, std::vector<Jacobian<T, SpaceDim, Dim>>& J) const;
  std::vector<Jacobian<T, SpaceDim, Dim>> jacobians(Index cell, PointsIn<T, Dim> xi) const;
  std::vector<Jacobian<T, SpaceDim, Dim>> jacobians(Index cell, const QuadratureRule<T, Dim>& rule) const;
  /// Lines in the plane and surfaces in space only (Dim = SpaceDim - 1 >= 1; throws otherwise): the points x = F(xi)
  /// and the unit normals, both SpaceDim x n. The normal is (J0 x J1) / |J0 x J1| on a surface; on a line it is
  /// (J0(1), -J0(0)) normalised, to the right of the line.
  void normals(Index cell, PointsIn<T, Dim> xi, MatrixOut<T> x, MatrixOut<T> n) const;
  void normals(Index cell, const QuadratureRule<T, Dim>& rule, MatrixOut<T> x, MatrixOut<T> n) const;
  /// Allocating versions: (points, normals).
  std::pair<Matrix<T>, Matrix<T>> normals(Index cell, PointsIn<T, Dim> xi) const;
  std::pair<Matrix<T>, Matrix<T>> normals(Index cell, const QuadratureRule<T, Dim>& rule) const;

  // --- measures, sizes and quality ---

  /// Length, area or volume (1 for a point), with a quadrature rule of module 0: of degree Dim (p - 1) on simplices of
  /// order p and Dim p - 1 per direction on tensor cells when Dim = SpaceDim, so that it is exact for det J; of degree
  /// Dim p - 1 on prisms and pyramids (exact on prisms and on affine pyramids); of degree 2p + 2 otherwise
  /// (sqrt(det(J^T J)) is not a polynomial). The integrand is |det J|.
  T measure(Index cell) const;
  /// Characteristic size.
  T size(Index cell, CellSize kind = CellSize::diameter) const;
  /// Quality of every cell (1 for the ideal cell): one value per cell. Throws std::invalid_argument for radius_ratio
  /// unless every cell is a simplex, and for mean_ratio if a cell is a pyramid. The ideal prism is the right prism on
  /// an equilateral triangle, as high as its edges.
  void quality(Quality indicator, Eigen::Ref<Vector<T>> out) const;
  Vector<T> quality(Quality indicator) const;

  // --- projection onto a cell ---

  /// For each point x_j (column j of x, SpaceDim x n), the reference point xi*_j = argmin 1/2 |x_j - F(xi)|^2, written
  /// into column j of xi (Dim x n), and its image F(xi*_j), written into column j of projected (SpaceDim x n). The
  /// search starts from the closest of the nodes and the centroid of the cell; it takes damped Gauss-Newton steps
  /// (Levenberg-Marquardt) while Newton steps, with the second derivatives of F, are not descent directions, and Newton
  /// steps near the solution; every step is checked by a backtracking line search. With options.inside, xi stays in
  /// the reference element: the faces where the descent leaves it are kept fixed. For Dim = SpaceDim and a point of
  /// the cell, the result is the inverse map. Returns the number of points for which the method did not converge
  /// within options.max_iterations (their columns hold the last iterate).
  int project(Index cell, PointsIn<T, SpaceDim> x, MatrixOut<T> xi, MatrixOut<T> projected,
              const ProjectionOptions<T>& options = {}) const;
  /// Version that returns its result: auto [xi, points, failures] = mesh.project(cell, x).
  Projection<T> project(Index cell, PointsIn<T, SpaceDim> x, const ProjectionOptions<T>& options = {}) const;

  // --- orientation and transformations ---

  /// Reverses the orientation of one cell, or of every cell, without changing the geometry: the nodes, high-order
  /// nodes included, are permuted by a reflection of the reference element (simplices: vertices 1 and 2 swapped;
  /// lines, quadrangles, hexahedra: x -> 1 - x; prisms: vertices 1 and 2, 4 and 5 swapped; pyramids: vertices 1 and 3
  /// swapped). A point has no orientation.
  void reverse_orientation(Index cell);
  void reverse_orientation();
  /// Orients the cells consistently and returns the number of reversed cells:
  /// - Dim = SpaceDim: every cell gets a positive Jacobian determinant (at its reference centroid);
  /// - Dim < SpaceDim: each connected part takes the orientation of its lowest-numbered cell, propagated across
  ///   facets; a closed surface in space, or a closed line in the plane, is then turned so that its normals point
  ///   outwards.
  /// Open parts (surfaces in space and lines in the plane), non-orientable parts and facets shared by more than two
  /// cells only give a warning (fe::warn), never an error.
  Index orient();
  /// x <- A x + b for every node. A reflection (det A < 0) reverses the orientation of the cells.
  void transform(const Eigen::Matrix<T, SpaceDim, SpaceDim>& A,
                 const Eigen::Matrix<T, SpaceDim, 1>& b = Eigen::Matrix<T, SpaceDim, 1>::Zero());
  /// x <- x + b.
  void translate(const Eigen::Matrix<T, SpaceDim, 1>& b);
  /// x <- center + factor (x - center).
  void scale(T factor, const Eigen::Matrix<T, SpaceDim, 1>& center = Eigen::Matrix<T, SpaceDim, 1>::Zero());

  // --- nodes ---

  /// Removes the nodes that no cell uses; returns the old number of each kept node. The kept nodes keep their order
  /// and their colours.
  std::vector<Index> remove_unused_nodes();

 private:
  friend struct detail::MeshAccess;
  using Point = Eigen::Matrix<T, SpaceDim, 1>;
  using CellJacobian = Jacobian<T, SpaceDim, Dim>;
  struct CloneTag {};
  Mesh(const Mesh& other, CloneTag)
      : nodes_(other.nodes_), connectivity_(other.connectivity_), elements_(other.elements_), tables_(other.tables_) {}

  static void check_dim(int dim, const char* where) {
    if (dim < 0 || dim > Dim)
      detail::invalid_argument(std::string(where) + ": dimension " + std::to_string(dim) + " is not between 0 and " +
                               std::to_string(Dim));
  }
  void check_entity(int dim, Index e, const char* where) const;
  const ScalarElement<T, Dim>& element_of(Index cell) const noexcept {
    return *elements_[static_cast<std::size_t>(connectivity_.cell_kind(cell))];
  }
  /// Coordinates of the nodes of a cell (SpaceDim x size), copied into `buffer`.
  Eigen::Map<PointMatrix<T, SpaceDim>> gather(Index cell, std::vector<T>& buffer) const;
  /// Coordinates of local vertex v of a cell.
  Point vertex(Index cell, int v) const;
  template <class Derived>
  static void write_jacobians(const Eigen::Map<PointMatrix<T, SpaceDim>>& X, const Eigen::MatrixBase<Derived>& gradients,
                              std::vector<CellJacobian>& J);
  template <class Derived>
  static void write_normals(const Eigen::Map<PointMatrix<T, SpaceDim>>& X, const Eigen::MatrixBase<Derived>& gradients,
                            MatrixOut<T>& n);
  static Orders measure_orders(const ElementKey& key);
  std::pair<T, T> edge_extremes(Index cell) const;
  T cell_quality(Index cell, Quality indicator) const;
  T mean_ratio(Index cell) const;
  T radius_ratio(Index cell) const;
  /// Node permutation that reverses the cells of kind k.
  std::vector<int> reversal(int k) const;
  void reverse_cells(const std::vector<Index>& cells);
  Index orient_manifold();
  /// Value, Jacobian and (if derivatives = 2) second derivatives of the map of a cell at one reference point.
  struct LocalMap {
    Point value;
    CellJacobian jacobian;
    std::array<Eigen::Matrix<T, Dim, Dim>, SpaceDim> hessians;
  };
  static void local_map(const ScalarElement<T, Dim>& element, const Eigen::Map<PointMatrix<T, SpaceDim>>& X,
                        const Eigen::Matrix<T, Dim, 1>& xi, int derivatives, LocalMap& out);
  /// Projection of one point, from xi; returns true if it converged.
  static bool project_point(const ScalarElement<T, Dim>& element, const Eigen::Map<PointMatrix<T, SpaceDim>>& X,
                            const Point& target, Eigen::Matrix<T, Dim, 1>& xi, Point& image,
                            const ProjectionOptions<T>& options);
  /// (1 / SpaceDim) times the integral of x . n over the cells of `part` (reversed where flip is 1).
  T enclosed_volume(const std::vector<Index>& part, const std::vector<int>& flip) const;

  PointMatrix<T, SpaceDim> nodes_;
  detail::Connectivity connectivity_{Dim, 0};
  std::vector<std::shared_ptr<const ScalarElement<T, Dim>>> elements_;  ///< one per kind of cells
  detail::TabulationCache<T, Dim> tables_;
};

namespace detail {

/// Internal access to the hanging facets of a mesh: non-conforming refinement makes them, and the functions of
/// operations.hpp keep them where they still apply.
struct MeshAccess {
  template <class T, int Dim, int SpaceDim>
  static const std::vector<HangingFacet>& hanging(const Mesh<T, Dim, SpaceDim>& mesh) noexcept {
    return mesh.connectivity_.hanging();
  }
  template <class T, int Dim, int SpaceDim>
  static void set_hanging(Mesh<T, Dim, SpaceDim>& mesh, std::vector<HangingFacet> hanging) {
    mesh.connectivity_.set_hanging(std::move(hanging));
  }
  /// Marks of the tetrahedra for conforming refinement.
  template <class T, int Dim, int SpaceDim>
  static const std::vector<TetrahedronMarks>& marks(const Mesh<T, Dim, SpaceDim>& mesh) noexcept {
    return mesh.connectivity_.marks();
  }
  template <class T, int Dim, int SpaceDim>
  static void set_marks(Mesh<T, Dim, SpaceDim>& mesh, std::vector<TetrahedronMarks> marks) noexcept {
    mesh.connectivity_.set_marks(std::move(marks));
  }
  /// Number of the kind of a cell, and the number of kinds.
  template <class T, int Dim, int SpaceDim>
  static int kind(const Mesh<T, Dim, SpaceDim>& mesh, Index cell) noexcept {
    return mesh.connectivity_.cell_kind(cell);
  }
  template <class T, int Dim, int SpaceDim>
  static int num_kinds(const Mesh<T, Dim, SpaceDim>& mesh) noexcept {
    return static_cast<int>(mesh.elements_.size());
  }
  /// Reorders the nodes of the listed cells: new node k of a cell of kind q is its old node permutations[q][k].
  template <class T, int Dim, int SpaceDim>
  static void permute_cell_nodes(Mesh<T, Dim, SpaceDim>& mesh, const std::vector<Index>& cells,
                                 const std::vector<std::vector<int>>& permutations) {
    mesh.connectivity_.permute_cell_nodes(cells, permutations);
  }
};

}  // namespace detail
}  // namespace fe

#include "fe/mesh/detail/mesh_impl.hpp"

#if FE_EXTERN_TEMPLATES
namespace fe {
#define FE_DECLARE_MESH(T, Dim, SpaceDim) extern template class Mesh<T, Dim, SpaceDim>;
FE_FOR_EACH_MESH(FE_DECLARE_MESH)
#undef FE_DECLARE_MESH
}  // namespace fe
#endif
