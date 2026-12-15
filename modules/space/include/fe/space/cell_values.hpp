#pragma once
/// \file
/// Basis functions of a function space at points of one cell or of one facet of a cell, in physical coordinates.

#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <string>
#include <vector>

#include "fe/mesh/geometry.hpp"
#include "fe/reference/orientation.hpp"
#include "fe/space/function_space.hpp"

namespace fe {

/// Read-only views on the buffers of CellValues, valid until its next reinit.
template <class T>
using MatrixView = Eigen::Map<const Matrix<T>>;
template <class T>
using VectorView = Eigen::Map<const Vector<T>>;

/// The values of every basis function of a cell at each point, seen point by point. A view on the buffers of
/// CellValues, valid until its next reinit; nothing is copied.
/// - p[q]: the matrix of point q, one row per basis function (row i: function dofs()[i] of the CellValues), one column
///   per component (cols() columns);
/// - p.matrix(): the whole block, point q in columns cols() q to cols() q + cols() - 1: for products over all the
///   points at once, the fastest way to build local matrices.
template <class T, int Cols>
class PointValues {
 public:
  /// Values at one point.
  using Point = Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Cols>>;

  /// Iterator over the points, for range-for loops; it yields Point by value.
  class const_iterator {
   public:
    using iterator_category = std::input_iterator_tag;
    using value_type = Point;
    using difference_type = std::ptrdiff_t;
    using pointer = void;
    using reference = Point;

    Point operator*() const { return Point(data_ + rows_ * cols_ * q_, rows_, cols_); }
    const_iterator& operator++() noexcept {
      ++q_;
      return *this;
    }
    const_iterator operator++(int) noexcept {
      const const_iterator old = *this;
      ++q_;
      return old;
    }
    friend bool operator==(const const_iterator& a, const const_iterator& b) noexcept {
      return a.data_ == b.data_ && a.q_ == b.q_;
    }
    friend bool operator!=(const const_iterator& a, const const_iterator& b) noexcept { return !(a == b); }

   private:
    friend class PointValues;
    const_iterator(const T* data, Eigen::Index rows, Eigen::Index cols, Eigen::Index q) noexcept
        : data_(data), rows_(rows), cols_(cols), q_(q) {}

    const T* data_;
    Eigen::Index rows_, cols_, q_;
  };

  /// Number of points.
  int size() const noexcept { return size_; }
  /// Components per point: Cols, or the value size of the space when Cols is Dynamic.
  int cols() const noexcept { return static_cast<int>(cols_); }
  /// Values at point q (unchecked).
  Point operator[](int q) const { return Point(data_ + rows_ * cols_ * q, rows_, cols_); }
  const_iterator begin() const noexcept { return const_iterator(data_, rows_, cols_, 0); }
  const_iterator end() const noexcept { return const_iterator(data_, rows_, cols_, size_); }
  /// Every point: rows x (cols() size()).
  MatrixView<T> matrix() const { return MatrixView<T>(data_, rows_, cols_ * size_); }

 private:
  template <class, int, int>
  friend class CellValues;
  PointValues(const T* data, int rows, int cols, int size) noexcept
      : data_(data), rows_(rows), cols_(cols), size_(size) {}

  const T* data_;
  Eigen::Index rows_, cols_;
  int size_;
};

namespace detail {

/// Internal (module bem): reference points Dim x n that the caller keeps, unchanged and alive, until the next reinit,
/// and an id that names them for as long as the space lives: the same id must always mean the same points, and 0 is
/// not an id.
template <class T, int Dim>
struct KeptPoints {
  std::uint64_t id = 0;
  const PointMatrix<T, Dim>* points = nullptr;
};

}  // namespace detail

/// Basis functions of a space at points of one cell or of one facet of a cell, in physical coordinates. Row i of every
/// quantity is the global basis function dofs()[i] restricted to the cell: the orientations of the shared sub-entities
/// are already applied, and on a cell along a hanging facet the coarse functions that reach it through its hanging
/// sub-entities are among the rows (FunctionSpace::cell_dofs).
///
/// Maps, with J the Jacobian of the cell at the point, g = det J (signed) when Dim = SpaceDim and g = sqrt(det(J^T J))
/// on surfaces and wires, and J^+T = J^-T, or J (J^T J)^-1 on surfaces and wires (as fe::inverse_transposes):
/// - identity (Lagrange, Serendipity, DG, DG_points): u = u_ref, grad u = J^+T grad_ref u_ref (the tangential gradient
///   on surfaces and wires), and on plane and volume cells the Hessians with the second derivatives of the map;
/// - contravariant Piola (H(div)): u = J u_ref / g, div u = div_ref u_ref / g (the surface divergence on surfaces);
/// - covariant Piola (H(curl)): u = J^+T u_ref; curl u = J curl_ref u_ref / g if Dim = 3, the scalar curl
///   curl_ref u_ref / g if Dim = 2 (on a surface, n . curl u with the normal of the cell);
/// - l2_piola (DG and DG_points with SpaceOptions::l2_piola): u = u_ref / g, no derivative.
///
/// A work object: one per thread. Each quantity is computed on first access after reinit and kept until the next one;
/// the views it returns are valid until then. The space must outlive it and stay where it is (not moved).
template <class T, int Dim, int SpaceDim = Dim>
class CellValues {
  static_assert(1 <= Dim && Dim <= SpaceDim && SpaceDim <= 3, "CellValues: need 1 <= Dim <= SpaceDim <= 3");

 public:
  explicit CellValues(const FunctionSpace<T, Dim, SpaceDim>& space) : space_(&space) {}
  /// A CellValues keeps the address of its space: a temporary space is refused.
  explicit CellValues(FunctionSpace<T, Dim, SpaceDim>&&) = delete;
  CellValues(CellValues&&) noexcept = default;
  CellValues(const CellValues&) = delete;

  // --- placing the points ---

  /// The points of a rule on the shape of the cell. The reference basis at these points is tabulated once per element
  /// and rule, and kept by the space. Throws std::invalid_argument for an invalid cell or a rule on another shape.
  void reinit(Index cell, const QuadratureRule<T, Dim>& rule);
  /// Arbitrary reference points (Dim x n), copied: the basis is evaluated at each call; weights() are the measure
  /// factors alone (the rule weights taken as 1). Throws std::invalid_argument for an invalid cell.
  void reinit(Index cell, PointsIn<T, Dim> xi);
  /// Internal (module bem): points that the caller keeps and names by an id (detail::KeptPoints), for sets of points
  /// that come back on many cells, such as the rules of the touching pairs of boundary elements. The bases of the
  /// element and of the geometric element at them are tabulated once per element and id and kept by the space, as at
  /// the points of a rule, and the points are not copied; weights() are the measure factors alone, as at arbitrary
  /// points. Throws std::invalid_argument for an invalid cell, an id of 0 and null points.
  void reinit(Index cell, const detail::KeptPoints<T, Dim>& points);
  /// The points of a rule on the reference element of facet `facet` of the cell (its local number), taken in the
  /// reference orientation of the mesh facet: the two cells of an interior facet get the same physical points in the
  /// same order. The tables are kept per element, rule, facet and orientation. Throws std::invalid_argument for an
  /// invalid cell or facet, or a rule on another shape than the facet.
  void reinit(Index cell, int facet, const QuadratureRule<T, Dim - 1>& rule);
  /// Arbitrary points of the reference element of the facet ((Dim - 1) x n), in the reference orientation of the mesh
  /// facet, copied: the basis is evaluated at each call; weights() are the measure factors of the facet alone.
  void reinit(Index cell, int facet, PointsIn<T, Dim - 1> eta);
  /// The cell on the other side of facet `facet` of `cell` (mesh().neighbours(cell, facet), which must hold exactly
  /// one cell), at the points that reinit(cell, facet, rule) places: the same physical points in the same order. The
  /// weights are those of facet `facet` of `cell`, the normals point out of the cell across. From the fine side of a
  /// hanging facet, this is the coarse cell at the points of the fine facet (evaluated at each call, as arbitrary
  /// points). Throws std::invalid_argument for an invalid cell or facet, a rule on another shape than the facet, a
  /// boundary facet, the coarse side of a hanging facet (several cells across: use the fine sides) and a junction.
  void reinit_across(Index cell, int facet, const QuadratureRule<T, Dim - 1>& rule);
  /// The same at arbitrary points of facet `facet` of `cell` ((Dim - 1) x n, as in reinit(cell, facet, eta)).
  void reinit_across(Index cell, int facet, PointsIn<T, Dim - 1> eta);

  // --- what reinit fixed ---

  const FunctionSpace<T, Dim, SpaceDim>& space() const noexcept { return *space_; }
  /// The cell, -1 before the first reinit.
  Index cell() const noexcept { return cell_; }
  /// Number of rows: dofs().size(), which on the cells along hanging facets can differ from the number of functions of
  /// the element.
  int size() const noexcept { return size_; }
  /// Number of points n.
  int num_points() const noexcept { return n_; }
  /// space().cell_dofs(cell()).
  Span<Index> dofs() const noexcept { return dofs_; }

  // --- geometry at the points ---
  // Every accessor below throws std::invalid_argument before the first reinit.

  /// Points x = F(xi), SpaceDim x n.
  MatrixView<T> points() const;
  /// Integration weights: after a cell reinit, w_q |g_q| (|det J| on plane and volume cells, sqrt(det(J^T J)) on
  /// surfaces and wires); after a facet reinit, w_q times the length or area element of the facet (1 at the ends of a
  /// line). w_q = 1 at arbitrary points. The integral of f over the cell or the facet is about the sum of
  /// weights()(q) f(x_q).
  VectorView<T> weights() const;
  /// Jacobians of the map of the cell, one per point.
  const std::vector<Jacobian<T, SpaceDim, Dim>>& jacobians() const;
  /// Unit normals, SpaceDim x n. After a facet reinit: outward from the cell, in the tangent plane of the cell on
  /// surfaces and wires (J^+T times the outward normal of the reference element, normalised). After a cell reinit: the
  /// normals of a line in the plane or of a surface in space (as Mesh::normals); throws for the other cells.
  MatrixView<T> normals() const;

  // --- basis functions: one matrix per point, one row per function (see PointValues) ---

  /// Values, value size of the space columns: 1 (scalar families, l2_piola) or SpaceDim (H(div), H(curl)).
  PointValues<T, Eigen::Dynamic> bf() const;
  /// Gradients (row i: grad phi_i, tangential on surfaces and wires). Scalar families, not with l2_piola.
  PointValues<T, SpaceDim> grad_bf() const;
  /// Hessians (row i: d^2 phi_i / dx_a dx_b in column SpaceDim a + b). Scalar families, not with l2_piola, on plane and
  /// volume cells only (Dim = SpaceDim).
  PointValues<T, SpaceDim * SpaceDim> hessian_bf() const;
  /// Laplacians, under the same conditions as the Hessians.
  PointValues<T, 1> laplacian_bf() const;
  /// Divergences (the surface divergences on surfaces). H(div) families.
  PointValues<T, 1> div_bf() const;
  /// Curls: a scalar if Dim = 2 (also on surfaces), a vector if Dim = 3. H(curl) families.
  PointValues<T, Dim == 2 ? 1 : 3> curl_bf() const;
  /// Tangential rotationals (surface curls) on surfaces in space and on lines in the plane (Dim = SpaceDim - 1):
  /// curlS phi = grad phi x n, grad phi the tangential gradient (grad_bf) and n the unit normal of the cell (normals()).
  /// On a surface a tangent vector (3 columns); on a line in the plane the scalar (grad phi)_x n_y - (grad phi)_y n_x =
  /// -d phi / ds, s the arc length in the orientation of the line (n is on its right: outward on a closed curve
  /// traversed counterclockwise). Scalar families, not with l2_piola, after a cell reinit.
  PointValues<T, SpaceDim == 3 ? 3 : 1> curlS_bf() const;

 private:
  using CellJacobian = Jacobian<T, SpaceDim, Dim>;
  using Quantity = detail::BasisQuantity;

  // What has been computed since the last reinit: bits of done_.
  static constexpr std::uint32_t has_jacobians = 1u << 0, has_determinants = 1u << 1, has_inverses = 1u << 2,
                                 has_points = 1u << 3, has_weights = 1u << 4, has_normals = 1u << 5,
                                 has_map_hessians = 1u << 6, has_values = 1u << 7, has_gradients = 1u << 8,
                                 has_hessians = 1u << 9, has_laplacians = 1u << 10, has_divergences = 1u << 11,
                                 has_curls = 1u << 12, has_coordinates = 1u << 13,
                                 has_reference = 1u << 14,  // + the quantity: bits 14 to 16
                                 has_surface_curls = 1u << 17;
  /// Orientations of a facet: at most 8 (quadrangle).
  static constexpr int max_orientations = 8;

  /// A sub-entity of the cell whose functions are recombined by a dense block: row a of the cell becomes
  /// sum_b matrix(a, b) row owned[b], for the rows owned[a].
  struct Block {
    Indices owned;
    const Matrix<T>* matrix;
  };
  /// The closure correction of a dense block (detail::EntityTransform::closure): row closed[r] becomes
  /// row closed[r] - sum_b matrix(r, b) row owned[b], before the signs and the blocks.
  struct Closure {
    Indices owned;
    const std::vector<int>* closed;
    const Matrix<T>* matrix;
  };
  /// Tables of the element of one shape at the points of the last rule used on that shape.
  struct Memo {
    const QuadratureRule<T, Dim>* rule = nullptr;
    std::array<const Matrix<T>*, detail::num_basis_quantities> tables{};
  };
  /// Tables at the points of the last rule used on one facet of a shape seen in one orientation: of the element, and
  /// of the geometric element of the last cell (the cells of a shape may have different geometric elements).
  struct FacetMemo {
    const QuadratureRule<T, Dim - 1>* rule = nullptr;
    const ScalarElement<T, Dim>* geometry = nullptr;
    std::array<const Matrix<T>*, detail::num_basis_quantities> tables{}, geometry_tables{};
  };
  /// Tables at the last kept points used on a shape: of the element, and of the geometric element of the last cell.
  struct KeptMemo {
    std::uint64_t id = 0;
    const ScalarElement<T, Dim>* geometry = nullptr;
    std::array<const Matrix<T>*, detail::num_basis_quantities> tables{}, geometry_tables{};
  };

  /// Calls compute() unless `bit` is already done, then marks it done.
  template <class F>
  void once(std::uint32_t bit, F&& compute) const {
    if ((done_ & bit) != 0) return;
    compute();
    done_ |= bit;
  }
  /// Start of a buffer of at least `size` values: the buffers only grow.
  static T* take(std::vector<T>& buffer, Eigen::Index size) {
    if (buffer.size() < static_cast<std::size_t>(size)) buffer.resize(static_cast<std::size_t>(size));
    return buffer.data();
  }
  void start(Index cell);
  /// Checks the cell and the facet of a facet reinit; returns the shape of the facet.
  Shape check_facet(Index cell, int facet) const;
  /// Points of a facet reinit (after start): the reference points of the cell from those of the facet.
  void place_facet(int facet, PointsIn<T, Dim - 1> eta);
  /// The cell across facet `facet` of `cell` (reinit_across), and whether the facet is the same on both sides.
  CellEntity across(Index cell, int facet, bool& conforming) const;
  /// Points of reinit_across from the fine side of a hanging facet: those of facet `facet` of `cell` in the coarse cell
  /// `coarse` (after start(coarse.cell)).
  void place_across(Index cell, int facet, const CellEntity& coarse, PointsIn<T, Dim - 1> eta);
  FacetMemo& facet_memo() const {
    const auto entry = static_cast<std::size_t>(facet_ * max_orientations + orientation_);
    return facet_memo_[static_cast<std::size_t>(shape_)][entry];
  }
  /// Table of the geometric element of the cell at the points of the facet rule.
  const Matrix<T>& facet_geometry(Quantity quantity) const;
  /// Table of the geometric element of the cell at the kept points.
  const Matrix<T>& kept_geometry(Quantity quantity) const;
  /// The table of the geometric element at the points of a facet rule or at kept points; null at the points of a cell
  /// rule (the mesh has them) and at arbitrary points.
  const Matrix<T>* geometry_table(Quantity quantity) const {
    if (facet_rule_ != nullptr) return &facet_geometry(quantity);
    if (kept_ != nullptr) return &kept_geometry(quantity);
    return nullptr;
  }
  /// Nodes of the cell, SpaceDim x (nodes of the cell).
  Eigen::Map<const PointMatrix<T, SpaceDim>> coordinates() const;
  void check(const char* function) const;
  [[noreturn]] void unavailable(const char* function, const std::string& reason) const;
  void check_second_derivatives(const char* function) const;
  Eigen::Map<const PointMatrix<T, Dim>> reference_points() const {
    return Eigen::Map<const PointMatrix<T, Dim>>(kept_ != nullptr ? kept_->data() : xi_.data(), Dim, n_);
  }
  /// Quantity of the element at the points, size x (basis_width n): a table of the space or a buffer.
  const T* reference(Quantity quantity) const;
  /// g at each point.
  const T* determinants() const;
  /// J^+T at each point.
  const std::vector<CellJacobian>& inverse_transposes() const;
  /// Second derivatives of the map, SpaceDim x (Dim^2 n), d^2 F / dxi_a dxi_b of point q in column Dim^2 q + Dim a + b;
  /// null for a straight simplex.
  const T* map_hessians() const;
  /// Applies the closure corrections, the signs and the dense blocks of the cell to the rows of a buffer, one per
  /// function of the element (functions_ x width).
  void transform(T* data, Eigen::Index width) const;
  /// On a cell along a hanging facet, replaces the rows of a buffer after transform, one per function of the element,
  /// by those of the global functions of the cell (size x width); changes nothing on the other cells.
  void constrain(std::vector<T>& buffer, Eigen::Index width) const;
  /// True if the rows are the functions of the element as they are: no transform, no constraint.
  bool untransformed() const noexcept {
    return closures_.empty() && negated_.empty() && blocks_.empty() && constraint_ == nullptr;
  }

  const FunctionSpace<T, Dim, SpaceDim>* space_;
  const FiniteElement<T, Dim>* element_ = nullptr;
  Index cell_ = -1;
  Shape shape_ = Shape::point;
  int size_ = 0;
  int functions_ = 0;  ///< functions of the element, the rows of the computations before constrain
  int n_ = 0;
  Span<Index> dofs_;
  const detail::CellConstraint<T>* constraint_ = nullptr;  ///< the rows of a cell along a hanging facet, null otherwise
  const QuadratureRule<T, Dim>* rule_ = nullptr;  ///< rule of a cell reinit, null otherwise
  int facet_ = -1;                                ///< facet of a facet reinit, -1 otherwise
  int orientation_ = 0;                           ///< orientation of that facet in the cell
  const QuadratureRule<T, Dim - 1>* facet_rule_ = nullptr;  ///< rule of a facet reinit, null otherwise
  const QuadratureRule<T, Dim - 1>* across_rule_ = nullptr;  ///< rule of a reinit_across on a hanging facet: its weights
  Eigen::Matrix<T, Dim, Dim - 1> facet_jacobian_;  ///< d xi / d eta on the facet (eta in the orientation of the mesh)
  const PointMatrix<T, Dim>* kept_ = nullptr;  ///< kept points, null otherwise
  std::uint64_t kept_id_ = 0;                  ///< their id
  std::vector<T> xi_;         ///< reference points of the cell, without a cell rule (arbitrary points, facets)
  std::vector<Closure> closures_;
  std::vector<int> negated_;  ///< rows whose sign changes
  std::vector<Block> blocks_;

  mutable std::uint32_t done_ = 0;
  mutable std::array<Memo, detail::num_shapes> memo_{};
  /// Per shape, one entry per facet and orientation: facet * max_orientations + orientation.
  mutable std::array<std::vector<FacetMemo>, detail::num_shapes> facet_memo_;
  mutable std::array<KeptMemo, detail::num_shapes> kept_memo_{};
  mutable const ScalarElement<T, Dim>* geometry_element_ = nullptr;  ///< tables of the second derivatives of the map
  mutable const QuadratureRule<T, Dim>* geometry_rule_ = nullptr;
  mutable const Matrix<T>* geometry_table_ = nullptr;
  mutable bool affine_ = false;
  mutable std::vector<CellJacobian> jacobians_, inverses_;
  mutable std::vector<T> determinants_, points_, weights_, normals_, map_hessians_, coordinates_, geometry_;
  mutable std::array<std::vector<T>, detail::num_basis_quantities> reference_;
  mutable const T* values_ = nullptr;
  mutable std::vector<T> values_buffer_, gradients_, hessians_, laplacians_, divergences_, curls_, surface_curls_, rows_,
      product_, scratch_;
};

}  // namespace fe

#include "fe/space/detail/cell_values_impl.hpp"

#if FE_EXTERN_TEMPLATES
namespace fe {
#define FE_DECLARE_CELL_VALUES(T, Dim, SpaceDim) extern template class CellValues<T, Dim, SpaceDim>;
FE_FOR_EACH_SPACE(FE_DECLARE_CELL_VALUES)
#undef FE_DECLARE_CELL_VALUES
}  // namespace fe
#endif
