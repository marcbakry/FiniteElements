#pragma once
/// \file
/// The integration of the pairs of cells of a boundary element method, and of a cell seen from a point: the internal
/// interface between the assembly of module bem and the rules of `modules/bem/src/singular/`.
///
/// The rules never see a kernel. They return reference points and weights, and x - y computed without cancellation
/// where the points are close; the assembly evaluates the geometry, the bases and the kernel at these points
/// afterwards. They come from singint (M. Bakry, MIT licence), adapted to the framework:
/// - touching pairs (identical cells, a common edge, a common vertex) get relative-coordinate rules of Sauter-Schwab
///   type, built for any pair of shapes and cached per configuration: the singular set is moved to the origin, the
///   domain is cut where the inner domain changes shape, and each piece is a cone from the origin with a Gauss-Jacobi
///   rule along its rays (power singularities) or a generalized Gauss rule (logarithms, on lines);
/// - a point close to a cell gets a polar rule around its closest point: sinh and geometric pieces along the rays.
/// The pairs that do not touch are integrated by the assembly itself, with the rules of module 0.
///
/// Everything here works in double, whatever the scalar of the mesh.

#include <Eigen/Core>

#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "fe/reference/shape.hpp"
#include "fe/reference/types.hpp"

namespace fe::detail::singular {

using MatX = Eigen::MatrixXd;
using VecX = Eigen::VectorXd;
constexpr double kInf = std::numeric_limits<double>::infinity();

/// How two cells touch.
enum class Relation { separate, identical, common_vertex, common_edge, common_face };

/// Where a closest point lies on the reference element.
enum class Location { interior, facet, edge, vertex };

/// What a point rule is.
enum class Regime { self, near, far, negligible };

/// The pairs (local vertex of the test cell, local vertex of the trial cell) that are the same point. Empty when the
/// cells do not touch.
struct Contact {
  std::vector<std::pair<int, int>> shared_vertices;
  bool same_element = false;  ///< the test and the trial cells are the same cell
};

/// The numbers of points of the rules (names of singint).
struct RuleParameters {
  int n_s = 8;               ///< radial Gauss points per ray of the self point rules
  int n_u = 8;               ///< Gauss points per angular piece of the polar rules
  int n_g = 8;               ///< Gauss points per radial piece of the near point rules
  int n_far = 12;            ///< points per direction of the far rules of the point rules, at c_far h
  int n_far_min = 6;         ///< ... never fewer
  int n_pair[3] = {7, 7, 7}; ///< points per direction of the touching rules: identical, common edge, common vertex
  double l_u = 2.0;          ///< longest angular piece, in the asinh variable
  double sigma = 4.0;        ///< growth factor of the radial pieces of the near rules
  double c_far = 0.5;        ///< far when the distance is at least c_far times the size
  double self_factor = 0.1;  ///< a point within self_factor tolerance h of a cell is on it
  /// The cone pieces of the touching rules are bisected until their diameter is at most `spread` times their distance
  /// to the origin (infinite: never). singint bisects with 1.5, which pays at 1e-9 and beyond; at the accuracies of
  /// the boundary element methods the same accuracy costs 5 to 7 times fewer points without (implementation notes 13.3).
  double spread = kInf;
};

/// What a rule needs to know about the kernel and the accuracy.
struct Settings {
  double tol = 1e-6;
  /// The kernel behaves like r^-alpha (power singularities), or like log r when log is set. A rule for alpha also suits
  /// the weaker singularities r^-(alpha - 1), ..., but a rule for a weaker one than that of the kernel misses a term of
  /// relative size 1 / (n + 1)^2 along the rays. The touching rules use at most Zd - 1, Zd being the dimension of their
  /// relative coordinates: the principal value of a strong singularity between identical cells.
  double alpha = 1;
  bool log = false;
  RuleParameters p;
  double lambda = kInf;  ///< length over which the kernel varies by O(1) (oscillation); infinite when not set
  double ell = kInf;     ///< decay length: |K| <~ exp(-r / ell); infinite when the kernel does not decay
  bool single = false;   ///< the geometry is in float
  double log_piece = kInf;
  double p_len() const { return 6.0 * lambda; }
  double rho_eps() const { return std::isfinite(ell) ? ell * std::log(std::sqrt(2.0) / tol) : kInf; }
  /// The far rules resolve the kernel's own variation only on small cells.
  bool far_allowed(double h) const { return h <= 3.0 * std::min(lambda, ell); }
};

/// The geometry of a cell: the map F and its Jacobians at reference points, in double. y is q x N and dF is q x (N D),
/// row k holding dF_i/du_j (u_k) at column i + N j.
struct GeoView {
  Shape shape = Shape::triangle;
  int D = 0, N = 0;
  bool single = false;
  bool affine = false;  ///< F is affine (constant Jacobian): differences are exact from DF
  int order = 1;        ///< degree of F along a segment in any direction (2 p on a quadrangle of order p)
  std::function<void(const MatX& u, MatX& y, MatX& dF)> eval;
  /// F(u0 + du_k) - F(u0) without cancellation, q x N.
  std::function<void(const VecX& u0, const MatX& du, MatX& dy)> diff;
  /// The largest distance between the images of the vertices and the midpoints of the edges.
  std::function<double()> size;
  /// A ball that contains the cell.
  std::function<void(VecX& center, double& radius)> ball;
  MatX y_at(const MatX& u) const {
    MatX y, dF;
    eval(u, y, dF);
    return y;
  }
};

/// A point rule: the integral over the cell of f(x, y) is about the sum of weight_k f(x, y_k).
struct RuleD {
  MatX u;                ///< q x D reference nodes
  MatX du;               ///< q x D offsets from the centre of a polar rule
  VecX w;                ///< reference weights
  MatX y, dF, d;         ///< q x N, q x N D, and x - y (q x N) without cancellation
  VecX r, J, weight;     ///< |x - y|, the measure |J_F| and the weights w |J_F|
  VecX x;                ///< the target (F(u*) for a self target)
  VecX u_star;           ///< the closest point of the cell, in reference coordinates
  Regime regime = Regime::far;
  Location location = Location::interior;
  double delta = 0, h = 0, alpha = 1;
  bool converged = true;
};

/// A piece of the rule of two touching cells, of at most about 65536 pairs of points: the double integral of f(x, y)
/// over the test cell (x = F1(u)) and the trial cell (y = F2(v)) is about the sum over the pieces of
/// w_k |J1(u_k)| |J2(v_k)| f(F1(u_k), F2(v_k)).
///
/// Near the singular set, at the rows `close`, x - y loses its relative accuracy, and the piece gives what computes it
/// without cancellation: u = b1 + o1 and v = b2 + o2 with F1(b1) = F2(b2) a point of the shared face, so that
///   x - y = sum_j s_j (DF1(b1 + t_j o1) o1 - DF2(b2 + t_j o2) o2),
/// with the Gauss rule (t_j, s_j) of m points on [0, 1], exact for maps of degree up to 2m. The points b + t_j o are
/// p1 and p2, row m r + j for close row r.
///
/// The points depend only on the configuration of the pair (its shapes, the shared vertex, edge or face and its place
/// in each cell, the order of the rule and the degree of the maps), so that every pair of cells that touch in the same
/// way gets the same piece, and the ids name u, v, p1 and p2 for the rest of the program: an id is never given twice,
/// even after clear_rule_cache, and the assembly tabulates the bases and the geometry under it.
struct TouchingPiece {
  std::uint64_t u_id = 0, v_id = 0, p1_id = 0, p2_id = 0;
  MatX u, v;  ///< q x D1, q x D2 reference nodes
  VecX w;     ///< reference weights
  std::vector<Index> close;  ///< the rows near the singular set (c of them)
  MatX o1, o2;               ///< c x D1, c x D2
  MatX p1, p2;               ///< (m c) x D1, (m c) x D2
  VecX s;                    ///< the Gauss weights s_j (m)
};

/// The rule of a configuration of two touching cells, in pieces.
struct TouchingRule {
  Relation relation = Relation::identical;
  std::vector<TouchingPiece> pieces;
};

/// The rule of a pair of touching cells: built on the first use of its configuration, then kept. Only the shapes, the
/// sizes and the orders of the maps of test and trial are read. A kernel that decays like exp(-r / s.ell) with ell below
/// the size h of the cells gets 1 + ceil(log2(h / ell)) geometric pieces along the rays of the relative coordinates,
/// [0, 2^(1 - pieces)], ..., [1/2, 1], the first with the singular rule and the others with Gauss-Legendre rules. Throws std::invalid_argument for cells that do not
/// touch, and when the shared vertices are not a common face, edge or vertex of both cells.
std::shared_ptr<const TouchingRule> touching_rule(const GeoView& test, const GeoView& trial, const Contact& contact,
                                                  const Settings& s);

/// The rule of a point x and a cell; x_hat is the reference point of x when it is known to lie on the cell.
RuleD point_rule(const GeoView& g, const VecX& x, const std::optional<VecX>& x_hat, const Settings& s);

/// The closest point of a cell to x, and the distance.
struct Projection {
  VecX u;
  double dist = 0;
  Location location = Location::interior;
  bool converged = true;
};
Projection closest_point(const GeoView& g, const VecX& x);

/// Frees the cached rules of the touching pairs (they are rebuilt when needed again, with new ids).
void clear_rule_cache();

/// |J_F|: sqrt(det(J^T J)), or |det J| when J is square.
double measure_of(const MatX& J);

}  // namespace fe::detail::singular
