// internal.hpp -- declarations shared by the sources of the singular integration (not installed). Everything here
// works in double, on dynamic sizes, through the type-erased geometry of rules.hpp. Adapted from singint (M. Bakry,
// MIT licence).
#pragma once

#include <Eigen/Cholesky>
#include <Eigen/Dense>

#include <array>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

#include "fe/bem/singular/rules.hpp"

namespace fe::detail::singular {

constexpr double kPi = 3.14159265358979323846;

// ---------------------------------------------------------------------------------------------
// quadrature.cpp
// ---------------------------------------------------------------------------------------------
struct Rule1D {
  std::vector<double> x, w;
  int size() const { return static_cast<int>(x.size()); }
};
// Gauss-Jacobi rule on [0,1] for the weight (1-t)^a t^b, a, b > -1 (Gauss-Legendre for a = b = 0).
// Cached: the reference stays valid for the life of the program.
const Rule1D& gauss01(int n, double a = 0.0, double b = 0.0);
// Generalized Gauss rule on [0,1] with n nodes, exact for t^j and t^j log t, j < n (log_rules.hpp,
// written by tools/make_log_rules.py). Tabulated for even n up to 48: n is rounded up to even and
// capped at 48. Static: the reference stays valid for the life of the program.
const Rule1D& log01(int n);

struct RuleND {
  MatX x;  // q x m
  VecX w;  // q
};
// Collapsed (Stroud conical product) rule on the unit simplex {t >= 0, sum t <= 1} of dimension m,
// n^m points, exact for total degree 2n - 1. Cached.
const RuleND& simplex_rule(int m, int n);
// Tensor Gauss-Legendre rule on [0,1]^m. Cached.
const RuleND& box_rule(int m, int n);
inline const RuleND& reference_rule(bool simplex, int m, int n) {
  return simplex ? simplex_rule(m, n) : box_rule(m, n);
}

// ---------------------------------------------------------------------------------------------
// shapes.cpp: reference elements of dimension 0 to 3 (dimension 1 is both a simplex and a box)
// ---------------------------------------------------------------------------------------------
struct Face {                   // u = o + M s, s in the reference element of (dim, simplex)
  int dim = 0;
  bool simplex = true;
  VecX o;                       // D
  MatX M;                       // D x dim
  std::vector<int> vertices;    // element vertices on the face, in cyclic order for 2D faces
};

struct RefShape {
  int D = 0;
  bool simplex = true;
  int nv = 1;
  MatX V;                       // D x nv
  MatX A;                       // H-representation A u <= b, one row per facet
  VecX b;
  std::vector<Face> facets;     // facet j: row j of A tight
  std::vector<std::array<int, 2>> edges;
  VecX centroid;
};
const RefShape& ref_shape(int dim, bool simplex);
inline const RefShape& ref_shape(Shape s) {
  switch (s) {
    case Shape::line: return ref_shape(1, true);
    case Shape::triangle: return ref_shape(2, true);
    case Shape::quadrangle: return ref_shape(2, false);
    case Shape::tetrahedron: return ref_shape(3, true);
    default: return ref_shape(3, false);
  }
}

// Number of constraints tight at u (within tol), and the point moved into the closed element.
int tight_count(const RefShape& rs, const VecX& u, double tol = 1e-12);
VecX clamp_into(const RefShape& rs, const VecX& u);
// Largest t in [0, 1] with u + t du in the element (u inside).
double max_step(const RefShape& rs, const VecX& u, const VecX& du);
Location location_of(const RefShape& rs, const VecX& u, double tol = 1e-12);

// Affine symmetries of the reference element: sigma(u) = S u + t, sigma(V_i) = V_perm[i].
struct Symmetry {
  MatX S;
  VecX t;
  std::vector<int> perm;
};
const std::vector<Symmetry>& symmetries(int dim, bool simplex);

// Jacobian of node k as an N x D matrix (the layout of the Jacobians of GeoView::eval).
inline MatX jac_row(const MatX& dF, Index k, int N, int D) {
  MatX J(N, D);
  for (int j = 0; j < D; ++j)
    for (int i = 0; i < N; ++i) J(i, j) = dF(k, i + N * j);
  return J;
}

// ---------------------------------------------------------------------------------------------
// polar.cpp: rules in metric coordinates xi = L (u - u*) around the origin
// ---------------------------------------------------------------------------------------------
struct Radial {                 // nodes on [0, R] for integral of g(rho) rho^pow d rho
  bool self = true;             // self: g ~ rho^-alpha (Gauss-Jacobi); near: g ~ (delta^2 + rho^2)^(-alpha/2)
  int n = 10;
  double alpha = 1;
  int pow = 1;                  // dimension - 1
  double delta = 0;             // near: distance of the target
  double sigma = 4;
  double p_len = kInf;          // longest piece (oscillating kernels)
  bool log = false;             // self: g ~ p(rho) + q(rho) log rho instead (generalized Gauss rule, 2n nodes)
  double first = kInf;          // self, log: longest first piece; geometric pieces follow
  void nodes(double R, std::vector<double>& rho, std::vector<double>& w) const;
};

struct Angular {
  int n_u = 12;
  double l_u = 2.0;
  bool cut_at_foot = false;     // alpha > 1
  double p_len = kInf;          // oscillation: cut where the ray length grows by p_len
  double rho_max = kInf;        // truncation radius (decaying kernels)
};

// Polar rule around the origin over a convex polygon (counterclockwise) that contains it.
void polar2d(const std::vector<Eigen::Vector2d>& poly, const Angular& ang, const Radial& rad,
             std::vector<Eigen::Vector2d>& pts, std::vector<double>& w);

// ---------------------------------------------------------------------------------------------
// point_rule.cpp
// ---------------------------------------------------------------------------------------------
// L with L^T L = A^T A at u (upper triangular); false when degenerate (then regularised)
bool metric_factor(const GeoView& g, const VecX& u, MatX& L);
// Far rule (n points per direction) on the reference element
void far_nodes(const RefShape& rs, int n, MatX& U, VecX& W);
// Points per direction of the far rule at distance delta from an element of size h.
int far_order(const RuleParameters& p, double delta, double h);
// Self (delta = 0) or near polar rule around u*: reference nodes U, their offsets dU = U - u* before
// rounding (x - y is computed from them), and du weights.
bool polar_nodes(const GeoView& g, const VecX& u_star, bool self, double delta, const Settings& s, MatX& U, VecX& W,
                 MatX& dU);
// Geometry at the nodes, weights, and x - y (relative to u_center when given, from the offsets R.du:
// no cancellation).
void finish_rule(const GeoView& g, RuleD& R, const VecX* u_center);

// ---------------------------------------------------------------------------------------------
// polytope.cpp: small polytopes in dimension <= 6 (Galerkin relative coordinates)
// ---------------------------------------------------------------------------------------------
struct Polytope {               // {z : A z <= b}
  MatX A;
  VecX b;
  std::vector<VecX> vertices;
  std::vector<std::vector<int>> tight;  // for each vertex, the constraints tight there
};
// Vertex enumeration; false when empty or of lower dimension.
bool enumerate_vertices(Polytope& P, double tol = 1e-12);
// A piece of the boundary with an affine parametrisation g(t) = g0 + G t, t in a reference simplex or
// box of dimension G.cols().
struct Piece {
  VecX g0;
  MatX G;
  bool simplex = true;
};
// The facets of P that do not contain the origin, cut into simplices and parallelotopes.
std::vector<Piece> outer_pieces(const Polytope& P, double tol = 1e-12);

}  // namespace fe::detail::singular
