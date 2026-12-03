#pragma once
/// \file
/// Jacobian matrices of the maps of the cells and the quantities derived from them; indicators of size and quality.

#include <Eigen/Dense>

#include <cstddef>
#include <cstdint>
#include <vector>

#include "fe/reference/types.hpp"

namespace fe {

/// Jacobian matrix of the map of a cell at one point, SpaceDim x Dim: column a is the derivative of the map along the
/// reference coordinate a.
template <class T, int SpaceDim, int Dim>
using Jacobian = Eigen::Matrix<T, SpaceDim, Dim>;

/// Per point: det J when Dim = SpaceDim (negative where the cell is inverted), sqrt(det(J^T J)) when Dim < SpaceDim
/// (the length or area element), 1 when Dim = 0. `out` is resized to J.size().
template <class T, int SpaceDim, int Dim>
void determinants(const std::vector<Jacobian<T, SpaceDim, Dim>>& J, Vector<T>& out) {
  static_assert(0 <= Dim && Dim <= SpaceDim && SpaceDim <= 3, "determinants: need 0 <= Dim <= SpaceDim <= 3");
  out.resize(static_cast<Eigen::Index>(J.size()));
  for (std::size_t q = 0; q < J.size(); ++q) {
    T value = T(1);
    if constexpr (Dim == SpaceDim && Dim > 0)
      value = J[q].determinant();
    else if constexpr (Dim == 1)
      value = J[q].norm();
    else if constexpr (Dim == 2)
      value = J[q].col(0).cross(J[q].col(1)).norm();  // SpaceDim = 3
    out(static_cast<Eigen::Index>(q)) = value;
  }
}

/// Allocating version.
template <class T, int SpaceDim, int Dim>
Vector<T> determinants(const std::vector<Jacobian<T, SpaceDim, Dim>>& J) {
  Vector<T> out;
  determinants(J, out);
  return out;
}

/// Per point: J^-T when Dim = SpaceDim, J (J^T J)^-1 when Dim < SpaceDim; they map the reference gradients to the
/// gradients (tangential gradients on a surface or a line). Undefined where the cell is degenerate. `out` is resized to
/// J.size() and may be J itself.
template <class T, int SpaceDim, int Dim>
void inverse_transposes(const std::vector<Jacobian<T, SpaceDim, Dim>>& J, std::vector<Jacobian<T, SpaceDim, Dim>>& out) {
  static_assert(0 <= Dim && Dim <= SpaceDim && SpaceDim <= 3, "inverse_transposes: need 0 <= Dim <= SpaceDim <= 3");
  out.resize(J.size());
  if constexpr (Dim > 0) {
    for (std::size_t q = 0; q < J.size(); ++q) {
      Jacobian<T, SpaceDim, Dim> result;
      if constexpr (Dim == SpaceDim) {
        result = J[q].inverse().transpose();
      } else {
        const Eigen::Matrix<T, Dim, Dim> metric = J[q].transpose() * J[q];
        result = J[q] * metric.inverse();
      }
      out[q] = result;
    }
  }
}

/// Allocating version.
template <class T, int SpaceDim, int Dim>
std::vector<Jacobian<T, SpaceDim, Dim>> inverse_transposes(const std::vector<Jacobian<T, SpaceDim, Dim>>& J) {
  std::vector<Jacobian<T, SpaceDim, Dim>> out;
  inverse_transposes(J, out);
  return out;
}

/// Options of Mesh::project.
template <class T>
struct ProjectionOptions {
  bool inside = true;      ///< true: the reference point stays in the reference element; false: any reference point
                           ///< (the polynomial map is extended beyond the cell)
  T tolerance = T(0);      ///< on the steps |d xi| (reference coordinates); 0 means 100 machine epsilons
  int max_iterations = 50;
};

/// Result of the version of Mesh::project that returns it.
template <class T>
struct Projection {
  Matrix<T> xi;      ///< reference points, Dim x n
  Matrix<T> points;  ///< their images F(xi), SpaceDim x n
  int failures = 0;  ///< number of points for which the method did not converge
};

/// Characteristic size of a cell (0 for a point).
enum class CellSize : std::uint8_t {
  diameter,   ///< largest distance between two nodes (between two vertices for straight cells): the h of a priori estimates
  min_edge,   ///< shortest edge, as the straight distance between its vertices: CFL conditions
  equivalent  ///< measure^(1/Dim): the side of the cube of the same measure
};

/// Quality indicators, normalised to 1 for the ideal cell (1 for every point and, except scaled_jacobian, every line).
enum class Quality : std::uint8_t {
  scaled_jacobian,  ///< min det J / max |det J| over the nodes: every shape and order; <= 0 for an inverted or folded
                    ///< cell (on surfaces and lines, sqrt(det(J^T J)) >= 0 measures the distortion only)
  mean_ratio,       ///< Liu-Joe mean ratio of the simplex of the vertices (simplices), mean over the corner simplices
                    ///< (quadrangles, hexahedra, prisms); negative for an inverted cell; throws for pyramids
  edge_ratio,       ///< shortest edge / longest edge, straight distances between the vertices
  radius_ratio      ///< Dim * inradius / circumradius of the simplex of the vertices (simplices only; throws otherwise)
};

}  // namespace fe
