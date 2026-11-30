#pragma once
// Internal to the library: points of the total-degree space P_m on the quadrangle and the hexahedron.

#include <vector>

#include "builder.hpp"

namespace fe::detail {

/// Unisolvent points of the total-degree space P_m on the reference quadrangle (Dim = 2) or hexahedron (Dim = 3),
/// [0, 1]^Dim, with [-1, 1] mapped onto [0, 1]:
/// - quadrangle: Padua points of the first family (Caliari, De Marchi, Vianello 2008),
///   (cos(j pi / m), cos(k pi / (m + 1))) with 0 <= j <= m, 0 <= k <= m + 1 and j + k odd; the centre for m = 0;
/// - hexahedron: Leja-layered Padua points. The planes z = t_j, j = 0..m, where the t_j are the Chebyshev-Lobatto
///   points cos(i pi / m) in Leja order, carry the Padua points of degree m - j. Unisolvent plane after plane.
/// open: the same points mapped onto [1/(m+2), (m+1)/(m+2)]^Dim (interior DOFs of BDM_points and N2_points).
template <int Dim>
std::vector<RPoint<Dim>> total_degree_points(int m, bool open);

}  // namespace fe::detail
