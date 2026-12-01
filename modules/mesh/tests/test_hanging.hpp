#pragma once
/// \file
/// Checks of the hanging facets of non-conforming meshes, shared by the tests of the mesh module.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <vector>

#include "fe/mesh/mesh.hpp"
#include "fe_test_helpers.hpp"

namespace fe::test {

/// Hanging facets of a mesh (internal records).
template <class T, int Dim, int SpaceDim>
const std::vector<detail::HangingFacet>& hanging_facets(const Mesh<T, Dim, SpaceDim>& mesh) {
  return detail::MeshAccess::hanging(mesh);
}

/// Largest depth of the hanging facets of a mesh (0 if it is conforming).
template <class T, int Dim, int SpaceDim>
int max_depth(const Mesh<T, Dim, SpaceDim>& mesh) {
  int depth = 0;
  for (const auto& facet : hanging_facets(mesh)) depth = std::max(depth, facet.depth);
  return depth;
}

/// Checks the hanging facets of a mesh of straight cells: each record joins two facets of the mesh, its map takes
/// each vertex of the fine facet to its place in the coarse facet, and its depth matches the ratio of their sizes (a
/// swept facet may be halved along one direction only); the neighbours are symmetric.
template <class T, int Dim, int SpaceDim>
void check_hanging_facets(const Mesh<T, Dim, SpaceDim>& mesh) {
  constexpr int F = Dim - 1;
  const T tol = tolerance<T>(2000);
  const auto shape_of = [](const std::array<Index, 4>& vertices) {
    const auto count = std::find(vertices.begin(), vertices.end(), Index(-1)) - vertices.begin();
    return F == 1 ? Shape::line : count == 3 ? Shape::triangle : Shape::quadrangle;
  };
  for (const auto& facet : hanging_facets(mesh)) {
    const Shape coarse = shape_of(facet.coarse);
    const Shape fine = shape_of(facet.fine);
    const ScalarElement<T, F> element(normalize(ElementKey{Family::Lagrange, coarse, 1, {}}));
    const PointMatrix<T, F>& corners = reference_element<T, F>(fine).vertices();
    Eigen::Matrix<T, F, F> J;
    Eigen::Matrix<T, F, 1> origin;
    for (int a = 0; a < F; ++a) {
      origin(a) = static_cast<T>(facet.origin[static_cast<std::size_t>(a)]);
      for (int b = 0; b < F; ++b) J(a, b) = static_cast<T>(facet.jacobian[static_cast<std::size_t>(a + F * b)]);
    }
    const PointMatrix<T, F> eta = (J * corners).colwise() + origin;
    const Matrix<T> basis = element.bf(eta);
    Matrix<T> X(SpaceDim, basis.rows());
    for (Eigen::Index k = 0; k < basis.rows(); ++k) X.col(k) = mesh.nodes().col(facet.coarse[static_cast<std::size_t>(k)]);
    const Matrix<T> expected = X * basis;
    for (Eigen::Index j = 0; j < corners.cols(); ++j)
      EXPECT_LE((mesh.nodes().col(facet.fine[static_cast<std::size_t>(j)]) - expected.col(j)).norm(), tol)
          << "vertex " << j << " of a fine facet";
    // Halved depth times along one direction at least, and at most along every direction
    EXPECT_GE(facet.depth, 1);
    EXPECT_LE(std::abs(J.determinant()), std::pow(T(2), T(-facet.depth)) + tol);
    EXPECT_GE(std::abs(J.determinant()), std::pow(T(2), T(-F * facet.depth)) - tol);
  }
  for (Index c = 0; c < mesh.num_cells(); ++c)
    for (int k = 0; k < mesh.cell_entities(c, F).size(); ++k)
      for (const CellEntity& other : mesh.neighbours(c, k)) {
        const Span<CellEntity> back = mesh.neighbours(other.cell, other.entity);
        EXPECT_TRUE(std::any_of(back.begin(), back.end(), [&](const CellEntity& e) { return e.cell == c && e.entity == k; }))
            << "cell " << c << ", facet " << k << ": not a neighbour of its neighbour " << other.cell;
      }
}

}  // namespace fe::test
