#pragma once
/// \file
/// The meshes of the examples of module bem: spheres and circles made of curved cells (docs/bem/ and
/// docs/tutorials/boundary-elements/). Any other mesh would do, such as one read from a file.

#include <fe/fe.hpp>

#include <array>
#include <cmath>
#include <map>
#include <utility>
#include <vector>

/// The sphere of radius `radius`: the octahedron refined `levels` times, curved triangles of order 2 with their nodes
/// on the sphere, oriented outwards.
inline fe::Mesh<double, 2, 3> unit_sphere(int levels, double radius = 1) {
  std::vector<std::array<Eigen::Vector3d, 3>> flat;
  for (int sx = 0; sx < 2; ++sx)
    for (int sy = 0; sy < 2; ++sy)
      for (int sz = 0; sz < 2; ++sz) {
        Eigen::Vector3d a = Eigen::Vector3d::Zero(), b = a, c = a;
        a(0) = sx ? -1 : 1, b(1) = sy ? -1 : 1, c(2) = sz ? -1 : 1;
        if ((sx + sy + sz) % 2 == 1) std::swap(b, c);
        flat.push_back({a, b, c});
      }
  for (int level = 0; level < levels; ++level) {
    std::vector<std::array<Eigen::Vector3d, 3>> finer;
    for (const auto& t : flat) {
      const Eigen::Vector3d ab = (t[0] + t[1]).normalized(), bc = (t[1] + t[2]).normalized(),
                            ca = (t[2] + t[0]).normalized();
      finer.push_back({t[0], ab, ca});
      finer.push_back({ab, t[1], bc});
      finer.push_back({ca, bc, t[2]});
      finer.push_back({ab, bc, ca});
    }
    flat = finer;
  }
  const fe::ElementKey key{fe::Family::Lagrange, fe::Shape::triangle, 2, {}};
  const fe::PointMatrix<double, 2> ref = fe::ScalarElement<double, 2>(key).dof_points();
  std::map<std::array<long long, 3>, fe::Index> index;
  std::vector<Eigen::Vector3d> nodes;
  fe::IndexMatrix cells(ref.cols(), static_cast<fe::Index>(flat.size()));
  for (std::size_t c = 0; c < flat.size(); ++c)
    for (fe::Index k = 0; k < ref.cols(); ++k) {
      const Eigen::Vector3d x =
          (flat[c][0] + ref(0, k) * (flat[c][1] - flat[c][0]) + ref(1, k) * (flat[c][2] - flat[c][0])).normalized();
      const std::array<long long, 3> id{std::llround(x(0) * 1e9), std::llround(x(1) * 1e9), std::llround(x(2) * 1e9)};
      const auto it = index.emplace(id, static_cast<fe::Index>(nodes.size()));
      if (it.second) nodes.push_back(x);
      cells(k, static_cast<fe::Index>(c)) = it.first->second;
    }
  fe::PointMatrix<double, 3> coordinates(3, static_cast<fe::Index>(nodes.size()));
  for (std::size_t k = 0; k < nodes.size(); ++k) coordinates.col(static_cast<fe::Index>(k)) = radius * nodes[k];
  fe::Mesh<double, 2, 3> mesh(std::move(coordinates));
  mesh.add_cells(key, cells);
  return mesh;
}

/// The circle of radius `radius`: `cells` curved lines of order 3 with their nodes on the circle, oriented outwards.
inline fe::Mesh<double, 1, 2> circle(int cells, double radius = 1) {
  const fe::ElementKey key{fe::Family::Lagrange, fe::Shape::line, 3, {}};
  const fe::PointMatrix<double, 1> ref = fe::ScalarElement<double, 1>(key).dof_points();  // the two ends, then inside
  fe::PointMatrix<double, 2> nodes(2, 3 * cells);
  fe::IndexMatrix lines(4, cells);
  for (int c = 0; c < cells; ++c) {
    lines.col(c) << 3 * c, (3 * c + 3) % (3 * cells), 3 * c + 1, 3 * c + 2;
    for (int k : {0, 2, 3}) {
      const double angle = 2 * fe::constants::pi * (c + ref(0, k)) / cells;
      nodes.col(lines(k, c)) << radius * std::cos(angle), radius * std::sin(angle);
    }
  }
  fe::Mesh<double, 1, 2> mesh(std::move(nodes));
  mesh.add_cells(key, lines);
  return mesh;
}
