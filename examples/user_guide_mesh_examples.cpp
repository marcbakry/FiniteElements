// Every snippet of the mesh sections of docs/user_guide.md (sections 14 to 24), compiled and run; the printed values
// are those quoted in the guide. Built as the target fe_user_guide_mesh_examples (options FE_BUILD_EXAMPLES and
// FE_ENABLE_MESH) and run by ctest as UserGuideMeshExamples, so the snippets keep compiling as the code changes. When a
// snippet of the guide changes, change it here too.
#include <fe/fe.hpp>

#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using std::cout;

template <class V>
std::string list(fe::Span<V> values) {
  std::string s = "{";
  for (fe::Index k = 0; k < values.size(); ++k) s += (k ? ", " : "") + std::to_string(values[k]);
  return s + "}";
}
template <class V>
std::string list(const std::vector<V>& values) {
  return list(fe::Span<V>(values.data(), static_cast<fe::Index>(values.size())));
}
std::string list(const fe::Indices& values) {
  std::string s = "{";
  for (int k = 0; k < values.size(); ++k) s += (k ? ", " : "") + std::to_string(values[k]);
  return s + "}";
}

/// The mesh of most examples: the unit square as a quadrangle of colour 1, and on its right the triangle (1, 0),
/// (2, 0.5), (1, 1) of colour 2.
fe::Mesh<double, 2> square_and_triangle() {
  fe::PointMatrix<double, 2> nodes(2, 5);
  nodes << 0, 1, 1, 0, 2,  // x
      0, 0, 1, 1, 0.5;     // y
  fe::Mesh<double, 2> mesh(std::move(nodes));
  fe::IndexMatrix quadrangle(4, 1), triangle(3, 1);
  quadrangle << 0, 1, 2, 3;
  triangle << 1, 4, 2;
  mesh.add_cells({fe::Family::Lagrange, fe::Shape::quadrangle, 1, {}}, quadrangle, {1});
  mesh.add_cells({fe::Family::Lagrange, fe::Shape::triangle, 1, {}}, triangle, {2});
  return mesh;
}

/// The unit cube as 6 tetrahedra around its diagonal: node x + 2 y + 4 z at (x, y, z).
fe::Mesh<double, 3> kuhn_cube() {
  fe::PointMatrix<double, 3> nodes(3, 8);
  for (int v = 0; v < 8; ++v) nodes.col(v) << (v & 1), (v >> 1) & 1, (v >> 2) & 1;
  fe::Mesh<double, 3> mesh(std::move(nodes));
  fe::IndexMatrix cells(4, 6);
  cells << 0, 0, 0, 0, 0, 0,  //
      1, 1, 2, 2, 4, 4,       //
      3, 5, 3, 6, 5, 6,       //
      7, 7, 7, 7, 7, 7;
  mesh.add_cells({fe::Family::Lagrange, fe::Shape::tetrahedron, 1, {}}, cells);
  return mesh;
}

void building_section() {
  cout << "\n=== building a mesh\n";
  fe::PointMatrix<double, 2> nodes(2, 5);
  nodes << 0, 1, 1, 0, 2,  // x
      0, 0, 1, 1, 0.5;     // y
  fe::Mesh<double, 2> mesh(std::move(nodes));  // the nodes are moved in, not copied
  fe::IndexMatrix quadrangle(4, 1), triangle(3, 1);
  quadrangle << 0, 1, 2, 3;  // one column per cell, its nodes in the order of the element
  triangle << 1, 4, 2;
  mesh.add_cells({fe::Family::Lagrange, fe::Shape::quadrangle, 1, {}}, quadrangle, {1});  // colour 1
  mesh.add_cells({fe::Family::Lagrange, fe::Shape::triangle, 1, {}}, triangle, {2});      // colour 2
  cout << "cells " << mesh.num_cells() << ", nodes " << mesh.num_nodes() << ", vertices " << mesh.num_vertices()
       << ", edges " << mesh.num_entities(1) << "\n";
  cout << "cell 1: triangle " << (mesh.cell_shape(1) == fe::Shape::triangle) << ", order " << mesh.cell_orders(1)[0]
       << ", nodes " << list(mesh.cell_nodes(1)) << ", element size " << mesh.cell_element(1).size() << "\n";
  const Eigen::AlignedBox<double, 2> box = mesh.bounding_box();
  cout << "box " << box.min().transpose() << " to " << box.max().transpose() << "\n";
  mesh.nodes().col(4) << 2.0, 0.5;               // in place; the number of nodes cannot change
  const fe::Mesh<double, 2> copy = mesh.clone();  // meshes are moved, or copied on purpose
  cout << "copy: " << copy.num_cells() << " cells\n";
  try {
    mesh.add_cells({fe::Family::Lagrange, fe::Shape::triangle, 1, {}}, fe::IndexMatrix::Constant(3, 1, 9));
  } catch (const std::invalid_argument& e) {
    cout << e.what() << "\n";
  }
  // A triangle of order 2: its vertices, then the middles of its edges (1, 2), (0, 2) and (0, 1), the first one moved
  fe::PointMatrix<double, 2> points(2, 6);
  points << 0, 1, 0, 0.6, 0, 0.5,  //
      0, 0, 1, 0.6, 0.5, 0;
  fe::Mesh<double, 2> curved(std::move(points));
  fe::IndexMatrix six(6, 1);
  six << 0, 1, 2, 3, 4, 5;
  curved.add_cells({fe::Family::Lagrange, fe::Shape::triangle, 2, {}}, six);
  cout << "curved triangle: area " << curved.measure(0) << " (straight: 0.5)\n";
}

void topology_section() {
  cout << "\n=== topology\n";
  const fe::Mesh<double, 2> mesh = square_and_triangle();
  cout << "edges of cell 0 " << list(mesh.cell_entities(0, 1)) << ", orientations "
       << list(mesh.cell_entity_orientations(0, 1)) << "\n";
  cout << "vertices of cell 1 " << list(mesh.cell_entities(1, 0)) << ", node of vertex 4: " << mesh.vertex_node(4) << "\n";
  const fe::Index e = mesh.cell_entities(0, 1)[3];  // local edge 3 of the square, its right side
  cout << "edge " << e << ": vertices " << list(mesh.entity_vertices(1, e)) << ", cells";
  for (const fe::CellEntity& owner : mesh.entity_cells(1, e)) cout << " (" << owner.cell << ", " << owner.entity << ")";
  cout << "\n";
  for (const fe::CellEntity& other : mesh.neighbours(0, 3))
    cout << "across facet 3 of cell 0: cell " << other.cell << ", its facet " << other.entity << "\n";
  cout << "facet 0 of cell 0 is on the boundary: " << (mesh.neighbours(0, 0).size() == 0)
       << "; conforming: " << mesh.conforming() << "\n";
}

void colours_section() {
  cout << "\n=== colours\n";
  fe::Mesh<double, 2> mesh = square_and_triangle();
  const fe::Index right = mesh.cell_entities(0, 1)[3];  // the edge between the two cells
  mesh.colors(1)[right] = 7;                            // writable views of fixed size
  mesh.colors(0)[4] = 3;                                // colours of the nodes, by node number
  mesh.color_names(1)[7] = "interface";
  const fe::Mesh<double, 2>& m = mesh;  // the const versions return std::vector
  cout << "cells " << list(m.colors()) << ", edge " << right << ": " << m.colors(1)[static_cast<std::size_t>(right)] << " ("
       << m.color_names(1).at(7) << "), node 4: " << m.colors(0)[4] << ", node 0: " << m.colors(0)[0] << "\n";
}

void geometry_section() {
  cout << "\n=== geometry\n";
  const fe::Mesh<double, 2> mesh = square_and_triangle();
  fe::PointMatrix<double, 2> xi(2, 2);
  xi << 0.5, 0.25,  //
      0.5, 0.25;
  cout << "cell 1 at (0.5, 0.5) and (0.25, 0.25):\n" << mesh.map(1, xi) << "\n";
  const std::vector<fe::Jacobian<double, 2, 2>> J = mesh.jacobians(1, xi);
  cout << "J:\n" << J[0] << "\ndet J " << fe::determinants(J).transpose() << "\nJ^-T:\n" << fe::inverse_transposes(J)[0] << "\n";
  // At the points of a rule, into storage allocated once: the mesh keeps the basis of each kind of cell and rule
  const fe::QuadratureRule<double, 2>& rule = fe::quadrature<double, 2>(fe::Shape::quadrangle, 2);
  fe::Matrix<double> x(2, rule.size());
  std::vector<fe::Jacobian<double, 2, 2>> jacobians;
  fe::Vector<double> det;
  mesh.map(0, rule, x);
  mesh.jacobians(0, rule, jacobians);
  fe::determinants(jacobians, det);
  cout << "rule of " << rule.size() << " points on the square: integral of 1 = " << rule.weights().dot(det) << "\n";
  cout << "measures " << mesh.measure(0) << " " << mesh.measure(1) << "; cell 1: diameter " << mesh.size(1)
       << ", shortest edge " << mesh.size(1, fe::CellSize::min_edge) << "\n";
  cout << "edge ratio " << mesh.quality(fe::Quality::edge_ratio).transpose() << "; mean ratio "
       << mesh.quality(fe::Quality::mean_ratio).transpose() << "\n";
  // Normals of a line in the plane, to its right: the boundary is oriented outwards
  const fe::DerivedMesh<double, 1, 2> skin = fe::boundary(mesh);
  const auto [points, normals] = skin.mesh.normals(0, fe::PointMatrix<double, 1>::Constant(1, 1, 0.5));
  cout << "boundary line 0 at its middle: " << points.transpose() << ", normal " << normals.transpose() << "\n";
}

void projection_section() {
  cout << "\n=== projection\n";
  const fe::Mesh<double, 2> mesh = square_and_triangle();
  fe::PointMatrix<double, 2> x(2, 2);
  x << 1.2, 3.0,  //
      0.3, 0.5;
  const fe::Projection<double> inside = mesh.project(1, x);
  cout << "xi:\n" << inside.xi << "\npoints:\n" << inside.points << "\nfailures " << inside.failures << "\n";
  fe::ProjectionOptions<double> anywhere;
  anywhere.inside = false;  // the map of the cell extended beyond it
  cout << "anywhere:\n" << mesh.project(1, x, anywhere).xi << "\n";
}

void orientation_section() {
  cout << "\n=== orientation and transformations\n";
  fe::Mesh<double, 2> mesh = square_and_triangle();
  mesh.reverse_orientation(1);
  cout << "cell 1 reversed: nodes " << list(mesh.cell_nodes(1)) << "\n";
  cout << "orient turns " << mesh.orient() << " cell: nodes " << list(mesh.cell_nodes(1)) << "\n";
  mesh.translate(Eigen::Vector2d(-1, 0));
  mesh.scale(2.0);                                                               // about the origin
  mesh.transform(Eigen::Rotation2D<double>(EIGEN_PI / 2).toRotationMatrix());  // x <- A x + b
  cout << "node 4 now at " << mesh.nodes().col(4).transpose().array().round() << "\n";
}

void files_section() {
  cout << "\n=== files\n";
  fe::Mesh<double, 2> mesh = square_and_triangle();
  mesh.colors(0)[4] = 3;
  fe::write_mesh(mesh, "guide_mesh.msh");  // Gmsh 4.1: the colours become physical groups
  const fe::Mesh<double, 2> back = fe::read_mesh<double, 2>("guide_mesh.msh");
  cout << "read back: " << back.num_cells() << " cells, " << back.num_nodes() << " nodes, colours " << list(back.colors())
       << ", node 4: " << back.colors(0)[4] << "\n";
  const fe::Mesh<double, 2, 3> flat = fe::read_mesh<double, 2, 3>("guide_mesh.msh");  // the same cells in space
  cout << "in space: node 4 at " << flat.nodes().col(4).transpose() << "\n";
  // Data arrays, referenced without copy: one value per cell, a column per node
  const fe::Vector<double> quality = mesh.quality(fe::Quality::scaled_jacobian);
  fe::Matrix<double> velocity = fe::Matrix<double>::Zero(2, mesh.num_nodes());
  velocity.row(0).setOnes();
  fe::write_mesh(mesh, "guide_mesh.vtu", {{"quality", quality, true}, {"velocity", velocity}});
  fe::WriteOptions binary;
  binary.binary = true;
  fe::write_mesh(mesh, "guide_mesh.vtk", {}, binary);
  const fe::ElementKey q2{fe::Family::Lagrange, fe::Shape::quadrangle, 2, {}};
  cout << "quadrangle Q2: Gmsh order " << list(fe::node_permutation(q2, fe::MeshFormat::gmsh)) << ", VTK order "
       << list(fe::node_permutation(q2, fe::MeshFormat::vtk)) << "\n";
  for (const char* name : {"guide_mesh.msh", "guide_mesh.vtu", "guide_mesh.vtk"}) std::remove(name);
}

void operations_section() {
  cout << "\n=== meshes from meshes\n";
  const fe::Mesh<double, 2> mesh = square_and_triangle();
  const fe::DerivedMesh<double, 1, 2> skin = fe::boundary(mesh);
  cout << "boundary: " << skin.mesh.num_cells() << " lines; line 0 is facet " << skin.link.entity[0] << " of cell "
       << skin.link.cell[0] << ", its nodes " << list(skin.mesh.cell_nodes(0)) << ", source nodes " << list(skin.link.node)
       << "\n";
  cout << "edges as lines: " << fe::entities<1>(mesh).mesh.num_cells() << ", vertices as points: "
       << fe::entities<0>(mesh).mesh.num_cells() << "\n";
  // Points of a new cell in its source cell
  const fe::PointMatrix<double, 1> middle = fe::PointMatrix<double, 1>::Constant(1, 1, 0.5);
  cout << "middle of boundary line 0 in cell 0: " << fe::source_points(mesh, skin, 0, middle).transpose() << "\n";
  const fe::AffineMap<double, 2, 1> to_cell = fe::source_map(mesh, skin, 0);
  cout << "its map: origin " << to_cell.origin.transpose() << ", jacobian " << to_cell.jacobian.transpose() << "\n";
  const fe::DerivedMesh<double, 1, 2> edges = fe::entities<1>(mesh);
  const fe::PointMatrix<double, 1> quarter = fe::PointMatrix<double, 1>::Constant(1, 1, 0.25);
  for (const fe::CellEntity& side : mesh.entity_cells(1, 3))  // edge 3, between the cells
    cout << "edge 3 at 0.25, in cell " << side.cell << ": "
         << fe::source_points(mesh, edges, 3, quarter, side.cell).transpose() << "\n";
  const fe::DerivedMesh<double, 2, 2> square = fe::submesh_of_colors(mesh, {1});
  const fe::DerivedMesh<double, 2, 2> triangle = fe::submesh(mesh, {1});
  cout << "triangle alone: nodes from " << list(triangle.link.node) << ", cell from " << list(triangle.link.cell) << "\n";
  fe::Mesh<double, 2> above = square.mesh.clone();
  above.translate(Eigen::Vector2d(0, 1));
  const fe::DerivedMesh<double, 2, 2> both = fe::concatenate({&square.mesh, &above});
  cout << "concatenation: " << both.mesh.num_cells() << " cells, " << both.mesh.num_nodes() << " nodes, meshes "
       << list(both.link.mesh) << "\n";
  const fe::MeshIntersection<double, 1, 2> interface =
      fe::intersect(fe::boundary(square.mesh).mesh, fe::boundary(triangle.mesh).mesh);
  cout << "interface: " << interface.mesh.num_cells() << " line, cell " << interface.a.cell[0] << " of a, "
       << interface.b.cell[0] << " of b\n";
  const fe::Mesh<double, 3> slab = fe::extrude<3>(square.mesh, Eigen::Vector3d(0, 0, 1), 2);
  cout << "extrusion: " << slab.num_cells() << " hexahedra, " << slab.num_nodes() << " nodes, volume "
       << slab.measure(0) + slab.measure(1) << "\n";
}

void refinement_section() {
  cout << "\n=== refinement\n";
  const fe::Mesh<double, 2> mesh = square_and_triangle();
  const fe::Refinement<double, 2, 2> fine = fe::refine(mesh);
  cout << "uniform: " << fine.mesh.num_cells() << " cells, " << fine.mesh.num_nodes() << " nodes, parents "
       << list(fine.parent) << "\n";
  const fe::AffineMap<double, 2, 2>& child = fine.child[7];  // the middle triangle of cell 1
  cout << "cell 7 in cell 1: origin " << child.origin.transpose() << ", jacobian\n" << child.jacobian << "\n";
  const fe::Refinement<double, 2, 2> local = fe::refine(mesh, {0}, fe::Conformity::non_conforming);
  cout << "non-conforming: " << local.mesh.num_cells() << " cells, conforming " << local.mesh.conforming()
       << ", neighbours of cell 4 across its facet 1: " << local.mesh.neighbours(4, 1).size()
       << ", boundary lines " << fe::boundary(local.mesh).mesh.num_cells() << "\n";
  const fe::Refinement<double, 2, 2> bisected = fe::refine(mesh, {1}, fe::Conformity::conforming);
  int triangles = 0;
  for (fe::Index c = 0; c < bisected.mesh.num_cells(); ++c) triangles += bisected.mesh.cell_shape(c) == fe::Shape::triangle;
  cout << "conforming: " << bisected.mesh.num_cells() << " cells, " << triangles << " triangles, conforming "
       << bisected.mesh.conforming() << "\n";
  fe::Mesh<double, 2> labelled = mesh.clone();
  cout << "label_longest_edges turns " << fe::label_longest_edges(labelled) << " triangle: nodes "
       << list(labelled.cell_nodes(1)) << "\n";
  const fe::Mesh<double, 3> cube = kuhn_cube();
  const fe::Refinement<double, 3, 3> tets = fe::refine(cube, {0}, fe::Conformity::conforming);
  cout << "tetrahedra: " << tets.mesh.num_cells() << " cells from 6, " << tets.mesh.num_nodes() << " nodes\n";
  const fe::Refinement<double, 3, 3> again = fe::refine(tets.mesh, {0, 1}, fe::Conformity::conforming);
  cout << "again: " << again.mesh.num_cells() << " cells\n";
}

void together_section() {
  cout << "\n=== using the pieces together\n";
  const fe::Mesh<double, 2> mesh = square_and_triangle();
  // Mass matrix of the P1 functions of the mesh: one DOF per vertex
  fe::Matrix<double> M = fe::Matrix<double>::Zero(mesh.num_vertices(), mesh.num_vertices());
  std::vector<fe::Jacobian<double, 2, 2>> J;
  fe::Vector<double> det;
  for (fe::Index c = 0; c < mesh.num_cells(); ++c) {
    const fe::ScalarElement<double, 2>& element = mesh.cell_element(c);  // here the P1 basis is that of the geometry
    const fe::QuadratureRule<double, 2>& rule = fe::quadrature<double, 2>(mesh.cell_shape(c), 2);
    const fe::Matrix<double> phi = element.bf(rule.points());  // basis functions x points
    mesh.jacobians(c, rule, J);
    fe::determinants(J, det);
    const fe::Matrix<double> local = phi * rule.weights().cwiseProduct(det).asDiagonal() * phi.transpose();
    const fe::Span<fe::Index> dofs = mesh.cell_entities(c, 0);  // its vertices, in the order of its DOFs
    for (fe::Index i = 0; i < dofs.size(); ++i)
      for (fe::Index j = 0; j < dofs.size(); ++j) M(dofs[i], dofs[j]) += local(i, j);
  }
  cout << "sum of the mass matrix " << M.sum() << " = area " << mesh.measure(0) + mesh.measure(1) << "\n";
}

int main() {
  building_section();
  topology_section();
  colours_section();
  geometry_section();
  projection_section();
  orientation_section();
  files_section();
  operations_section();
  refinement_section();
  together_section();
  return 0;
}
