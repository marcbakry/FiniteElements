// Every snippet of the pages docs/space/, except products/, and of tutorial 1 of the guide, compiled and run; the
// printed values are those quoted in the guide, and each result is also checked, so that the ctest run fails if one
// changes. Built as the target fe_user_guide_space_examples (options FE_BUILD_EXAMPLES and FE_ENABLE_SPACE) and run by
// ctest as UserGuideSpaceExamples. When a snippet of the guide changes, change it here too.
#include <fe/fe.hpp>

#include <Eigen/SparseCholesky>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using std::cout;

namespace {

// ---------------------------------------------------------------------------------------------------------------------
// Helpers of the examples
// ---------------------------------------------------------------------------------------------------------------------

/// Throws if a result quoted in the guide is wrong, so that the ctest run fails.
void check(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error("user guide example failed: " + what);
}

/// A value that is zero up to rounding, printed as 0.
double rounded(double value) { return std::abs(value) < 1e-12 ? 0.0 : value; }
/// The entries of a vector, those that are zero up to rounding printed as 0.
template <class V>
std::string row(const V& v) {
  std::string s;
  for (Eigen::Index k = 0; k < v.size(); ++k) {
    char buffer[32];
    std::snprintf(buffer, sizeof buffer, "%g", rounded(static_cast<double>(v(k))) + 0.0);
    s += (k ? ", " : "") + std::string(buffer);
  }
  return s;
}

std::string list(fe::Span<fe::Index> values) {
  std::string s = "{";
  for (fe::Index k = 0; k < values.size(); ++k) s += (k ? ", " : "") + std::to_string(values[k]);
  return s + "}";
}
std::string list(const std::vector<fe::Index>& values) {
  return list(fe::Span<fe::Index>(values.data(), static_cast<fe::Index>(values.size())));
}

/// The name of a colour, or "no name".
std::string name_of(const std::map<int, std::string>& names, int colour) {
  const auto found = names.find(colour);
  return found == names.end() ? "no name" : found->second;
}

// ---------------------------------------------------------------------------------------------------------------------
// Tutorial 1, docs/tutorials/finite-elements/first-program.md: a first program
// ---------------------------------------------------------------------------------------------------------------------

/// The mesh file of the examples, in the text format 2.2 of Gmsh: the unit square cut into three quadrangles of
/// colour 10 ("steel") and, in its upper right quarter, two triangles of colour 11 ("copper"). The sides are lines of
/// colours 1 to 4 (bottom, right, top, left).
const char* const square_file = R"($MeshFormat
2.2 0 8
$EndMeshFormat
$PhysicalNames
6
1 1 "bottom"
1 2 "right"
1 3 "top"
1 4 "left"
2 10 "steel"
2 11 "copper"
$EndPhysicalNames
$Nodes
9
1 0 0 0
2 0.5 0 0
3 1 0 0
4 0 0.5 0
5 0.5 0.5 0
6 1 0.5 0
7 0 1 0
8 0.5 1 0
9 1 1 0
$EndNodes
$Elements
13
1 1 2 1 1 1 2
2 1 2 1 1 2 3
3 1 2 2 2 3 6
4 1 2 2 2 6 9
5 1 2 3 3 9 8
6 1 2 3 3 8 7
7 1 2 4 4 7 4
8 1 2 4 4 4 1
9 3 2 10 5 1 2 5 4
10 3 2 10 5 2 3 6 5
11 3 2 10 5 4 5 8 7
12 2 2 11 6 5 6 9
13 2 2 11 6 5 9 8
$EndElements
)";

/// Exact solution of the Poisson problem of tutorial 1, its gradient, and the source f = -laplacian(u).
double exact(double x, double y) { return std::sin(2 * x) * std::cos(y); }
Eigen::Vector2d grad_exact(double x, double y) {
  return Eigen::Vector2d(2 * std::cos(2 * x) * std::cos(y), -std::sin(2 * x) * std::sin(y));
}
double source(double x, double y) { return 5 * exact(x, y); }

/// Number of unknowns and errors of solve_poisson.
struct PoissonResult {
  fe::Index dofs;
  double l2_error;
  double h1_error;
};

/// Solves -laplacian(u) = f in the unit square with continuous Lagrange functions of degree `order`:
/// - u = exact on the sides of colours 1, 3 and 4 (bottom, top, left): Dirichlet condition;
/// - du/dn = grad(exact) . n on the side of colour 2 (right): Neumann condition.
/// Returns the number of unknowns and the L2 and H1 norms of u_h - exact. The same code works on any mesh of the
/// square: triangles, quadrangles, both, curved cells, and meshes with hanging facets
/// (docs/space/non-conforming/index.md).
/// Writes the solution to `file` (a VTU file, for ParaView) when the name is not empty.
PoissonResult solve_poisson(const fe::Mesh<double, 2>& mesh, int order, const std::string& file = "") {
  // The space: Q_order on the quadrangles, P_order on the triangles, continuous across the edges. It numbers the DOFs
  // once, here; the mesh must outlive it.
  const fe::FunctionSpace<double, 2> space(mesh, fe::Family::Lagrange, order);
  const fe::Index n = space.num_dofs();

  // One work object for every cell: reinit moves it from cell to cell, and its buffers stop growing after a few cells.
  fe::CellValues<double, 2> values(space);
  std::vector<Eigen::Triplet<double>> entries;  // (row, column, value) of the global matrix, summed at the end
  fe::Vector<double> b = fe::Vector<double>::Zero(n);
  fe::Matrix<double> K;  // local stiffness matrix
  fe::Vector<double> F;  // local load vector

  // 1. Volume terms: the integrals of grad(u) . grad(v) and of f v, cell after cell
  for (fe::Index c = 0; c < mesh.num_cells(); ++c) {
    // A rule on the shape of the cell (triangle or quadrangle), exact for the polynomials of degree 2 * order. Rules
    // live as long as the program: the space keeps the basis at their points, so the next cell of the same shape
    // reuses it.
    const fe::QuadratureRule<double, 2>& rule = fe::quadrature<double, 2>(mesh.cell_shape(c), 2 * order);
    values.reinit(c, rule);
    const auto phi = values.bf();        // phi[q]: the values of the basis functions at point q, size() x 1
    const auto grad = values.grad_bf();  // grad[q]: their gradients in physical coordinates, size() x 2
    const auto x = values.points();      // the physical points, 2 x num_points()
    const auto w = values.weights();     // rule weight times |det J| at each point
    const int m = values.size();         // number of basis functions that are not zero on the cell
    K.setZero(m, m);
    F.setZero(m);
    for (int q = 0; q < values.num_points(); ++q) {
      K.noalias() += w(q) * grad[q] * grad[q].transpose();  // w grad(phi_i) . grad(phi_j)
      F.noalias() += w(q) * source(x(0, q), x(1, q)) * phi[q].col(0);
    }
    // Row i of the cell is the global basis function values.dofs()[i]. Eigen's sparse matrices have int indices.
    const fe::Span<fe::Index> dofs = values.dofs();
    for (int i = 0; i < m; ++i) {
      b(dofs[i]) += F(i);
      for (int j = 0; j < m; ++j) entries.emplace_back(static_cast<int>(dofs[i]), static_cast<int>(dofs[j]), K(i, j));
    }
  }

  // 2. Neumann condition on the side of colour 2: the integral of h v on the boundary edges of that colour
  const std::vector<int>& edge_colors = mesh.colors(1);  // one colour per edge, numbered as in cell_entities(c, 1)
  const fe::QuadratureRule<double, 1>& line = fe::quadrature<double, 1>(fe::Shape::line, 2 * order);
  for (fe::Index c = 0; c < mesh.num_cells(); ++c) {
    const fe::Span<fe::Index> edges = mesh.cell_entities(c, 1);  // the edges of the cell, in its local order
    for (int f = 0; f < static_cast<int>(edges.size()); ++f) {
      if (mesh.neighbours(c, f).size() != 0) continue;                        // a cell across: not on the boundary
      if (edge_colors[static_cast<std::size_t>(edges[f])] != 2) continue;  // another side
      values.reinit(c, f, line);  // the points of the rule on edge f of the cell
      const auto phi = values.bf();
      const auto x = values.points();
      const auto normal = values.normals();  // unit normals, out of the cell
      const auto w = values.weights();       // rule weight times the length element of the edge
      const fe::Span<fe::Index> dofs = values.dofs();
      for (int q = 0; q < values.num_points(); ++q) {
        const double h = grad_exact(x(0, q), x(1, q)).dot(normal.col(q));  // du/dn
        for (int i = 0; i < values.size(); ++i) b(dofs[i]) += w(q) * h * phi[q](i, 0);
      }
    }
  }

  // 3. Dirichlet condition on the sides of colours 1, 3 and 4: the DOFs of these sides take the values of the
  //    interpolant of the exact solution; interpolate_boundary writes them and leaves the other entries of u alone.
  const std::vector<int> dirichlet = {1, 3, 4};
  fe::Vector<double> u = fe::Vector<double>::Zero(n);
  fe::interpolate_boundary(
      space,
      [](fe::PointsIn<double, 2> p, fe::MatrixOut<double> g) {  // p: 2 x m physical points, g: 1 x m values
        for (Eigen::Index k = 0; k < p.cols(); ++k) g(0, k) = exact(p(0, k), p(1, k));
      },
      u, dirichlet);
  const std::vector<fe::Index> fixed = space.boundary_dofs(dirichlet);

  // 4. The linear system: move the known values to the right-hand side, keep the equations of the free DOFs, and put
  //    the identity on the fixed ones.
  Eigen::SparseMatrix<double> A(n, n);
  A.setFromTriplets(entries.begin(), entries.end());  // the entries of the same (row, column) are summed
  b -= A * u;
  std::vector<char> is_fixed(static_cast<std::size_t>(n), 0);
  for (const fe::Index j : fixed) is_fixed[static_cast<std::size_t>(j)] = 1;
  A.prune([&is_fixed](Eigen::Index i, Eigen::Index j, double) {
    return !is_fixed[static_cast<std::size_t>(i)] && !is_fixed[static_cast<std::size_t>(j)];
  });
  for (const fe::Index j : fixed) {
    A.coeffRef(j, j) = 1;
    b(j) = 0;
  }
  const Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver(A);
  check(solver.info() == Eigen::Success, "the Poisson matrix is positive definite");
  u += solver.solve(b);  // zero on the fixed DOFs, which keep their values

  // 5. The errors, with a rule of higher degree: the integrals of e^2 and of |grad(e)|^2 for e = u_h - exact
  double e2 = 0, grad_e2 = 0;
  fe::Vector<double> local;
  for (fe::Index c = 0; c < mesh.num_cells(); ++c) {
    values.reinit(c, fe::quadrature<double, 2>(mesh.cell_shape(c), 2 * order + 2));
    const fe::Span<fe::Index> dofs = values.dofs();
    local.resize(values.size());
    for (int i = 0; i < values.size(); ++i) local(i) = u(dofs[i]);  // the coefficients of u_h on the cell
    // u_h at every point at once: bf().matrix() is size() x num_points() for a scalar space
    const fe::Vector<double> uh = values.bf().matrix().transpose() * local;
    const auto grad = values.grad_bf();  // grad[q]: size() x 2, so grad[q]^T local is the gradient of u_h at point q
    const auto x = values.points();
    const auto w = values.weights();
    for (int q = 0; q < values.num_points(); ++q) {
      const double e = uh(q) - exact(x(0, q), x(1, q));
      const Eigen::Vector2d grad_e = grad[q].transpose() * local - grad_exact(x(0, q), x(1, q));
      e2 += w(q) * e * e;
      grad_e2 += w(q) * grad_e.squaredNorm();
    }
  }

  // 6. The solution in a file: its values at the nodes of the mesh, in the array "u" of the file
  if (!file.empty()) {
    const fe::Matrix<double> at_nodes = fe::node_values(space, u);  // 1 x mesh.num_nodes()
    fe::write_mesh(mesh, file, {{"u", at_nodes}});                  // the array is referenced, not copied
  }
  return {n, std::sqrt(e2), std::sqrt(e2 + grad_e2)};  // ||e||_L2 and ||e||_H1
}

/// Writes the mesh file and reads it.
fe::Mesh<double, 2> read_square() {
  {
    std::ofstream file("guide_square.msh");
    file << square_file;
  }  // the file is closed here
  return fe::read_mesh<double, 2>("guide_square.msh");
}

void first_program_section() {
  cout << "\n=== 26. a first program\n";
  // The mesh: 3 quadrangles and 2 triangles, with colours on the cells and on the sides
  const fe::Mesh<double, 2> mesh = fe::read_mesh<double, 2>("guide_square.msh");
  int triangles = 0;
  for (fe::Index c = 0; c < mesh.num_cells(); ++c) triangles += mesh.cell_shape(c) == fe::Shape::triangle;
  cout << mesh.num_cells() << " cells (" << triangles << " triangles), " << mesh.num_nodes() << " nodes\n";
  check(mesh.num_cells() == 5 && triangles == 2, "the mesh file");
  cout << "cell colours:";
  for (const int colour : mesh.colors()) cout << " " << colour;
  cout << "\nnames of the edge colours:";
  for (const auto& [colour, name] : mesh.color_names(1)) cout << " " << colour << " = " << name;
  cout << "\n";

  // Uniform refinement keeps the colours (the children of a cell or of an edge take its colour); the error of P2
  // falls by about 8 at each level in the L2 norm, and by about 4 in the H1 norm. The solution of each level goes to
  // its own file.
  fe::Mesh<double, 2> fine = fe::refine(mesh).mesh;
  PoissonResult previous{};
  for (int level = 1; level <= 3; ++level) {
    fine = fe::refine(fine).mesh;
    const std::string file = "guide_poisson_" + std::to_string(level) + ".vtu";
    const PoissonResult result = solve_poisson(fine, 2, file);
    cout << "level " << level << ": " << fine.num_cells() << " cells, " << result.dofs << " unknowns, L2 error "
         << result.l2_error;
    if (level > 1) cout << " (ratio " << previous.l2_error / result.l2_error << ")";
    cout << ", H1 error " << result.h1_error;
    if (level > 1) cout << " (ratio " << previous.h1_error / result.h1_error << ")";
    cout << ", written to " << file << "\n";
    check(result.l2_error < 1e-3 && (level == 1 || previous.l2_error / result.l2_error > 7), "the Poisson L2 errors");
    check(result.h1_error < 1e-2 && (level == 1 || previous.h1_error / result.h1_error > 3.5),
          "the Poisson H1 errors");
    // The file holds the mesh of the level, read back with the same cells and nodes.
    const fe::Mesh<double, 2> back = fe::read_mesh<double, 2>(file);
    check(back.num_cells() == fine.num_cells() && back.num_nodes() == fine.num_nodes(), "the solution file");
    previous = result;
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// docs/space/creating.md: creating a space
// ---------------------------------------------------------------------------------------------------------------------

void spaces_section(const fe::Mesh<double, 2>& mesh) {
  cout << "\n=== 27. creating a space\n";
  // One space per family: the mesh is shared, never copied
  const fe::FunctionSpace<double, 2> p2(mesh, fe::Family::Lagrange, 2);      // H1: Q2 and P2
  const fe::FunctionSpace<double, 2> s2(mesh, fe::Family::Serendipity, 2);   // H1: 8 nodes on the quadrangles
  const fe::FunctionSpace<double, 2> dg1(mesh, fe::Family::DG, 1);           // L2: discontinuous Q1 and P1
  const fe::FunctionSpace<double, 2> rt0(mesh, fe::Family::RT, 0);           // H(div): one flux per edge
  const fe::FunctionSpace<double, 2> n1(mesh, fe::Family::N1, 0);            // H(curl): one circulation per edge
  const fe::FunctionSpace<double, 2> bdm1(mesh, fe::Family::BDM, 1);         // H(div): two fluxes per edge
  const fe::FunctionSpace p3(mesh, fe::Family::Lagrange, 3);                 // the types deduced from the mesh
  cout << "DOFs: P2 " << p2.num_dofs() << ", serendipity 2 " << s2.num_dofs() << ", DG1 " << dg1.num_dofs() << ", RT0 "
       << rt0.num_dofs() << ", N1 0 " << n1.num_dofs() << ", BDM1 " << bdm1.num_dofs() << ", P3 " << p3.num_dofs()
       << "\n";
  check(p2.num_dofs() == 25 && rt0.num_dofs() == 13 && n1.num_dofs() == 13 && dg1.num_dofs() == 18, "the counts");

  // What a space is
  cout << "P2: " << p2.mesh().num_cells() << " cells, order " << p2.orders()[0] << ", value size " << p2.value_size()
       << ", identity map " << (p2.map_type() == fe::MapType::identity) << "\n";
  cout << "RT0: value size " << rt0.value_size() << ", contravariant Piola map "
       << (rt0.map_type() == fe::MapType::contravariant_piola) << ", family RT " << (rt0.family() == fe::Family::RT)
       << "\n";
  cout << "element of cell 0: " << p2.element(0).size() << " functions; of cell 3: " << p2.element(3).size() << "\n";
  check(p2.element(0).size() == 9 && p2.element(3).size() == 6, "the elements of the cells");
  check(!p2.options().broken && mesh.color_names(2).at(10) == "steel", "the options and the names");

  // Options: Gauss-Lobatto points on the quadrangles. The triangles keep their equispaced points, so the edges they
  // share with quadrangles disagree: fixed mode refuses the mesh, conversion mode accepts it.
  fe::SpaceOptions lobatto;
  lobatto.element.nodes = fe::NodeFamily::gauss_lobatto;
  try {
    const fe::FunctionSpace<double, 2> refused(mesh, fe::Family::Lagrange, 4, lobatto);
    check(false, "the points of the shared edges disagree");
  } catch (const std::invalid_argument& error) {
    cout << "fixed mode: " << error.what() << "\n";
  }
  lobatto.conversion = fe::NodeFamily::gauss_lobatto;  // the shared edges carry Gauss-Lobatto points
  const fe::FunctionSpace<double, 2> p4(mesh, fe::Family::Lagrange, 4, lobatto);
  cout << "conversion mode: P4 with " << p4.num_dofs() << " DOFs\n";

  // Broken: every DOF belongs to its cell
  fe::SpaceOptions broken;
  broken.broken = true;
  const fe::FunctionSpace<double, 2> p2_broken(mesh, fe::Family::Lagrange, 2, broken);
  cout << "broken P2: " << p2_broken.num_dofs() << " DOFs (3 x 9 + 2 x 6)\n";
  check(p2_broken.num_dofs() == 39, "the broken space");

  // l2_piola: u = u_ref / det J, the divergences of an H(div) space (docs/space/operations/index.md)
  fe::SpaceOptions piola;
  piola.l2_piola = true;
  const fe::FunctionSpace<double, 2> dg0(mesh, fe::Family::DG, 0, piola);
  cout << "DG0 with l2_piola: map l2_piola " << (dg0.map_type() == fe::MapType::l2_piola) << "\n";

  // Total degree instead of tensor products for DG on quadrangles: P1 (3 functions) instead of Q1 (4)
  fe::SpaceOptions total;
  total.element.space = fe::PolynomialSpace::total_degree;
  const fe::FunctionSpace<double, 2> dg1_total(mesh, fe::Family::DG, 1, total);
  cout << "DG1 total degree: " << dg1_total.num_dofs() << " DOFs (5 x 3)\n";

  // Anisotropic orders (quadrangles and hexahedra only): order 2 along the first direction of each cell, 3 along the
  // second. The 3 steel quadrangles have the same axes, so their shared edges agree.
  const fe::DerivedMesh<double, 2, 2> steel = fe::submesh_of_colors(mesh, {10});
  const fe::FunctionSpace<double, 2> q23(steel.mesh, fe::Family::Lagrange, {2, 3});
  cout << "Q(2,3) on the steel part: " << q23.num_dofs() << " DOFs, element of " << q23.element(0).size()
       << " functions\n";
  check(q23.element(0).size() == 12, "the anisotropic element");
}

// ---------------------------------------------------------------------------------------------------------------------
// docs/space/numbering.md: numbering
// ---------------------------------------------------------------------------------------------------------------------

void numbering_section(const fe::Mesh<double, 2>& mesh) {
  cout << "\n=== 28. numbering\n";
  const fe::FunctionSpace<double, 2> p2(mesh, fe::Family::Lagrange, 2);
  cout << "P2: " << p2.num_dofs() << " DOFs = " << mesh.num_entities(0) << " vertices + " << mesh.num_entities(1)
       << " edges + 3 quadrangle interiors\n";

  // The DOFs of a cell, in the order of the functions of its element: 4 vertices, 4 edges, the interior
  const fe::Span<fe::Index> dofs = p2.cell_dofs(0);
  cout << "cell_dofs(0) = " << list(dofs) << "\n";

  // The DOFs owned by each entity of cell 0
  const fe::Span<fe::Index> vertices = mesh.cell_entities(0, 0);
  const fe::Span<fe::Index> edges = mesh.cell_entities(0, 1);
  for (int v = 0; v < static_cast<int>(vertices.size()); ++v) {
    const fe::DofRange range = p2.entity_dofs(0, vertices[v]);  // DOFs range.first to range.first + range.size - 1
    cout << "vertex " << vertices[v] << ": DOF " << range.first << " (" << range.size << ")\n";
  }
  for (int e = 0; e < static_cast<int>(edges.size()); ++e) {
    const fe::DofRange range = p2.entity_dofs(1, edges[e]);
    cout << "edge " << edges[e] << ": DOF " << range.first << " (" << range.size << ")\n";
  }
  const fe::DofRange inside = p2.entity_dofs(2, 0), none = p2.entity_dofs(2, 3);
  cout << "interior of cell 0: DOF " << inside.first << " (" << inside.size << "); of triangle 3: " << none.size
       << " DOF\n";
  check(inside.size == 1 && none.size == 0, "the interior DOFs");

  // Where the DOFs are
  const fe::PointMatrix<double, 2> where = p2.dof_points();  // 2 x num_dofs()
  cout << "DOF " << dofs[8] << " is at (" << where(0, dofs[8]) << ", " << where(1, dofs[8]) << ")\n";

  // The DOFs of the boundary, of one side, of two sides
  cout << "boundary: " << p2.boundary_dofs().size() << " DOFs; right side: " << list(p2.boundary_dofs({2}))
       << "; bottom and left: " << p2.boundary_dofs({1, 4}).size() << " DOFs\n";
  check(p2.boundary_dofs().size() == 16 && p2.boundary_dofs({2}).size() == 5, "the boundary DOFs");
  for (const fe::Index j : p2.boundary_dofs({2})) check(std::abs(where(0, j) - 1) < 1e-14, "right side at x = 1");

  // A broken space numbers its DOFs cell after cell, and the entities below the cells own none
  fe::SpaceOptions broken;
  broken.broken = true;
  const fe::FunctionSpace<double, 2> p2_broken(mesh, fe::Family::Lagrange, 2, broken);
  cout << "broken: cell_dofs(1) = " << list(p2_broken.cell_dofs(1)) << ", entity_dofs(1, 0).size = "
       << p2_broken.entity_dofs(1, 0).size << "\n";
}

// ---------------------------------------------------------------------------------------------------------------------
// The volume of docs/space/cell-values/, facets/ and non-conforming/
// ---------------------------------------------------------------------------------------------------------------------

/// The L-shaped volume: the three steel quadrangles of the square, extruded along z in two layers of 0.5 (6
/// hexahedra). The sides keep the colours of the edges they come from (1 to 4); the faces at z = 0 and z = 1, and the
/// faces along the triangles that were left out, have no colour: they get the colours 5, 6 and 7 here.
fe::Mesh<double, 3> l_shaped_volume(const fe::Mesh<double, 2>& square) {
  const fe::DerivedMesh<double, 2, 2> steel = fe::submesh_of_colors(square, {10});        // the 3 quadrangles
  fe::Mesh<double, 3> volume = fe::extrude<3>(steel.mesh, Eigen::Vector3d(0, 0, 1), 2);  // 6 hexahedra
  for (fe::Index c = 0; c < volume.num_cells(); ++c) {
    const fe::ReferenceElement<double, 3>& reference = fe::reference_element<double, 3>(volume.cell_shape(c));
    const fe::Span<fe::Index> faces = volume.cell_entities(c, 2);
    for (int f = 0; f < static_cast<int>(faces.size()); ++f) {
      if (volume.neighbours(c, f).size() != 0) continue;            // an interior face
      if (volume.colors(2)[faces[f]] != fe::no_color) continue;  // a side, already coloured
      // The centre of the face: the centroid of its reference element, placed on face f of the reference cell, then
      // mapped by the cell
      const fe::AffineMap<double, 3, 2>& on_cell = reference.entity_map<2>(f);
      const fe::ReferenceElement<double, 2>& face = fe::reference_element<double, 2>(reference.entity_shape(2, f));
      const Eigen::Vector3d xi = on_cell.origin + on_cell.jacobian * face.centroid();
      const double z = volume.map(c, xi)(2, 0);
      volume.colors(2)[faces[f]] = z < 1e-12 ? 5 : z > 1 - 1e-12 ? 6 : 7;
    }
  }
  volume.color_names(2)[5] = "floor";
  volume.color_names(2)[6] = "ceiling";
  volume.color_names(2)[7] = "interface";
  return volume;
}

// ---------------------------------------------------------------------------------------------------------------------
// docs/space/cell-values/index.md: values on cells
// ---------------------------------------------------------------------------------------------------------------------

void cell_values_section(const fe::Mesh<double, 2>& mesh, const fe::Mesh<double, 3>& volume) {
  cout << "\n=== 29. values on cells\n";
  const fe::FunctionSpace<double, 2> p2(mesh, fe::Family::Lagrange, 2);
  fe::CellValues<double, 2> values(p2);  // keeps the address of p2: p2 must outlive it

  // The points of a rule on cell 0, the quadrangle [0, 0.5] x [0, 0.5]
  const fe::QuadratureRule<double, 2>& rule = fe::quadrature<double, 2>(mesh.cell_shape(0), 4);
  values.reinit(0, rule);
  cout << "cell " << values.cell() << ": " << values.size() << " functions, " << values.num_points()
       << " points, dofs " << list(values.dofs()) << "\n";
  cout << "first point (" << values.points()(0, 0) << ", " << values.points()(1, 0) << "), sum of the weights "
       << values.weights().sum() << ", J = [" << row(values.jacobians()[0].row(0)) << "; "
       << row(values.jacobians()[0].row(1)) << "]\n";
  check(std::abs(values.weights().sum() - 0.25) < 1e-14, "the area of cell 0");

  // The values, point by point: phi[q] has one row per function and one column (a scalar family)
  const fe::PointValues<double, Eigen::Dynamic> phi = values.bf();
  cout << "bf(): " << phi.size() << " points, " << phi.cols() << " column, phi[0] is " << phi[0].rows() << " x "
       << phi[0].cols() << "\n";
  double worst = 0;
  for (const auto p : phi) worst = std::max(worst, std::abs(p.sum() - 1));  // range-for over the points
  cout << "the functions sum to 1 at every point: " << (worst < 1e-14) << "\n";
  check(worst < 1e-14, "partition of unity");

  // A local mass matrix, point by point, then with every point at once
  const auto w = values.weights();
  fe::Matrix<double> mass = fe::Matrix<double>::Zero(values.size(), values.size());
  for (int q = 0; q < values.num_points(); ++q) mass.noalias() += w(q) * phi[q] * phi[q].transpose();
  const fe::MatrixView<double> B = phi.matrix();  // size() x num_points()
  const fe::Matrix<double> fast = B * w.asDiagonal() * B.transpose();
  cout << "mass: sum " << mass.sum() << ", same matrix " << ((mass - fast).norm() < 1e-14) << "\n";
  check(std::abs(mass.sum() - 0.25) < 1e-14 && (mass - fast).norm() < 1e-14, "the local mass matrices");

  // A local stiffness matrix with every point at once: grad_bf().matrix() is size() x (2 num_points()), point q in
  // columns 2q and 2q + 1, so each weight is repeated twice
  const auto grad = values.grad_bf();
  fe::Matrix<double> stiffness = fe::Matrix<double>::Zero(values.size(), values.size());
  for (int q = 0; q < values.num_points(); ++q) stiffness.noalias() += w(q) * grad[q] * grad[q].transpose();
  const fe::Vector<double> w2 = w.transpose().replicate(2, 1).reshaped();  // w0, w0, w1, w1, ...
  const fe::MatrixView<double> G = grad.matrix();
  const fe::Matrix<double> fast_stiffness = G * w2.asDiagonal() * G.transpose();
  cout << "stiffness: same matrix " << ((stiffness - fast_stiffness).norm() < 1e-13) << ", rows sum to "
       << rounded(stiffness.rowwise().sum().cwiseAbs().maxCoeff()) << "\n";
  check((stiffness - fast_stiffness).norm() < 1e-13, "the local stiffness matrices");

  // Second derivatives of a discrete function: u = x^2 + y^2 is in P2, its laplacian is 4
  const fe::Vector<double> u = fe::interpolate(p2, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> f) {
    f.row(0) = x.colwise().squaredNorm();
  });
  fe::Vector<double> local(values.size());
  for (int i = 0; i < values.size(); ++i) local(i) = u(values.dofs()[i]);
  const fe::Vector<double> laplacian = values.laplacian_bf().matrix().transpose() * local;  // one value per point
  const fe::Matrix<double> hessian = values.hessian_bf()[0].transpose() * local;           // 4 x 1: the Hessian
  cout << "laplacian " << laplacian.minCoeff() << " to " << laplacian.maxCoeff() << ", Hessian at point 0 ("
       << row(hessian.col(0)) << ")\n";
  check((laplacian.array() - 4).abs().maxCoeff() < 1e-12, "the laplacian");

  // The value of u at a physical point: the cell that holds it, its reference point (projection), then the basis there
  fe::PointMatrix<double, 2> target(2, 1);
  target << 0.8, 0.9;
  for (fe::Index c = 0; c < mesh.num_cells(); ++c) {
    const fe::Projection<double> found = mesh.project(c, target);  // the closest point of the cell
    if ((found.points - target).norm() > 1e-12) continue;           // the point is not in this cell
    values.reinit(c, found.xi);                                     // arbitrary reference points: Dim x n
    local.resize(values.size());
    for (int i = 0; i < values.size(); ++i) local(i) = u(values.dofs()[i]);
    const double value = values.bf()[0].col(0).dot(local);
    cout << "u(0.8, 0.9) = " << value << " in cell " << c << " (exact 1.45)\n";
    check(std::abs(value - 1.45) < 1e-13, "the point value");
    break;
  }

  // Vector families: the values have 2 columns. v = (x^2, x y) is in RT1, its divergence is 3x.
  const fe::FunctionSpace<double, 2> rt1(mesh, fe::Family::RT, 1);
  const fe::Vector<double> v = fe::interpolate(rt1, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> f) {
    f.row(0) = x.row(0).cwiseProduct(x.row(0));
    f.row(1) = x.row(0).cwiseProduct(x.row(1));
  });
  fe::CellValues<double, 2> flux(rt1);
  flux.reinit(3, fe::quadrature<double, 2>(mesh.cell_shape(3), 2));  // cell 3: a triangle
  local.resize(flux.size());
  for (int i = 0; i < flux.size(); ++i) local(i) = v(flux.dofs()[i]);
  const Eigen::Vector2d at0 = flux.bf()[0].transpose() * local;  // bf()[q]: size() x 2
  const double div0 = flux.div_bf()[0].col(0).dot(local);        // div_bf()[q]: size() x 1
  const double x0 = flux.points()(0, 0), y0 = flux.points()(1, 0);
  cout << "RT1 on triangle 3: v = (" << row(at0) << ") at (" << x0 << ", " << y0 << "), div v = " << div0
       << " = 3x\n";
  check((at0 - Eigen::Vector2d(x0 * x0, x0 * y0)).norm() < 1e-13 && std::abs(div0 - 3 * x0) < 1e-12, "RT1 values");

  // H(curl): w = (-y, x) is in N1 0, its curl is 2
  const fe::FunctionSpace<double, 2> n1(mesh, fe::Family::N1, 0);
  const fe::Vector<double> rotation = fe::interpolate(n1, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> f) {
    f.row(0) = -x.row(1);
    f.row(1) = x.row(0);
  });
  fe::CellValues<double, 2> circulation(n1);
  circulation.reinit(0, rule);
  local.resize(circulation.size());
  for (int i = 0; i < circulation.size(); ++i) local(i) = rotation(circulation.dofs()[i]);
  const fe::Vector<double> curl = circulation.curl_bf().matrix().transpose() * local;
  cout << "N1 0: curl of (-y, x) = " << curl.minCoeff() << " to " << curl.maxCoeff() << "\n";
  check((curl.array() - 2).abs().maxCoeff() < 1e-12, "the curl");

  // Surfaces: the closed boundary of the L-shaped volume, a mesh of quadrangles in space. After a cell reinit,
  // normals() gives the normals of the surface, and curlS_bf() the surface curls grad(phi) x n.
  const fe::DerivedMesh<double, 2, 3> skin = fe::boundary(volume);
  const fe::FunctionSpace<double, 2, 3> surface_p1(skin.mesh, fe::Family::Lagrange, 1);
  fe::CellValues<double, 2, 3> on_surface(surface_p1);
  const fe::Vector<double> s = fe::interpolate(surface_p1, [](fe::PointsIn<double, 3> x, fe::MatrixOut<double> f) {
    f.row(0) = x.row(0).cwiseProduct(x.row(1)) + x.row(2);
  });
  Eigen::Vector3d integral = Eigen::Vector3d::Zero();  // the integral of curlS(s) over the closed surface: zero
  double area = 0;
  for (fe::Index c = 0; c < skin.mesh.num_cells(); ++c) {
    on_surface.reinit(c, fe::quadrature<double, 2>(skin.mesh.cell_shape(c), 2));
    local.resize(on_surface.size());
    for (int i = 0; i < on_surface.size(); ++i) local(i) = s(on_surface.dofs()[i]);
    const auto curls = on_surface.curlS_bf();  // curls[q]: size() x 3
    for (int q = 0; q < on_surface.num_points(); ++q) integral += on_surface.weights()(q) * curls[q].transpose() * local;
    area += on_surface.weights().sum();
  }
  on_surface.reinit(0, fe::quadrature<double, 2>(skin.mesh.cell_shape(0), 2));
  cout << "surface: " << skin.mesh.num_cells() << " quadrangles, area " << area << ", normal of cell 0 ("
       << row(on_surface.normals().col(0)) << "), integral of curlS " << rounded(integral.norm()) << "\n";
  check(std::abs(area - 5.5) < 1e-12 && integral.norm() < 1e-12, "the surface");
}

// ---------------------------------------------------------------------------------------------------------------------
// docs/space/facets/index.md: facets and edges of a cell
// ---------------------------------------------------------------------------------------------------------------------

/// True if an edge of a volume mesh lies on the boundary: one of the cells around it has a boundary face that
/// contains it.
bool edge_on_boundary(const fe::Mesh<double, 3>& mesh, fe::Index edge) {
  const fe::Span<fe::Index> ends = mesh.entity_vertices(1, edge);  // node numbers of its two vertices
  for (const fe::CellEntity& around : mesh.entity_cells(1, edge)) {
    const fe::Span<fe::Index> faces = mesh.cell_entities(around.cell, 2);
    for (int f = 0; f < static_cast<int>(faces.size()); ++f) {
      if (mesh.neighbours(around.cell, f).size() != 0) continue;  // an interior face
      const fe::Span<fe::Index> corners = mesh.entity_vertices(2, faces[f]);
      int found = 0;
      for (const fe::Index corner : corners) found += corner == ends[0] || corner == ends[1];
      if (found == 2) return true;
    }
  }
  return false;
}

void facets_section(const fe::Mesh<double, 2>& mesh, const fe::Mesh<double, 3>& volume) {
  cout << "\n=== 30. facets and edges of a cell\n";
  const fe::FunctionSpace<double, 2> p2(mesh, fe::Family::Lagrange, 2);
  fe::CellValues<double, 2> values(p2);
  const std::vector<int>& edge_colors = mesh.colors(1);             // one colour per edge of the mesh
  const std::map<int, std::string>& names = mesh.color_names(1);    // the names of the edge colours
  const fe::QuadratureRule<double, 1>& line = fe::quadrature<double, 1>(fe::Shape::line, 4);

  // The colour of a cell as a material coefficient: k = 1 in steel (colour 10), 2 in copper (colour 11)
  double integral_k = 0;
  for (fe::Index cell = 0; cell < mesh.num_cells(); ++cell) {
    const double k = mesh.colors()[static_cast<std::size_t>(cell)] == 11 ? 2.0 : 1.0;
    values.reinit(cell, fe::quadrature<double, 2>(mesh.cell_shape(cell), 1));
    integral_k += k * values.weights().sum();
  }
  cout << "integral of k: " << integral_k << "\n";
  check(std::abs(integral_k - 1.25) < 1e-14, "the material coefficient");

  // The edges of cell 1, one by one
  const fe::Index c = 1;
  const fe::Span<fe::Index> edges = mesh.cell_entities(c, 1);  // global numbers of its edges, in local order
  for (int f = 0; f < static_cast<int>(edges.size()); ++f) {
    const fe::Span<fe::CellEntity> across = mesh.neighbours(c, f);  // the cells on the other side
    const int colour = edge_colors[static_cast<std::size_t>(edges[f])];
    values.reinit(c, f, line);  // the points of the rule on edge f
    const bool on_boundary = across.size() == 0;
    const double length = values.weights().sum();
    const auto normal = values.normals().col(0);  // the outward normal at the first point
    cout << "edge " << f << " (number " << edges[f] << "): ";
    if (on_boundary)
      cout << "boundary, colour " << colour << " (" << name_of(names, colour) << ")";
    else
      cout << "interior, cell " << across[0].cell << " across (its edge " << across[0].entity << ")";
    cout << ", length " << length << ", outward normal (" << row(normal) << ")\n";
  }

  // Arbitrary points of a facet: here the middle of edge 0 of cell 1, eta = 0.5 in the reference coordinate of the
  // edge (reinit_across(c, f, eta) takes the same points)
  values.reinit(1, 0, fe::PointMatrix<double, 1>::Constant(1, 1, 0.5));
  cout << "middle of edge 0 of cell 1: (" << row(values.points().col(0)) << ")\n";
  check((values.points().col(0) - Eigen::Vector2d(0.75, 0)).norm() < 1e-15, "the middle of an edge");

  // The length of each coloured side, and the flux of v = (x^2, y) out of the square: the integral of div v = 2x + 1
  std::map<int, double> lengths;
  double flux = 0;
  for (fe::Index cell = 0; cell < mesh.num_cells(); ++cell) {
    const fe::Span<fe::Index> sides = mesh.cell_entities(cell, 1);
    for (int f = 0; f < static_cast<int>(sides.size()); ++f) {
      if (mesh.neighbours(cell, f).size() != 0) continue;  // only the boundary
      values.reinit(cell, f, line);
      const auto x = values.points();
      const auto n = values.normals();
      const auto w = values.weights();
      lengths[edge_colors[static_cast<std::size_t>(sides[f])]] += w.sum();
      for (int q = 0; q < values.num_points(); ++q) flux += w(q) * (x(0, q) * x(0, q) * n(0, q) + x(1, q) * n(1, q));
    }
  }
  cout << "lengths:";
  for (const auto& [colour, length] : lengths) cout << " " << name_of(names, colour) << " " << length;
  cout << "; flux of (x^2, y): " << flux << "\n";
  check(lengths.size() == 4 && std::abs(lengths[2] - 1) < 1e-14 && std::abs(flux - 2) < 1e-13, "the sides");

  // In 3D: the faces of every hexahedron of the L-shaped volume. The shape of face f comes from the reference element.
  const fe::FunctionSpace<double, 3> q1(volume, fe::Family::Lagrange, 1);
  fe::CellValues<double, 3> values3(q1);
  const std::vector<int>& face_colors = volume.colors(2);
  const std::map<int, std::string>& face_names = volume.color_names(2);
  std::map<int, double> areas;
  double volume_flux = 0;  // flux of (x, y, z): 3 times the volume
  for (fe::Index cell = 0; cell < volume.num_cells(); ++cell) {
    const fe::ReferenceElement<double, 3>& reference = fe::reference_element<double, 3>(volume.cell_shape(cell));
    const fe::Span<fe::Index> faces = volume.cell_entities(cell, 2);
    for (int f = 0; f < reference.num_entities(2); ++f) {
      if (volume.neighbours(cell, f).size() != 0) continue;  // an interior face
      const fe::QuadratureRule<double, 2>& rule = fe::quadrature<double, 2>(reference.entity_shape(2, f), 2);
      values3.reinit(cell, f, rule);
      const auto x = values3.points();
      const auto n = values3.normals();
      const auto w = values3.weights();  // rule weight times the area element of the face
      areas[face_colors[static_cast<std::size_t>(faces[f])]] += w.sum();
      for (int q = 0; q < values3.num_points(); ++q) volume_flux += w(q) * x.col(q).dot(n.col(q));
    }
  }
  cout << "areas:";
  for (const auto& [colour, area] : areas) cout << " " << name_of(face_names, colour) << " " << area;
  cout << "; flux of (x, y, z): " << volume_flux << "\n";
  check(areas.size() == 7 && std::abs(areas[5] - 0.75) < 1e-14 && std::abs(volume_flux - 2.25) < 1e-13, "the faces");

  // The edges of a hexahedron: 12, of which some are on the boundary. Integrating along an edge uses arbitrary points:
  // those of a line rule placed on the edge of the reference cell; the length element is |J t|, t the tangent there.
  const fe::Span<fe::Index> cell_edges = volume.cell_entities(0, 1);
  const fe::ReferenceElement<double, 3>& hexahedron = fe::reference_element<double, 3>(volume.cell_shape(0));
  int boundary_edges = 0;
  double total_length = 0;
  for (int e = 0; e < static_cast<int>(cell_edges.size()); ++e) {
    boundary_edges += edge_on_boundary(volume, cell_edges[e]);
    const fe::AffineMap<double, 3, 1>& edge = hexahedron.entity_map<1>(e);  // xi = origin + jacobian * s
    const fe::PointMatrix<double, 3> xi = (edge.jacobian * line.points()).colwise() + edge.origin;
    values3.reinit(0, xi);
    for (int q = 0; q < values3.num_points(); ++q)
      total_length += line.weights()(q) * (values3.jacobians()[static_cast<std::size_t>(q)] * edge.jacobian).norm();
  }
  cout << "hexahedron 0: " << cell_edges.size() << " edges, " << boundary_edges << " on the boundary, colour of edge 0 "
       << volume.colors(1)[static_cast<std::size_t>(cell_edges[0])] << ", total length " << total_length << "\n";
  check(boundary_edges == 10 && std::abs(total_length - 6) < 1e-14, "the edges of a hexahedron");

  // Interior facets: the cells on both sides at the same points. Here the matrix of the jumps of discontinuous P1, the
  // integral of [u] [v] over the interior edges, [u] = u on this side - u across: each interior edge once. DG_points
  // has nodal DOFs, so a vector of ones is the constant 1 (DG has an orthonormal basis, whose DOFs are not values).
  const fe::FunctionSpace<double, 2> dg1(mesh, fe::Family::DG_points, 1);
  fe::CellValues<double, 2> here(dg1), there(dg1);
  std::vector<Eigen::Triplet<double>> entries;
  std::vector<fe::Index> both;  // the DOFs of the two cells
  fe::Vector<double> jump;      // the jumps of their functions at one point
  int interior = 0;
  for (fe::Index cell = 0; cell < mesh.num_cells(); ++cell) {
    const fe::Span<fe::Index> sides = mesh.cell_entities(cell, 1);
    for (int f = 0; f < static_cast<int>(sides.size()); ++f) {
      const fe::Span<fe::CellEntity> across = mesh.neighbours(cell, f);
      if (across.size() != 1) continue;  // boundary (no cell), or the coarse side of a hanging edge (several)
      const fe::CellEntity other = across[0];
      const bool hanging = sides[f] != mesh.cell_entities(other.cell, 1)[other.entity];
      if (!hanging && other.cell < cell) continue;  // a conforming edge: from the cell of smaller number only
      ++interior;
      here.reinit(cell, f, line);
      there.reinit_across(cell, f, line);  // the cell across, at the same physical points, in the same order
      both.assign(here.dofs().begin(), here.dofs().end());
      both.insert(both.end(), there.dofs().begin(), there.dofs().end());
      jump.resize(here.size() + there.size());
      for (int q = 0; q < here.num_points(); ++q) {
        jump << here.bf()[q].col(0), -there.bf()[q].col(0);
        const fe::Matrix<double> local = here.weights()(q) * jump * jump.transpose();
        for (std::size_t i = 0; i < both.size(); ++i)
          for (std::size_t j = 0; j < both.size(); ++j)
            entries.emplace_back(static_cast<int>(both[i]), static_cast<int>(both[j]),
                                 local(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)));
      }
    }
  }
  Eigen::SparseMatrix<double> J(dg1.num_dofs(), dg1.num_dofs());
  J.setFromTriplets(entries.begin(), entries.end());
  const fe::Vector<double> ones = fe::Vector<double>::Ones(dg1.num_dofs());
  const fe::Vector<double> plane = fe::interpolate(dg1, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> f) {
    f.row(0) = x.row(0) + 2 * x.row(1);  // continuous: no jump
  });
  fe::Vector<double> by_cell(dg1.num_dofs());  // the colour of each cell: a jump of 1 along the steel-copper interface
  for (fe::Index cell = 0; cell < mesh.num_cells(); ++cell)
    for (const fe::Index j : dg1.cell_dofs(cell)) by_cell(j) = mesh.colors()[static_cast<std::size_t>(cell)] == 11;
  cout << interior << " interior edges; jumps of 1: " << rounded((J * ones).norm()) << ", of x + 2y: "
       << rounded(plane.dot(J * plane)) << ", of the copper indicator: " << by_cell.dot(J * by_cell) << "\n";
  check(interior == 5 && (J * ones).norm() < 1e-13 && std::abs(by_cell.dot(J * by_cell) - 1) < 1e-13, "the jumps");
}

// ---------------------------------------------------------------------------------------------------------------------
// docs/space/operations/index.md: operations
// ---------------------------------------------------------------------------------------------------------------------

void operations_section(const fe::Mesh<double, 2>& mesh) {
  cout << "\n=== 31. operations\n";
  const fe::FunctionSpace<double, 2> p2(mesh, fe::Family::Lagrange, 2);

  // The function to interpolate: called with physical points (2 x m), it writes their values (1 x m)
  const auto quadratic = [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> f) {
    f.row(0) = x.row(0).cwiseProduct(x.row(0)) + 3 * x.row(0).cwiseProduct(x.row(1)) - x.row(1);  // x^2 + 3xy - y
  };
  const fe::Vector<double> u = fe::interpolate(p2, quadratic);  // allocating version
  fe::Vector<double> blocks(p2.num_dofs() + 10);                 // writing version: into a part of a larger vector
  fe::interpolate(p2, quadratic, blocks.head(p2.num_dofs()));
  cout << "interpolate: " << u.size() << " DOFs, same in the block " << (blocks.head(p2.num_dofs()) == u) << "\n";
  check(blocks.head(p2.num_dofs()) == u, "the writing version");

  // Only the DOFs of the right side (colour 2); f may be defined there only
  fe::Vector<double> g = fe::Vector<double>::Zero(p2.num_dofs());
  fe::interpolate_boundary(p2, quadratic, g, {2});
  int set = 0;
  for (fe::Index j = 0; j < g.size(); ++j) set += g(j) != 0;
  cout << "interpolate_boundary on the right side: " << set << " DOFs set\n";

  // Values at the nodes of the mesh, for visualisation: value_size() x num_nodes()
  const fe::Matrix<double> at_nodes = fe::node_values(p2, u);
  cout << "node values: " << at_nodes.rows() << " x " << at_nodes.cols() << ", at node 8 (1, 1): " << at_nodes(0, 8)
       << "\n";
  check(std::abs(at_nodes(0, 8) - 3) < 1e-13, "the node value");
  fe::write_mesh(mesh, "guide_solution.vtu", {{"u", at_nodes}});

  // Derivative matrices: the gradient of P2 lies in N1 1 (exactly, without quadrature)
  const fe::FunctionSpace<double, 2> n1(mesh, fe::Family::N1, 1);
  const Eigen::SparseMatrix<double> gradient = fe::derivative_matrix(p2, n1);  // n1.num_dofs() x p2.num_dofs()
  const fe::Vector<double> exact_gradient = fe::interpolate(n1, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> f) {
    f.row(0) = 2 * x.row(0) + 3 * x.row(1);                        // d/dx
    f.row(1) = 3 * x.row(0) - fe::Matrix<double>::Ones(1, x.cols());  // d/dy
  });
  cout << "gradient: " << gradient.rows() << " x " << gradient.cols() << ", " << gradient.nonZeros()
       << " entries, error " << rounded((gradient * u - exact_gradient).norm()) << "\n";
  check((gradient * u - exact_gradient).norm() < 1e-12, "the gradient matrix");

  // The divergence of RT1 into DG1 with l2_piola
  const fe::FunctionSpace<double, 2> rt1(mesh, fe::Family::RT, 1);
  fe::SpaceOptions piola;
  piola.l2_piola = true;
  const fe::FunctionSpace<double, 2> dg1(mesh, fe::Family::DG, 1, piola);
  const Eigen::SparseMatrix<double> divergence = fe::derivative_matrix(rt1, dg1);
  const fe::Vector<double> v = fe::interpolate(rt1, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> f) {
    f.row(0) = x.row(0).cwiseProduct(x.row(0));
    f.row(1) = x.row(0).cwiseProduct(x.row(1));
  });
  const fe::Vector<double> div_v = fe::interpolate(dg1, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> f) {
    f.row(0) = 3 * x.row(0);
  });
  cout << "divergence: error " << rounded((divergence * v - div_v).norm()) << "\n";
  check((divergence * v - div_v).norm() < 1e-12, "the divergence matrix");

  // Trace matrices: P2 on the square onto P2 on its boundary (the lines of boundary(mesh))
  const fe::DerivedMesh<double, 1, 2> skin = fe::boundary(mesh);
  const fe::FunctionSpace<double, 1, 2> p2_skin(skin.mesh, fe::Family::Lagrange, 2);
  const Eigen::SparseMatrix<double> trace = fe::trace_matrix(p2, p2_skin, skin);
  const fe::Vector<double> on_skin = fe::interpolate(p2_skin, quadratic);
  cout << "trace: " << trace.rows() << " x " << trace.cols() << ", error " << rounded((trace * u - on_skin).norm())
       << "\n";
  check((trace * u - on_skin).norm() < 1e-12, "the trace matrix");

  // The normal trace of RT1 into DG1 with l2_piola on the boundary: its integral is the flux, the integral of div v
  const fe::FunctionSpace<double, 1, 2> dg1_skin(skin.mesh, fe::Family::DG, 1, piola);
  const fe::Vector<double> normal_trace = fe::trace_matrix(rt1, dg1_skin, skin) * v;
  fe::CellValues<double, 1, 2> on_line(dg1_skin);
  double flux = 0;
  for (fe::Index c = 0; c < skin.mesh.num_cells(); ++c) {
    on_line.reinit(c, fe::quadrature<double, 1>(fe::Shape::line, 2));
    for (int i = 0; i < on_line.size(); ++i)
      flux += normal_trace(on_line.dofs()[i]) * on_line.bf().matrix().row(i).dot(on_line.weights());
  }
  cout << "flux of v through the boundary: " << flux << " (the integral of 3x)\n";
  check(std::abs(flux - 1.5) < 1e-12, "the normal trace");
}

// ---------------------------------------------------------------------------------------------------------------------
// docs/space/non-conforming/index.md: non-conforming meshes
// ---------------------------------------------------------------------------------------------------------------------

/// The mass matrix of a scalar space, assembled cell after cell.
template <int Dim, int SpaceDim>
Eigen::SparseMatrix<double> mass_matrix(const fe::FunctionSpace<double, Dim, SpaceDim>& space) {
  const fe::Mesh<double, Dim, SpaceDim>& mesh = space.mesh();
  fe::CellValues<double, Dim, SpaceDim> values(space);
  std::vector<Eigen::Triplet<double>> entries;
  for (fe::Index c = 0; c < mesh.num_cells(); ++c) {
    values.reinit(c, fe::quadrature<double, Dim>(mesh.cell_shape(c), 2 * space.orders()[0]));
    const fe::MatrixView<double> B = values.bf().matrix();  // size() x num_points()
    const fe::Matrix<double> local = B * values.weights().asDiagonal() * B.transpose();
    const fe::Span<fe::Index> dofs = values.dofs();  // as many as rows of B, also along hanging facets
    for (int i = 0; i < values.size(); ++i)
      for (int j = 0; j < values.size(); ++j)
        entries.emplace_back(static_cast<int>(dofs[i]), static_cast<int>(dofs[j]), local(i, j));
  }
  Eigen::SparseMatrix<double> M(space.num_dofs(), space.num_dofs());
  M.setFromTriplets(entries.begin(), entries.end());
  return M;
}

void non_conforming_section(const fe::Mesh<double, 2>& mesh, const fe::Mesh<double, 3>& volume) {
  cout << "\n=== 32. non-conforming meshes\n";
  // 1. Refine cell 0 and the first triangle into 4 children each, then the child of cell 0 in the corner (0, 0)
  fe::Index triangle = 0;
  while (mesh.cell_shape(triangle) != fe::Shape::triangle) ++triangle;
  const fe::Refinement<double, 2, 2> first = fe::refine(mesh, {0, triangle}, fe::Conformity::non_conforming);
  const fe::Refinement<double, 2, 2> second = fe::refine(first.mesh, {0}, fe::Conformity::non_conforming);
  const fe::Mesh<double, 2>& fine = second.mesh;
  cout << "refined: " << fine.num_cells() << " cells, conforming " << fine.conforming() << "\n";
  check(fine.num_cells() == 14 && !fine.conforming(), "the refined mesh");

  // 2. Colours: each child has the colour of its parent (parent[] links a new cell to the cell it comes from)
  int same = 0;
  for (fe::Index c = 0; c < fine.num_cells(); ++c) {
    const fe::Index original = first.parent[static_cast<std::size_t>(second.parent[static_cast<std::size_t>(c)])];
    same += fine.colors()[static_cast<std::size_t>(c)] == mesh.colors()[static_cast<std::size_t>(original)];
  }
  cout << "cells with the colour of their parent: " << same << " of " << fine.num_cells() << "\n";
  check(same == fine.num_cells(), "the cell colours");
  // The edges: the pieces of a coloured edge keep its colour, the new edges inside a cell have none. boundary() makes a
  // mesh of the boundary edges whose cells carry the colours of the edges.
  const fe::DerivedMesh<double, 1, 2> skin = fe::boundary(fine);
  std::map<int, int> pieces;
  std::map<int, double> lengths;
  for (fe::Index c = 0; c < skin.mesh.num_cells(); ++c) {
    ++pieces[skin.mesh.colors()[static_cast<std::size_t>(c)]];
    lengths[skin.mesh.colors()[static_cast<std::size_t>(c)]] += skin.mesh.measure(c);
  }
  for (const auto& [colour, count] : pieces)
    cout << name_of(fine.color_names(1), colour) << ": " << count << " edges, length " << lengths[colour] << "\n";
  int uncoloured = 0;
  for (const int colour : fine.colors(1)) uncoloured += colour == fe::no_color;
  cout << fine.num_entities(1) << " edges, " << uncoloured << " without colour\n";
  check(pieces[1] == 4 && pieces[4] == 4 && uncoloured == 28 && std::abs(lengths[1] - 1) < 1e-14, "the edge colours");

  // 3. Hanging edges: from a fine side, one cell across that does not share the edge; from the coarse side, several
  int fine_sides = 0, coarse_sides = 0;
  for (fe::Index c = 0; c < fine.num_cells(); ++c) {
    const fe::Span<fe::Index> sides = fine.cell_entities(c, 1);
    for (int f = 0; f < static_cast<int>(sides.size()); ++f) {
      const fe::Span<fe::CellEntity> across = fine.neighbours(c, f);
      if (across.size() > 1) ++coarse_sides;
      if (across.size() != 1 || sides[f] == fine.cell_entities(across[0].cell, 1)[across[0].entity]) continue;
      ++fine_sides;
      // hanging_map: the reference coordinate s of the fine edge -> the reference point of the coarse cell. The middle
      // of the fine edge, seen from both cells, is the same physical point.
      const fe::AffineMap<double, 2, 1> to_coarse = fine.hanging_map(c, f);
      const fe::AffineMap<double, 2, 1>& on_cell =
          fe::reference_element<double, 2>(fine.cell_shape(c)).entity_map<1>(f);
      const Eigen::Vector2d xi_fine = on_cell.origin + 0.5 * on_cell.jacobian.col(0);
      const Eigen::Vector2d xi_coarse = to_coarse.origin + 0.5 * to_coarse.jacobian.col(0);
      const fe::Matrix<double> x_fine = fine.map(c, xi_fine), x_coarse = fine.map(across[0].cell, xi_coarse);
      check((x_fine - x_coarse).norm() < 1e-14, "hanging_map");
      if (fine_sides == 1)
        cout << "fine side: edge " << f << " of cell " << c << ", coarse cell " << across[0].cell << ", middle at ("
             << row(x_fine.col(0)) << ")\n";
    }
  }
  cout << fine_sides << " fine sides of hanging edges, " << coarse_sides << " coarse sides\n";
  check(fine_sides == 12 && coarse_sides == 6, "the hanging edges");

  // 4. A space on the refined mesh: the hanging vertices and edges own no DOF, and the cells along a hanging edge have
  //    rows for the coarse functions that reach them
  const fe::FunctionSpace<double, 2> p2(fine, fe::Family::Lagrange, 2);
  int constrained = 0;
  for (fe::Index c = 0; c < fine.num_cells(); ++c) {
    // The DOFs of the cell's own vertices, edges and interior; its other rows are coarse functions
    std::vector<fe::Index> own;
    for (int d = 0; d <= 2; ++d)
      for (const fe::Index e : fine.cell_entities(c, d)) {
        const fe::DofRange range = p2.entity_dofs(d, e);  // empty for a hanging vertex or edge
        for (int k = 0; k < range.size; ++k) own.push_back(range.first + k);
      }
    std::vector<fe::Index> coarse;
    for (const fe::Index j : p2.cell_dofs(c))
      if (std::find(own.begin(), own.end(), j) == own.end()) coarse.push_back(j);
    if (coarse.empty()) continue;
    if (++constrained == 1)
      cout << "cell " << c << ": rows " << list(p2.cell_dofs(c)) << " (" << p2.element(c).size()
           << " functions in its element), coarse rows " << list(coarse) << "\n";
  }
  cout << "P2: " << p2.num_dofs() << " DOFs; " << constrained << " cells with coarse rows\n";
  check(constrained == 10, "the cells along the hanging edges");

  // 5. The mass matrix: the same loop as on any mesh
  const Eigen::SparseMatrix<double> M = mass_matrix(p2);
  const fe::Vector<double> ones = fe::Vector<double>::Ones(p2.num_dofs());
  const fe::Vector<double> u = fe::interpolate(p2, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> f) {
    f.row(0) = x.row(0) + x.row(1);
  });
  const double area = ones.dot(M * ones), square = u.dot(M * u);  // 1 and the integral of (x + y)^2 = 7/6
  const double asymmetry = (fe::Matrix<double>(M) - fe::Matrix<double>(M.transpose())).norm();
  cout << "mass matrix: " << M.nonZeros() << " entries, 1.M.1 = " << area << ", u.M.u = " << square
       << ", symmetric " << (asymmetry < 1e-14) << "\n";
  check(std::abs(area - 1) < 1e-13 && std::abs(square - 7.0 / 6) < 1e-13 && asymmetry < 1e-14, "the mass matrix");

  // 6. Continuity: the jump of a discrete function across every facet, from the fine sides of the hanging ones
  const fe::Vector<double> smooth = fe::interpolate(p2, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> f) {
    f.row(0) = (3 * x.row(0)).array().sin() * x.row(1).array().exp();
  });
  fe::CellValues<double, 2> here(p2), there(p2);
  const fe::QuadratureRule<double, 1>& line = fe::quadrature<double, 1>(fe::Shape::line, 5);
  double largest = 0;
  for (fe::Index c = 0; c < fine.num_cells(); ++c)
    for (int f = 0; f < static_cast<int>(fine.cell_entities(c, 1).size()); ++f) {
      if (fine.neighbours(c, f).size() != 1) continue;
      here.reinit(c, f, line);
      there.reinit_across(c, f, line);
      for (int q = 0; q < here.num_points(); ++q) {
        double a = 0, b = 0;
        for (int i = 0; i < here.size(); ++i) a += smooth(here.dofs()[i]) * here.bf()[q](i, 0);
        for (int i = 0; i < there.size(); ++i) b += smooth(there.dofs()[i]) * there.bf()[q](i, 0);
        largest = std::max(largest, std::abs(a - b));
      }
    }
  cout << "largest jump: " << rounded(largest) << "\n";
  check(largest < 1e-13, "the continuity");

  // 7. The Poisson problem of tutorial 1, unchanged
  const PoissonResult before = solve_poisson(mesh, 2), after = solve_poisson(fine, 2);
  cout << "Poisson: L2 error " << before.l2_error << " with " << before.dofs << " unknowns on the mesh read, "
       << after.l2_error << " with " << after.dofs << " on the refined mesh\n";
  check(after.l2_error < before.l2_error, "Poisson on the non-conforming mesh");

  // 8. In 3D: one hexahedron of the L-shaped volume refined into 8; its faces on the others hang
  const fe::Refinement<double, 3, 3> refined = fe::refine(volume, {0}, fe::Conformity::non_conforming);
  const fe::Mesh<double, 3>& fine3 = refined.mesh;
  const fe::FunctionSpace<double, 3> q2(fine3, fe::Family::Lagrange, 2);
  const Eigen::SparseMatrix<double> M3 = mass_matrix(q2);
  const fe::Vector<double> ones3 = fe::Vector<double>::Ones(q2.num_dofs());
  cout << "3D: " << fine3.num_cells() << " hexahedra, Q2 with " << q2.num_dofs() << " DOFs, 1.M.1 = "
       << ones3.dot(M3 * ones3) << "\n";
  check(std::abs(ones3.dot(M3 * ones3) - 0.75) < 1e-13, "the 3D mass matrix");
  // Its boundary is a closed surface with hanging edges, whose cells carry the colours of the faces
  const fe::DerivedMesh<double, 2, 3> surface = fe::boundary(fine3);
  std::map<int, double> areas;
  for (fe::Index c = 0; c < surface.mesh.num_cells(); ++c)
    areas[surface.mesh.colors()[static_cast<std::size_t>(c)]] += surface.mesh.measure(c);
  cout << "boundary: " << surface.mesh.num_cells() << " quadrangles, conforming " << surface.mesh.conforming()
       << ", floor area " << areas[5] << "\n";
  // The trace of Q2 on that surface, exact for a quadratic function
  const fe::FunctionSpace<double, 2, 3> q2_surface(surface.mesh, fe::Family::Lagrange, 2);
  const auto f3 = [](fe::PointsIn<double, 3> x, fe::MatrixOut<double> f) {
    f.row(0) = x.row(0).cwiseProduct(x.row(2)) + x.row(1).cwiseProduct(x.row(1));
  };
  const fe::Vector<double> traced = fe::trace_matrix(q2, q2_surface, surface) * fe::interpolate(q2, f3);
  cout << "trace on the surface: error " << rounded((traced - fe::interpolate(q2_surface, f3)).norm()) << "\n";
  check(!surface.mesh.conforming() && (traced - fe::interpolate(q2_surface, f3)).norm() < 1e-12, "the 3D trace");
}

// ---------------------------------------------------------------------------------------------------------------------
// docs/space/performance.md: threads
// ---------------------------------------------------------------------------------------------------------------------

void threads_section(const fe::Mesh<double, 2>& mesh) {
  cout << "\n=== 33. threads\n";
  const fe::Mesh<double, 2> fine = fe::refine(mesh).mesh;
  const fe::FunctionSpace<double, 2> p2(fine, fe::Family::Lagrange, 2);
  constexpr int num_threads = 4;
  std::vector<std::vector<Eigen::Triplet<double>>> parts(num_threads);  // the entries of each thread
  std::vector<std::thread> threads;
  for (int t = 0; t < num_threads; ++t)
    threads.emplace_back([&p2, &parts, t] {
      fe::CellValues<double, 2> values(p2);  // one work object per thread; the space is shared
      const fe::Mesh<double, 2>& cells = p2.mesh();
      for (fe::Index c = t; c < cells.num_cells(); c += num_threads) {  // every num_threads-th cell
        values.reinit(c, fe::quadrature<double, 2>(cells.cell_shape(c), 4));
        const fe::MatrixView<double> B = values.bf().matrix();
        const fe::Matrix<double> local = B * values.weights().asDiagonal() * B.transpose();
        for (int i = 0; i < values.size(); ++i)
          for (int j = 0; j < values.size(); ++j)
            parts[static_cast<std::size_t>(t)].emplace_back(static_cast<int>(values.dofs()[i]),
                                                            static_cast<int>(values.dofs()[j]), local(i, j));
      }
    });
  for (std::thread& thread : threads) thread.join();
  std::vector<Eigen::Triplet<double>> entries;
  for (const auto& part : parts) entries.insert(entries.end(), part.begin(), part.end());
  Eigen::SparseMatrix<double> M(p2.num_dofs(), p2.num_dofs());
  M.setFromTriplets(entries.begin(), entries.end());
  const double difference = (fe::Matrix<double>(M) - fe::Matrix<double>(mass_matrix(p2))).norm();
  cout << num_threads << " threads: sum " << M.sum() << ", same as one thread " << (difference < 1e-14) << "\n";
  check(difference < 1e-14, "the threads");
}

// ---------------------------------------------------------------------------------------------------------------------
// docs/space/prisms-pyramids/index.md: prisms and pyramids
// ---------------------------------------------------------------------------------------------------------------------

/// The local vertices of a sub-entity, as {a, b, ...}.
std::string list(fe::Indices values) {
  std::string s = "{";
  for (int k = 0; k < values.size(); ++k) s += (k ? ", " : "") + std::to_string(values[k]);
  return s + "}";
}

/// A hexahedron (the unit cube), a prism against its face x = 1, a pyramid on its top face, and a tetrahedron on the
/// top of the prism.
fe::Mesh<double, 3> hybrid_mesh() {
  fe::PointMatrix<double, 3> nodes(3, 12);
  nodes << 0, 1, 1, 0, 0, 1, 1, 0, 2, 2, 0.5, 1.2,  // x
      0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0.5, 0.2,       // y
      0, 0, 0, 0, 1, 1, 1, 1, 0, 1, 1.5, 1.5;       // z
  fe::Mesh<double, 3> mesh(std::move(nodes));
  fe::IndexMatrix hexahedron(8, 1), prism(6, 1), pyramid(5, 1), tetrahedron(4, 1);
  hexahedron << 0, 1, 2, 3, 4, 5, 6, 7;
  prism << 1, 8, 2, 5, 9, 6;  // the bottom triangle, then the top one
  pyramid << 4, 5, 6, 7, 10;  // the base, then the apex
  tetrahedron << 5, 9, 6, 11;
  mesh.add_cells({fe::Family::Lagrange, fe::Shape::hexahedron, 1, {}}, hexahedron);
  mesh.add_cells({fe::Family::Lagrange, fe::Shape::prism, 1, {}}, prism);
  mesh.add_cells({fe::Family::Lagrange, fe::Shape::pyramid, 1, {}}, pyramid);
  mesh.add_cells({fe::Family::Lagrange, fe::Shape::tetrahedron, 1, {}}, tetrahedron);
  return mesh;
}

/// The volume of a mesh, the sum of the measures of its cells.
double volume_of(const fe::Mesh<double, 3>& mesh) {
  double sum = 0;
  for (fe::Index c = 0; c < mesh.num_cells(); ++c) sum += mesh.measure(c);
  return sum;
}

void prisms_and_pyramids_section(const fe::Mesh<double, 2>& square) {
  cout << "\n=== 34. prisms and pyramids\n";

  // 34.1 Reference elements, quadrature and polynomials
  const fe::ReferenceElement<double, 3>& prism = fe::reference_element<double, 3>(fe::Shape::prism);
  const fe::ReferenceElement<double, 3>& pyramid = fe::reference_element<double, 3>(fe::Shape::pyramid);
  cout << "prism: " << prism.num_entities(1) << " edges, " << prism.num_entities(2) << " faces, face 2 "
       << list(prism.entity_vertices(2, 2)) << ", measure " << prism.measure() << ", " << prism.num_symmetries()
       << " symmetries\n";
  cout << "pyramid: " << pyramid.num_entities(1) << " edges, face 0 " << list(pyramid.entity_vertices(2, 0))
       << ", face 1 " << list(pyramid.entity_vertices(2, 1)) << ", measure " << pyramid.measure() << ", "
       << pyramid.num_symmetries() << " symmetries\n";
  check(prism.num_entities(1) == 9 && prism.num_entities(2) == 5 && prism.num_symmetries() == 12, "the prism");
  check(prism.entity_shape(2, 0) == fe::Shape::triangle && prism.entity_shape(2, 2) == fe::Shape::quadrangle,
        "the faces of the prism");
  check(pyramid.entity_shape(2, 0) == fe::Shape::quadrangle && pyramid.entity_shape(2, 1) == fe::Shape::triangle &&
            pyramid.num_symmetries() == 8,
        "the pyramid");
  const fe::QuadratureRule<double, 3>& q = fe::quadrature<double, 3>(fe::Shape::prism, 4);
  const fe::QuadratureRule<double, 3>& r = fe::quadrature<double, 3>(fe::Shape::pyramid, 4);
  double height = 0;  // the integral of z over the pyramid: 1/12
  for (int k = 0; k < r.size(); ++k) height += r.weights()(k) * r.points()(2, k);
  cout << "rules of order 4: " << q.size() << " and " << r.size() << " points, weights " << q.weights().sum()
       << " and " << r.weights().sum() << ", integral of z " << height << "\n";
  check(q.size() == 18 && r.size() == 27 && std::abs(height - 1.0 / 12) < 1e-15, "the rules");
  const int sizes[3] = {fe::orthonormal_size(fe::Shape::prism, 2, fe::PolynomialSpace::tensor),
                        fe::orthonormal_size(fe::Shape::pyramid, 2, fe::PolynomialSpace::tensor),
                        fe::orthonormal_size(fe::Shape::pyramid, 2, fe::PolynomialSpace::total_degree)};
  cout << "orthonormal sizes: " << sizes[0] << ", " << sizes[1] << ", " << sizes[2] << "\n";
  check(sizes[0] == 18 && sizes[1] == 14 && sizes[2] == 10, "the orthonormal sizes");

  // 34.2 Finite elements
  const fe::ScalarElement<double, 3> wedge(fe::Family::Lagrange, fe::Shape::prism, 2);
  const fe::ScalarElement<double, 3> pyr(fe::Family::Lagrange, fe::Shape::pyramid, 2);
  const fe::ScalarElement<double, 3> pyr1(fe::Family::Lagrange, fe::Shape::pyramid, 1);
  const fe::ScalarElement<double, 3> dg(fe::Family::DG, fe::Shape::prism, 2, {{}, fe::PolynomialSpace::total_degree});
  cout << "sizes: " << wedge.size() << ", " << pyr.size() << ", " << pyr1.size() << ", " << dg.size() << "\n";
  check(wedge.size() == 18 && pyr.size() == 14 && pyr1.size() == 5 && dg.size() == 10, "the sizes");
  check(wedge.trace(2, 0).element.shape == fe::Shape::triangle && wedge.trace(2, 2).element.shape == fe::Shape::quadrangle &&
            pyr.trace(2, 0).element.shape == fe::Shape::quadrangle && pyr.trace(2, 1).element.shape == fe::Shape::triangle,
        "the traces");
  fe::PointMatrix<double, 3> x(3, 1);
  x << 0.25, 0.25, 0.5;
  const fe::Matrix<double> phi = pyr1.bf(x);  // phi_0 = (1 - x - z)(1 - y - z) / (1 - z), ..., phi_4 = z
  cout << "order 1 pyramid at (0.25, 0.25, 0.5): " << row(phi.col(0)) << "\n";
  check(std::abs(phi(0, 0) - 0.125) < 1e-14 && std::abs(phi(4, 0) - 0.5) < 1e-14, "the pyramid basis");
  try {
    const fe::HdivElement<double, 3> rt(fe::Family::RT, fe::Shape::prism, 0);
    check(false, "RT on a prism");
  } catch (const std::invalid_argument& error) {
    cout << error.what() << "\n";
  }

  // 34.3 Meshes and files
  const fe::Mesh<double, 3> hybrid = hybrid_mesh();
  fe::Index boundary_faces = 0;
  for (fe::Index f = 0; f < hybrid.num_entities(2); ++f) boundary_faces += hybrid.entity_cells(2, f).size() == 1;
  cout << "hybrid: " << hybrid.num_cells() << " cells, " << hybrid.num_entities(1) << " edges, "
       << hybrid.num_entities(2) << " faces (" << boundary_faces << " on the boundary), volume " << volume_of(hybrid)
       << "\n";
  check(hybrid.num_entities(1) == 24 && hybrid.num_entities(2) == 17 && boundary_faces == 14, "the hybrid mesh");
  check(std::abs(volume_of(hybrid) - 1.75) < 1e-14, "the volume of the hybrid mesh");
  const fe::Mesh<double, 3> slab = fe::extrude<3>(square, Eigen::Vector3d(0, 0, 1), 2);
  int prisms = 0;
  for (fe::Index c = 0; c < slab.num_cells(); ++c) prisms += slab.cell_shape(c) == fe::Shape::prism;
  cout << "extruded square: " << slab.num_cells() << " cells, " << prisms << " prisms, volume " << volume_of(slab)
       << "\n";
  check(slab.num_cells() == 10 && prisms == 4 && std::abs(volume_of(slab) - 1) < 1e-14, "the extrusion");
  const fe::Mesh<double, 3> fine = fe::refine(hybrid).mesh;
  cout << "refined: " << fine.num_cells() << " cells, volume " << volume_of(fine) << "\n";
  check(fine.num_cells() == 34 && std::abs(volume_of(fine) - 1.75) < 1e-14, "the refinement");
  fe::write_mesh(hybrid, "guide_hybrid.msh");
  const fe::Mesh<double, 3> back = fe::read_mesh<double, 3>("guide_hybrid.msh");
  std::remove("guide_hybrid.msh");
  cout << "read back: " << back.num_cells() << " cells, volume " << volume_of(back) << "\n";
  check(back.num_cells() == 4 && std::abs(volume_of(back) - 1.75) < 1e-14, "the file");

  // 34.4 Function spaces
  const fe::FunctionSpace<double, 3> p2(hybrid, fe::Family::Lagrange, 2);
  const Eigen::SparseMatrix<double> M = mass_matrix(p2);
  cout << "Lagrange 2: " << p2.num_dofs() << " DOFs, sum of the mass matrix " << M.sum() << "\n";
  check(p2.num_dofs() == 45 && std::abs(M.sum() - 1.75) < 1e-13, "the space of order 2");
  // The flux of (x, y, z) out of the mesh, 3 times its volume: a rule on the shape of each boundary face
  fe::CellValues<double, 3> values(p2);
  double area = 0, flux = 0;
  for (fe::Index cell = 0; cell < hybrid.num_cells(); ++cell) {
    const fe::ReferenceElement<double, 3>& reference = fe::reference_element<double, 3>(hybrid.cell_shape(cell));
    for (int f = 0; f < reference.num_entities(2); ++f) {
      if (hybrid.neighbours(cell, f).size() != 0) continue;  // an interior face
      values.reinit(cell, f, fe::quadrature<double, 2>(reference.entity_shape(2, f), 2));
      const auto w = values.weights();
      area += w.sum();
      for (int k = 0; k < values.num_points(); ++k) flux += w(k) * values.points().col(k).dot(values.normals().col(k));
    }
  }
  cout << "boundary: area " << area << ", flux " << flux << "\n";
  check(std::abs(flux - 5.25) < 1e-13, "the flux");
  // Continuity: a function of order 3 seen from both sides of every interior face, at the same points
  const fe::FunctionSpace<double, 3> p3(hybrid, fe::Family::Lagrange, 3);
  const fe::Vector<double> u = fe::interpolate(p3, [](fe::PointsIn<double, 3> y, fe::MatrixOut<double> f) {
    f.row(0) = (y.row(0) + 2 * y.row(1)).array().sin().matrix() + y.row(2).cwiseProduct(y.row(2));
  });
  fe::CellValues<double, 3> here(p3), there(p3);
  const auto trace = [&u](const fe::CellValues<double, 3>& side) {
    fe::Vector<double> local(side.size());
    for (int i = 0; i < side.size(); ++i) local(i) = u(side.dofs()[i]);
    return fe::Vector<double>(side.bf().matrix().transpose() * local);  // one value per point
  };
  double jump = 0;
  int faces = 0;
  for (fe::Index cell = 0; cell < hybrid.num_cells(); ++cell) {
    const fe::ReferenceElement<double, 3>& reference = fe::reference_element<double, 3>(hybrid.cell_shape(cell));
    for (int f = 0; f < reference.num_entities(2); ++f) {
      const fe::Span<fe::CellEntity> across = hybrid.neighbours(cell, f);
      if (across.size() != 1 || across[0].cell < cell) continue;  // each interior face once
      const fe::QuadratureRule<double, 2>& rule = fe::quadrature<double, 2>(reference.entity_shape(2, f), 4);
      here.reinit(cell, f, rule);
      there.reinit_across(cell, f, rule);
      jump = std::max(jump, (trace(here) - trace(there)).cwiseAbs().maxCoeff());
      ++faces;
    }
  }
  cout << faces << " interior faces, largest jump " << rounded(jump) << "\n";
  check(faces == 3 && jump < 1e-13, "the continuity");
  try {
    const fe::FunctionSpace<double, 3> rt(hybrid, fe::Family::RT, 0);
    check(false, "RT on the hybrid mesh");
  } catch (const std::invalid_argument& error) {
    cout << error.what() << "\n";
  }
}

}  // namespace

int main() {
  try {
    const fe::Mesh<double, 2> mesh = read_square();
    const fe::Mesh<double, 3> volume = l_shaped_volume(mesh);
    first_program_section();
    spaces_section(mesh);
    numbering_section(mesh);
    cell_values_section(mesh, volume);
    facets_section(mesh, volume);
    operations_section(mesh);
    non_conforming_section(mesh, volume);
    threads_section(mesh);
    prisms_and_pyramids_section(mesh);
  } catch (const std::exception& error) {
    std::cerr << error.what() << "\n";
    return 1;
  }
  return 0;
}
