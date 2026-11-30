// Every snippet of docs/user_guide.md, compiled and run; the printed values are those quoted in the guide.
// Built as the target fe_user_guide_examples (option FE_BUILD_EXAMPLES) and run by ctest as UserGuideExamples, so the
// snippets keep compiling as the code changes. When a snippet of the guide changes, change it here too.
#include <fe/fe.hpp>

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using std::cout;

std::string list(const fe::Indices& idx) {
  std::string s = "{";
  for (int k = 0; k < idx.size(); ++k) s += (k ? ", " : "") + std::to_string(idx[k]);
  return s + "}";
}

void types_section() {
  cout << "\n=== types\n";
  fe::PointMatrix<double, 2> x(2, 3);
  x << 0.0, 0.5, 1.0,  // first coordinates
      0.0, 0.5, 0.0;   // second coordinates
  cout << "point 1 = " << x.col(1).transpose() << ", coordinate 0 of point 2 = " << x(0, 2) << "\n";
  const fe::Orders same = 3;
  const fe::Orders aniso{2, 3};
  cout << "same: size " << same.size() << ", [1] " << same[1] << "; aniso: size " << aniso.size() << ", [1] " << aniso[1]
       << ", isotropic " << aniso.isotropic() << "\n";
}

void reference_section() {
  cout << "\n=== reference element\n";
  const fe::ReferenceElement<double, 2>& tri = fe::reference_element<double, 2>(fe::Shape::triangle);
  cout << "vertices:\n" << tri.vertices() << "\n";
  cout << "edges " << tri.num_entities(1) << ", measure " << tri.measure() << ", centroid " << tri.centroid().transpose() << "\n";
  const fe::Indices v = tri.entity_vertices(1, 0);
  cout << "edge 0 vertices " << v[0] << " " << v[1] << ", shape line " << (tri.entity_shape(1, 0) == fe::Shape::line) << "\n";
  const fe::AffineMap<double, 2, 1>& edge = tri.entity_map<1>(0);
  cout << "edge 0 map: origin " << edge.origin.transpose() << ", jacobian " << edge.jacobian.transpose() << "\n";
  Eigen::Matrix<double, 1, 1> t;
  t << 0.25;
  cout << "point t = 0.25 of edge 0: " << (edge.origin + edge.jacobian * t).transpose() << "\n";
  cout << "facet_normal(0) " << tri.facet_normal(0).transpose() << ", outward_normal(0) " << tri.outward_normal(0).transpose() << "\n";
  cout << "facet_normal(1) " << tri.facet_normal(1).transpose() << ", outward_normal(1) " << tri.outward_normal(1).transpose() << "\n";
  cout << "contains (0.2, 0.2): " << tri.contains(Eigen::Vector2d(0.2, 0.2), 1e-12) << ", (0.6, 0.6): "
       << tri.contains(Eigen::Vector2d(0.6, 0.6), 1e-12) << "\n";
  fe::Matrix<double> lambda(3, 1);
  const fe::PointMatrix<double, 2> p = Eigen::Vector2d(0.2, 0.3);
  tri.barycentric(p, lambda);
  cout << "barycentric of (0.2, 0.3): " << lambda.transpose() << "\n";
  cout << "symmetries " << tri.num_symmetries() << "\n";
  const auto& hex = fe::reference_element<double, 3>(fe::Shape::hexahedron);
  cout << "hex: faces " << hex.num_entities(2) << ", edges " << hex.num_entities(1) << ", face 0 vertices "
       << list(hex.entity_vertices(2, 0)) << "\n";
}

void orientation_section() {
  cout << "\n=== orientation\n";
  const auto& tri = fe::reference_element<double, 2>(fe::Shape::triangle);
  const fe::Index cell[3] = {17, 5, 42};
  const fe::Indices ev = tri.entity_vertices(1, 0);
  const fe::Index edge[2] = {cell[ev[0]], cell[ev[1]]};
  cout << "orientation of (5, 42): " << fe::orientation(fe::Shape::line, edge) << "\n";
  const fe::Index reversed[2] = {42, 5};
  cout << "orientation of (42, 5): " << fe::orientation(fe::Shape::line, reversed) << "\n";
  const fe::Index face[3] = {8, 3, 5};
  cout << "orientation of triangle (8, 3, 5): " << fe::orientation(fe::Shape::triangle, face) << "\n";
  cout << "orientations: line " << fe::num_orientations(fe::Shape::line) << ", triangle " << fe::num_orientations(fe::Shape::triangle)
       << ", quadrangle " << fe::num_orientations(fe::Shape::quadrangle) << "\n";
  const fe::AffineMap<double, 1, 1>& flip = fe::orientation_map<double, 1>(fe::Shape::line, 1);
  cout << "orientation_map(line, 1): origin " << flip.origin(0) << ", jacobian " << flip.jacobian(0, 0) << "\n";
}

void quadrature_section() {
  cout << "\n=== quadrature\n";
  const fe::QuadratureRule<double, 2>& q = fe::quadrature<double, 2>(fe::Shape::triangle, 6);
  cout << "triangle, order 6: " << q.size() << " points, weights sum " << q.weights().sum() << ", exact up to " << q.orders()[0]
       << ", symmetric " << q.symmetric() << "\n";
  double integral = 0;
  for (int k = 0; k < q.size(); ++k) integral += q.weights()(k) * q.points()(0, k) * q.points()(1, k);
  cout << "integral of x y = " << integral << " (1/24 = " << 1.0 / 24 << ")\n";
  const auto& gl = fe::quadrature<double, 2>(fe::Shape::quadrangle, {3, 5}, fe::QuadratureFamily::gauss_lobatto);
  cout << "Gauss-Lobatto quadrangle (3, 5): " << gl.size() << " points = " << gl.factor(0).size() << " x " << gl.factor(1).size() << "\n";
  const auto& qe = fe::entity_quadrature<double, 2>(fe::Shape::triangle, 1, 0, 4);
  cout << "edge 0 of the triangle, order 4: " << qe.size() << " points, first point " << qe.points().col(0).transpose()
       << ", weights sum " << qe.weights().sum() << ", shape line " << (qe.shape() == fe::Shape::line) << "\n";
  const auto& again = fe::quadrature<double, 2>(fe::Shape::triangle, 6);
  cout << "same object returned twice: " << (&again == &q) << "\n";
}

void polynomials_section() {
  cout << "\n=== polynomials\n";
  const auto& tri = fe::reference_element<double, 2>(fe::Shape::triangle);
  const auto& q = fe::quadrature<double, 2>(fe::Shape::triangle, 4);
  const int n = fe::orthonormal_size(fe::Shape::triangle, 2, fe::PolynomialSpace::total_degree);
  fe::Matrix<double> phi(n, q.size());
  fe::orthonormal_polynomials<double, 2>(fe::Shape::triangle, 2, fe::PolynomialSpace::total_degree, q.points(), phi);
  const fe::Matrix<double> gram = phi * q.weights().asDiagonal() * phi.transpose() / tri.measure();
  cout << "Dubiner P_2: " << n << " polynomials, |gram - I| = " << (gram - fe::Matrix<double>::Identity(n, n)).cwiseAbs().maxCoeff()
       << ", phi_0 at point 0 = " << phi(0, 0) << "\n";
  fe::Matrix<double> grad(n, 2 * q.size());
  fe::orthonormal_polynomials<double, 2>(fe::Shape::triangle, 2, fe::PolynomialSpace::total_degree, q.points(), grad, 1);
  cout << "gradient layout: " << grad.rows() << " x " << grad.cols() << "\n";
  fe::Vector<double> x(3);
  x << -1, 0, 1;
  fe::Matrix<double> legendre(4, 3);
  fe::jacobi<double>(3, 0.0, 0.0, x, legendre);
  cout << "Legendre P_0..P_3 at -1, 0, 1:\n" << legendre << "\n";
  fe::Vector<double> points, weights;
  fe::gauss_jacobi<double>(3, 0.0, 0.0, points, weights);
  cout << "Gauss-Legendre, 3 points: " << points.transpose() << " / " << weights.transpose() << "\n";
}

void creation_section() {
  cout << "\n=== creating elements\n";
  const fe::ScalarElement<double, 2> p3(fe::Family::Lagrange, fe::Shape::triangle, 3);
  const fe::HdivElement<double, 2> rt(fe::Family::RT, fe::Shape::triangle, 1);
  const fe::HcurlElement<double, 3> n1(fe::Family::N1_points, fe::Shape::hexahedron, {1, 2, 2}, {fe::NodeFamily::gauss});
  const fe::ScalarElement<double, 2> dg(fe::Family::DG, fe::Shape::quadrangle, 2,
                                        {fe::NodeFamily::standard, fe::PolynomialSpace::total_degree});
  cout << "sizes: P3 " << p3.size() << ", RT1 " << rt.size() << ", N1_points (1,2,2) " << n1.size() << ", DG P2 quad " << dg.size() << "\n";
  const fe::ElementKey key = p3.key();
  cout << "P3 key: nodes equispaced " << (key.options.nodes == fe::NodeFamily::equispaced) << ", space total_degree "
       << (key.options.space == fe::PolynomialSpace::total_degree) << "\n";
  const fe::ElementKey dgp = fe::normalize({fe::Family::DG_points, fe::Shape::triangle, 2, {}});
  cout << "DG_points default nodes equispaced_open: " << (dgp.options.nodes == fe::NodeFamily::equispaced_open) << "\n";
  const fe::ScalarElement<double, 2> from_key(key);
  const fe::ScalarElement<double, 2> copy = p3;
  cout << "same key " << (from_key.key() == p3.key()) << ", shared tables " << (&copy.dof_points() == &p3.dof_points()) << " "
       << (&from_key.dof_points() == &p3.dof_points()) << "\n";
  try {
    const fe::HdivElement<double, 2> wrong(fe::Family::Lagrange, fe::Shape::triangle, 1);
  } catch (const std::invalid_argument& e) {
    cout << "error: " << e.what() << "\n";
  }
  try {
    const fe::ScalarElement<double, 2> wrong(fe::Family::Lagrange, fe::Shape::triangle, 2, {fe::NodeFamily::gauss});
  } catch (const std::invalid_argument& e) {
    cout << "error: " << e.what() << "\n";
  }
}

void dofs_section() {
  cout << "\n=== DOFs\n";
  const fe::ScalarElement<double, 2> q3(fe::Family::Lagrange, fe::Shape::quadrangle, 3);
  cout << "Q3: size " << q3.size() << ", value_size " << q3.value_size() << ", map identity " << (q3.map_type() == fe::MapType::identity) << "\n";
  cout << "vertex 2 " << list(q3.entity_dofs(0, 2)) << ", edge 0 " << list(q3.entity_dofs(1, 0)) << ", edge 2 " << list(q3.entity_dofs(1, 2))
       << ", interior " << list(q3.entity_dofs(2, 0)) << "\n";
  for (int i : q3.entity_dofs(1, 0)) cout << "  DOF " << i << " at " << q3.dof_points().col(i).transpose() << "\n";
  cout << "lexicographic: " << list(q3.lexicographic_order()) << "\n";
  const fe::HdivElement<double, 2> rt(fe::Family::RT_points, fe::Shape::triangle, 1);
  cout << "RT_points 1: vertex 0 owns " << rt.entity_dofs(0, 0).size() << ", edge 0 owns " << list(rt.entity_dofs(1, 0)) << ", interior "
       << list(rt.entity_dofs(2, 0)) << "\n";
  for (int i = 0; i < rt.size(); ++i)
    cout << "  DOF " << i << ": point " << rt.dof_points().col(i).transpose() << ", direction " << rt.dof_directions().col(i).transpose() << "\n";
  const fe::HdivElement<double, 2> rti(fe::Family::RT, fe::Shape::triangle, 1);
  cout << "RT (integral) DOF 0 point " << rti.dof_points().col(0).transpose() << ", DOF 6 point " << rti.dof_points().col(6).transpose()
       << ", interpolation points " << rti.interpolation_points().cols() << "\n";
  try {
    q3.entity_dofs(1, 4);
  } catch (const std::invalid_argument& e) {
    cout << "error: " << e.what() << "\n";
  }
}

void interpolation_section() {
  cout << "\n=== interpolation\n";
  const fe::ScalarElement<double, 2> p3(fe::Family::Lagrange, fe::Shape::triangle, 3);
  const fe::PointMatrix<double, 2>& X = p3.interpolation_points();
  fe::Vector<double> f(X.cols());
  for (Eigen::Index j = 0; j < X.cols(); ++j) f(j) = std::sin(X(0, j)) * X(1, j);
  const fe::Vector<double> dofs = p3.interpolation_matrix() * f;
  const fe::PointMatrix<double, 2> at = Eigen::Vector2d(0.3, 0.4);
  const double value = (p3.bf(at).transpose() * dofs)(0);
  cout << "P3: interpolant at (0.3, 0.4) = " << value << ", exact " << std::sin(0.3) * 0.4 << "\n";
  const fe::HdivElement<double, 2> rt(fe::Family::RT, fe::Shape::triangle, 1);
  const fe::PointMatrix<double, 2>& Y = rt.interpolation_points();
  fe::Vector<double> u(2 * Y.cols());
  for (Eigen::Index j = 0; j < Y.cols(); ++j) u.segment<2>(2 * j) = Eigen::Vector2d(Y(0, j) * Y(0, j), Y(0, j) * Y(1, j));
  const fe::Vector<double> c = rt.interpolation_matrix() * u;
  const fe::Matrix<double> v = rt.bf(at);
  cout << "RT1: " << Y.cols() << " interpolation points; interpolant at (0.3, 0.4) = " << (v.transpose() * c).transpose()
       << ", exact 0.09 0.12; div " << (rt.div_bf(at).transpose() * c)(0) << ", exact " << 3 * 0.3 << "\n";
  cout << "identity check: "
       << (p3.interpolation_matrix() * p3.bf(X).transpose() - fe::Matrix<double>::Identity(p3.size(), p3.size())).cwiseAbs().maxCoeff()
       << "\n";
}

void scalar_section() {
  cout << "\n=== scalar evaluation\n";
  const fe::ScalarElement<double, 2> p2(fe::Family::Lagrange, fe::Shape::triangle, 2);
  fe::PointMatrix<double, 2> x(2, 2);
  x << 0.2, 0.5,  //
      0.3, 0.1;
  const fe::Matrix<double> v = p2.bf(x);
  const fe::Matrix<double> g = p2.grad_bf(x);
  const fe::Matrix<double> dy = p2.partial_bf(1, x);
  const fe::Matrix<double> h = p2.hessian_bf(x);
  const fe::Matrix<double> lap = p2.laplacian_bf(x);
  cout << "sizes " << v.rows() << "x" << v.cols() << ", " << g.rows() << "x" << g.cols() << ", " << dy.rows() << "x" << dy.cols() << ", "
       << h.rows() << "x" << h.cols() << ", " << lap.rows() << "x" << lap.cols() << "\n";
  cout << "sum of the values at each point: " << v.colwise().sum() << "\n";
  cout << "d phi_3 / dy at point 1: " << g(3, 2 * 1 + 1) << " = " << dy(3, 1) << "\n";
  cout << "d2 phi_3 / dx dy at point 0: " << h(3, 4 * 0 + 2 * 0 + 1) << ", laplacian " << lap(3, 0) << " = " << h(3, 0) + h(3, 3) << "\n";
  const auto& q = fe::quadrature<double, 2>(fe::Shape::triangle, 4);
  fe::Matrix<double> values(p2.size(), q.size()), gradients(p2.size(), 2 * q.size());
  p2.bf(q.points(), values);
  p2.grad_bf(q.points(), gradients);
  fe::Matrix<double> mass = fe::Matrix<double>::Zero(p2.size(), p2.size());
  fe::Matrix<double> stiffness = fe::Matrix<double>::Zero(p2.size(), p2.size());
  for (int k = 0; k < q.size(); ++k) {
    const double w = q.weights()(k);
    mass.noalias() += w * values.col(k) * values.col(k).transpose();
    const auto grad_k = gradients.middleCols(2 * k, 2);
    stiffness.noalias() += w * grad_k * grad_k.transpose();
  }
  cout << "mass: sum " << mass.sum() << "; stiffness: max |row sum| " << stiffness.rowwise().sum().cwiseAbs().maxCoeff() << "\n";
  std::vector<double> coords = {0.2, 0.3, 0.5, 0.1};
  Eigen::Map<const fe::PointMatrix<double, 2>> pts(coords.data(), 2, 2);
  fe::Matrix<double> mapped(p2.size(), 2);
  p2.bf(pts, mapped);
  cout << "Map input gives the same values: " << (mapped - v).cwiseAbs().maxCoeff() << "\n";
  fe::Matrix<double> big = fe::Matrix<double>::Zero(p2.size(), 10);
  p2.bf(x, big.middleCols(4, 2));
  cout << "written into columns 4-5: " << (big.middleCols(4, 2) - v).cwiseAbs().maxCoeff() << "\n";
}

void vector_section() {
  cout << "\n=== vector elements\n";
  const fe::HdivElement<double, 2> rt(fe::Family::RT, fe::Shape::triangle, 0);
  const fe::HcurlElement<double, 3> ned(fe::Family::N1, fe::Shape::tetrahedron, 0);
  const fe::PointMatrix<double, 2> x = Eigen::Vector2d(0.25, 0.25);
  const fe::Matrix<double> u = rt.bf(x);
  const fe::Matrix<double> div = rt.div_bf(x);
  cout << "RT0 at (0.25, 0.25):\n" << u << "\ndivergences " << div.transpose() << "\n";
  cout << "RT0 DOF directions (scaled normals):\n" << rt.dof_directions() << "\n";
  const fe::PointMatrix<double, 3> y = Eigen::Vector3d(0.1, 0.2, 0.3);
  const fe::Matrix<double> curl = ned.curl_bf(y);
  cout << "N1_0 tetrahedron: bf " << ned.bf(y).rows() << "x" << ned.bf(y).cols() << ", curl " << curl.rows() << "x" << curl.cols()
       << ", curl of function 0: " << curl.row(0) << "\n";
  cout << "map types: RT contravariant " << (rt.map_type() == fe::MapType::contravariant_piola) << ", N1 covariant "
       << (ned.map_type() == fe::MapType::covariant_piola) << "\n";
  const fe::PointMatrix<double, 2>& X = rt.interpolation_points();
  fe::Vector<double> f(2 * X.cols());
  for (Eigen::Index j = 0; j < X.cols(); ++j) f.segment<2>(2 * j) = Eigen::Vector2d(1, 2);
  cout << "DOFs of u = (1, 2): " << (rt.interpolation_matrix() * f).transpose() << "\n";
}

void traces_section() {
  cout << "\n=== traces\n";
  const fe::ScalarElement<double, 2> p3(fe::Family::Lagrange, fe::Shape::triangle, 3);
  const fe::Trace& t = p3.trace(1, 0);
  std::string dofs;
  for (int i : t.dofs) dofs += std::to_string(i) + " ";
  cout << "trace on edge 0: Lagrange line " << (t.element.family == fe::Family::Lagrange) << (t.element.shape == fe::Shape::line)
       << ", order " << t.element.orders[0] << ", dofs " << dofs << "; owned " << list(p3.entity_dofs(1, 0)) << "\n";
  const fe::ScalarElement<double, 1> line(t.element);
  const auto& tri = fe::reference_element<double, 2>(fe::Shape::triangle);
  const auto& edge = tri.entity_map<1>(0);
  fe::PointMatrix<double, 1> s(1, 3);
  s << 0.1, 0.5, 0.8;
  fe::PointMatrix<double, 2> x(2, 3);
  for (int j = 0; j < 3; ++j) x.col(j) = edge.origin + edge.jacobian * s.col(j);
  fe::Matrix<double> volume = p3.bf(x);
  const fe::Matrix<double> restricted = line.bf(s);
  double err = 0;
  for (std::size_t k = 0; k < t.dofs.size(); ++k) {
    err = std::max(err, (volume.row(t.dofs[k]) - restricted.row(static_cast<Eigen::Index>(k))).cwiseAbs().maxCoeff());
    volume.row(t.dofs[k]).setZero();
  }
  cout << "restriction error " << err << ", other functions " << volume.cwiseAbs().maxCoeff() << "\n";
  const fe::HdivElement<double, 3> bdm(fe::Family::BDM_points, fe::Shape::hexahedron, 2);
  const fe::ElementKey face = bdm.trace(2, 0).element;
  cout << "BDM_points hexahedron face: DG_points " << (face.family == fe::Family::DG_points) << ", padua "
       << (face.options.nodes == fe::NodeFamily::padua) << ", " << bdm.trace(2, 0).dofs.size() << " DOFs\n";
  const fe::HcurlElement<double, 3> n2(fe::Family::N2, fe::Shape::tetrahedron, 2);
  cout << "N2 tetrahedron: edge trace DG " << (n2.trace(1, 0).element.family == fe::Family::DG) << ", face trace N2 "
       << (n2.trace(2, 0).element.family == fe::Family::N2) << "\n";
}

void transformation_section() {
  cout << "\n=== dof_transformation\n";
  const fe::ScalarElement<double, 2> p3(fe::Family::Lagrange, fe::Shape::triangle, 3);
  cout << "P3 edge, orientation 1:\n" << p3.dof_transformation(1, 0, 1) << "\n";
  const fe::HcurlElement<double, 2> n1(fe::Family::N1, fe::Shape::triangle, 1);
  cout << "N1_1 edge, orientation 1:\n" << n1.dof_transformation(1, 0, 1) << "\n";
  const auto& tri = fe::reference_element<double, 2>(fe::Shape::triangle);
  const fe::Index cell_a[3] = {0, 1, 2}, cell_b[3] = {3, 2, 1};
  fe::PointMatrix<double, 2> va(2, 3), vb(2, 3);
  va << 0, 1, 0, 0, 0, 1;
  vb << 1, 0, 1, 1, 1, 0;
  const auto physical = [](const fe::PointMatrix<double, 2>& v, const fe::PointMatrix<double, 2>& xi) {
    fe::PointMatrix<double, 2> out(2, xi.cols());
    for (Eigen::Index j = 0; j < xi.cols(); ++j) out.col(j) = v.col(0) + (v.col(1) - v.col(0)) * xi(0, j) + (v.col(2) - v.col(0)) * xi(1, j);
    return out;
  };
  const auto side = [&](const fe::Index* cell, const fe::PointMatrix<double, 2>& v) {
    const fe::Indices ev = tri.entity_vertices(1, 0);
    const fe::Index global[2] = {cell[ev[0]], cell[ev[1]]};
    const int o = fe::orientation(fe::Shape::line, global);
    const fe::Indices owned = p3.entity_dofs(1, 0);
    fe::PointMatrix<double, 2> xi(2, owned.size());
    for (int a = 0; a < owned.size(); ++a) xi.col(a) = p3.dof_points().col(owned[a]);
    const fe::PointMatrix<double, 2> nodes = physical(v, xi);
    const fe::Matrix<double>& T = p3.dof_transformation(1, 0, o);
    cout << "orientation " << o << ", owned DOF points (cell order):\n" << nodes << "\n";
    return fe::Matrix<double>(T * nodes.transpose());
  };
  const fe::Matrix<double> a = side(cell_a, va), b = side(cell_b, vb);
  cout << "canonical order, cell A:\n" << a << "\ncanonical order, cell B:\n" << b << "\n";
}

void conversion_section() {
  cout << "\n=== dof_conversion\n";
  const fe::ScalarElement<double, 2> quad(fe::Family::Lagrange, fe::Shape::quadrangle, 3, {fe::NodeFamily::gauss_lobatto});
  const fe::Matrix<double> C = quad.dof_conversion(1, 0, fe::NodeFamily::equispaced);
  const fe::Trace& t = quad.trace(1, 0);
  cout << "C: " << C.rows() << " x " << C.cols() << ", trace dofs " << t.dofs.size() << "\n";
  const fe::PointMatrix<double, 2>& X = quad.interpolation_points();
  fe::Vector<double> f(X.cols());
  for (Eigen::Index j = 0; j < X.cols(); ++j) f(j) = std::pow(X(0, j), 3);
  const fe::Vector<double> u = quad.interpolation_matrix() * f;
  fe::Vector<double> on_closure(static_cast<Eigen::Index>(t.dofs.size()));
  for (std::size_t k = 0; k < t.dofs.size(); ++k) on_closure(static_cast<Eigen::Index>(k)) = u(t.dofs[k]);
  cout << "equally spaced edge DOFs: " << (C * on_closure).transpose() << " (x^3 at 1/3, 2/3: " << 1.0 / 27 << " " << 8.0 / 27 << ")\n";
}

void derivative_section() {
  cout << "\n=== derivative_matrix\n";
  const fe::ScalarElement<double, 2> p2(fe::Family::Lagrange, fe::Shape::triangle, 2);
  const fe::HcurlElement<double, 2> n1(fe::Family::N1, fe::Shape::triangle, 1);
  const fe::Matrix<double> G = fe::derivative_matrix(p2, n1);
  const fe::Vector<double> c = fe::Vector<double>::LinSpaced(p2.size(), 1.0, 2.0);
  const fe::PointMatrix<double, 2> x = Eigen::Vector2d(0.3, 0.2);
  const fe::Vector<double> grad_u = p2.grad_bf(x).transpose() * c;
  const fe::Vector<double> from_n1 = n1.bf(x).transpose() * (G * c);
  cout << "G " << G.rows() << " x " << G.cols() << ", grad u " << grad_u.transpose() << " = " << from_n1.transpose() << "\n";
  const fe::ScalarElement<double, 2> dg(fe::Family::DG, fe::Shape::triangle, 1);
  cout << "curl grad = " << (fe::derivative_matrix(n1, dg) * G).cwiseAbs().maxCoeff() << "\n";
  try {
    fe::derivative_matrix(fe::ScalarElement<double, 2>(fe::Family::Lagrange, fe::Shape::quadrangle, 2),
                          fe::HcurlElement<double, 2>(fe::Family::N2, fe::Shape::quadrangle, 1));
  } catch (const std::invalid_argument& e) {
    cout << "error: " << e.what() << "\n";
  }
  const fe::ScalarElement<double, 2> s(fe::Family::Serendipity, fe::Shape::quadrangle, 2);
  const fe::HcurlElement<double, 2> n2(fe::Family::N2, fe::Shape::quadrangle, 1);
  const fe::Matrix<double> Gs = fe::derivative_matrix(s, n2);
  cout << "serendipity 2 -> N2 1: " << Gs.rows() << " x " << Gs.cols() << "\n";
}

void warnings_section() {
  cout << "\n=== warnings\n";
  fe::set_warning_handler([](std::string_view message) { cout << "[my handler] " << message << "\n"; });
  fe::warn("test message");
  fe::set_warning_handler({});
  fe::warn("not shown");
  fe::set_warning_handler([](std::string_view message) { std::cerr << message << "\n"; });
}

int main() {
  cout.precision(6);
  cout << std::unitbuf;
  types_section();
  reference_section();
  orientation_section();
  quadrature_section();
  polynomials_section();
  creation_section();
  dofs_section();
  interpolation_section();
  scalar_section();
  vector_section();
  traces_section();
  transformation_section();
  conversion_section();
  derivative_section();
  warnings_section();
}
