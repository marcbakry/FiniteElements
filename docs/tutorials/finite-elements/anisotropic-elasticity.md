# Tutorial 6: Anisotropic elasticity

An orthotropic material whose axes are $x$, $y$ and $z$ has the Young moduli $E_x = 10$, $E_y = 5$ and $E_z = 2$, the Poisson ratios $\nu_{yz} = 0.25$, $\nu_{xz} = 0.3$ and $\nu_{xy} = 0.2$, and the shear moduli $G_{yz} = 1.5$, $G_{xz} = 2$ and $G_{xy} = 3$. Its stiffness in Voigt notation, in the order of the operator `symmetric_gradient` ([Operators](../../assembly/operators.md)), is the inverse of its compliance:

```cpp
fe::Matrix<double> orthotropic(const Eigen::Vector3d& E, const Eigen::Vector3d& nu, const Eigen::Vector3d& G) {
  fe::Matrix<double> S = fe::Matrix<double>::Zero(6, 6);  // the compliance
  for (int i = 0; i < 3; ++i) {
    S(i, i) = 1 / E(i);
    S(i + 3, i + 3) = 1 / G(i);
  }
  S(1, 2) = S(2, 1) = -nu(0) / E(1);
  S(0, 2) = S(2, 0) = -nu(1) / E(0);
  S(0, 1) = S(1, 0) = -nu(2) / E(0);
  return S.inverse();
}
const fe::Matrix<double> C = orthotropic({10, 5, 2}, {0.25, 0.3, 0.2}, {1.5, 2, 3});
```

The problem is

$$
-\operatorname{div} \sigma = f \quad \text{in the cube } \Omega, \qquad \sigma = C \, \varepsilon(u),
$$

where $\varepsilon(u)$ is the strain in Voigt notation. The displacement $u = (x^2 + y^2, \, y^2 + z^2, \, z^2 + x^2)$ has the strain $\varepsilon = E \mathbf{x}$, $E$ being a constant $6 \times 3$ matrix and $\mathbf{x} = (x, y, z)$, so the stress $\sigma = C E \mathbf{x}$ is linear and the force $f = -\operatorname{div} \sigma$ is a constant vector.

The weak form is the following. The displacement $u$ is given on the face $x = 0$, and

$$
\int_\Omega \varepsilon(v)^T \, C \, \varepsilon(u) = \int_\Omega f \cdot v + \sum_{\text{faces}} \int_{\text{face}} (\sigma n) \cdot v
$$

for every $v$ that vanishes on the face $x = 0$, where the sum runs over the five other faces and $\sigma n$ is the given traction.

The helper `cube(k)` extrudes `square(k, fe::Shape::quadrangle)` along $z$ into $k \times k \times k$ hexahedra ([Meshes from meshes](../../mesh/derived-meshes.md)) and colours the faces of the cube: 1 on $x = 0$, 2 on $x = 1$, 3 on $y = 0$, 4 on $y = 1$, 5 on $z = 0$ and 6 on $z = 1$. The displacement is given on the face $x = 0$, and the five other faces carry the traction $\sigma n$, with one term per face.

The function `traction(n)` returns the function that writes $\sigma n$ at the points of a face of normal $n$, and `exact` writes $u$. The assembly uses the elimination and every hardware thread, and the product numbers the three components of a node together:

```cpp
const fe::Mesh<double, 3> solid = cube(k);  // k = 2, 4 and 8
const fe::DerivedMesh<double, 2, 3> skin = fe::boundary(solid);
const fe::FunctionSpace<double, 3> q(solid, fe::Family::Lagrange, order);  // Q1, then Q2
const fe::ProductSpace<double, 3> u({{&q, 3}}, fe::Numbering::by_node);

auto a = fe::bilinear_form<double>(u, u, 2 * order);
a.add(0, fe::Operator::symmetric_gradient, 0, fe::Operator::symmetric_gradient, solid, C);
auto l = fe::linear_form<double>(u, 2 * order);
l.add(0, fe::Operator::value, solid, f)  // f: a constant matrix of 3 rows
    .add(0, fe::Operator::value, skin, traction({1, 0, 0}), {2})
    .add(0, fe::Operator::value, skin, traction({0, -1, 0}), {3})
    .add(0, fe::Operator::value, skin, traction({0, 1, 0}), {4})
    .add(0, fe::Operator::value, skin, traction({0, 0, -1}), {5})
    .add(0, fe::Operator::value, skin, traction({0, 0, 1}), {6});

fe::AffineConstraints<double> constraints(u.num_dofs());
fe::constrain_trace(constraints, u, 0, fe::all_copies, exact, {1});  // u given on x = 0
constraints.close();
fe::AssemblyOptions parallel;
parallel.threads = 0;  // every hardware thread
Eigen::SparseMatrix<double> A;
fe::Matrix<double> B;
fe::assemble(a, l, constraints, fe::ConstraintMethod::elimination, A, B, parallel);
const Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt(A);
fe::Matrix<double> X = ldlt.solve(B);
fe::distribute(constraints, X);
const double error = fe::error_norm(u, X.col(0), 0, fe::Operator::value, solid, exact, 2 * order + 2);
// Q1: orders 1.98 and 1.99 in L2
// Q2 on 2 x 2 x 2 hexahedra: L2 error 5.36e-15
```

The order of $Q_1$ in $L^2$ is 2, and the error on $8 \times 8 \times 8$ hexahedra is $9.04 \times 10^{-3}$. The displacement is quadratic, so it lies in $Q_2$, which gives it exactly, and its error in $L^2$ is a rounding error. This checks the stiffness in Voigt notation, the strain with its engineering shears and the tractions together, since an error in any of them would show there.
