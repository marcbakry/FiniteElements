# Integration meshes

The mesh given to `add`, called the domain below, is either the mesh of the spaces or a `fe::DerivedMesh` made from it by `fe::boundary` or `fe::entities` ([Meshes from meshes](../mesh/derived-meshes.md)). The derived meshes give the following terms.

- `boundary(mesh)` gives boundary terms. Its cells are the boundary facets, oriented outwards, so its normal is the outward normal of the volume.
- `entities<Dim - 1>(mesh)` gives one-sided terms on every facet. Each facet is integrated once, from the first of its cells, with the normal of the facet in its reference orientation ([Meshes from meshes](../mesh/derived-meshes.md)), whose direction on an interior facet is therefore arbitrary.
- `entities<1>(mesh)` gives wires, such as the edges of a volume mesh, and `entities<0>(mesh)` gives the vertices, where the integral of a function is its value.

The cells of a derived mesh keep the colours of their source entities, so the colours of the boundary facets select parts of the boundary, as the colours of the cells select parts of the mesh.

Each space of a term lives either on the domain itself, such as a space on `gamma.mesh`, or on the mesh that the domain was made from. A space on the source mesh is evaluated in the source cell of each cell of the domain, `link.cell`. When the facet of the source cell has the parametrisation of the cell of the domain, the values are those of the rule of the facet, as for a kernel on the boundary. Otherwise, as on a facet that the boundary reverses to orient it outwards, they are computed at the points that `fe::source_points` maps into the source cell.

The weights of the rule are those of the cells of the domain, and the normal operators use the normal of the cells of the domain (`Mesh::normals`).

The test and the trial spaces may live on different meshes, such as a multiplier on the boundary against a volume space, and the [systems](systems.md) assemble such forms together.

The normal operators, `normal_derivative`, `normal_component` and `tangential_component`, and `curlS` need a normal, so their domain has cells of dimension SpaceDim - 1: a surface, or the boundary or the facets of a volume. On the boundary of a volume, `normal_derivative` is $\nabla v \cdot n$ of the volume function, which is not zero as on a surface, and `curlS` is $\nabla v \times n$, the surface curl of its trace.

The [first Poisson problem](poisson.md) has here the Robin condition

$$
\frac{\partial u}{\partial n} + u = g \quad \text{on } \partial\Omega,
$$

which adds $\int_{\partial\Omega} u \, v$ to the bilinear form and $\int_{\partial\Omega} g \, v$ to the linear form. The sides of the square are coloured 1 to 4 as in the section [Constraints during assembly](constraints.md), and the normal derivative of $u = x^3 + y^2$ is 0 on $y = 0$ and on $x = 0$, 3 on $x = 1$ and 2 on $y = 1$, so $g$ has one term per side:

```cpp
fe::Mesh<double, 2> mesh = square(4, fe::Shape::triangle);
colour_sides(mesh);                                              // 1 on y = 0, 2 on x = 1, 3 on y = 1, 4 on x = 0
const fe::DerivedMesh<double, 1, 2> gamma = fe::boundary(mesh);  // 16 segments, with the colours of the sides
const fe::FunctionSpace<double, 2> V(mesh, fe::Family::Lagrange, 3);
auto a = fe::bilinear_form<double>(V, V, 6);
a.add(fe::Operator::grad, fe::Operator::grad, mesh).add(fe::Operator::value, fe::Operator::value, gamma);
auto l = fe::linear_form<double>(V, 6);
l.add(fe::Operator::value, mesh, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> f) {
  f.row(0) = -6 * x.row(0).array() - 2;
});
// g = du/dn + u, du/dn being 0 on y = 0 and x = 0, 3 x^2 = 3 on x = 1, and 2 y = 2 on y = 1
const double flux[] = {0, 0, 3, 2, 0};  // by colour
for (int side = 1; side <= 4; ++side)
  l.add(fe::Operator::value, gamma, [exact, dn = flux[side]](fe::PointsIn<double, 2> x, fe::MatrixOut<double> g) {
    exact(x, g);
    g.array() += dn;
  }, {side});
Eigen::SparseMatrix<double> A;
fe::Matrix<double> B;
fe::assemble(a, l, A, B);  // 2569 entries in A
const Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt(A);
const fe::Vector<double> u = ldlt.solve(B).col(0);
// the largest difference with the interpolated exact solution: 1.6e-14
```

The degree 6 integrates exactly the products of two $P_3$ functions on the boundary, and the matrix is symmetric and positive definite without constraints, so the solution is exact. The two forms have terms on two domains, the square and its boundary, and one pass over the cells of both gives the matrix and the right side.

## Fluxes

A linear form with `normal_derivative` on the boundary gives the flux of a solution, $\int_{\partial\Omega} \partial u / \partial n$, as a dot product. With one column per side and the colours, the same form gives the flux through each side:

```cpp
auto outflow = fe::linear_form<double>(V, 2, 5);
outflow.add(fe::Operator::normal_derivative, gamma, 1.0);  // column 0: the whole boundary
for (int side = 1; side <= 4; ++side) outflow.add(fe::Operator::normal_derivative, gamma, 1.0, {side}, side);
fe::Matrix<double> F;
fe::assemble(outflow, F);
const fe::Vector<double> fluxes = F.transpose() * u;  // 5, then 5.3e-15, 3, 2 and 9.8e-15
```

The total flux is the integral of the Laplacian of $u$, $6 x + 2$, over the square, which is 5, and the fluxes through the sides are 0, 3, 2 and 0.

## Points

The cells of `entities<0>(mesh)` are the vertices, where a rule has one point of weight 1. A linear form on them gives the values of the test functions at the vertices, so point loads and point evaluations need no kernel:

```cpp
const fe::DerivedMesh<double, 0, 2> vertices = fe::entities<0>(mesh);
auto at_vertices = fe::linear_form<double>(V, 0);
at_vertices.add(fe::Operator::value, vertices, 1.0);
fe::Matrix<double> P;
fe::assemble(at_vertices, P);
const double sum = P.col(0).dot(u);  // the sum of u over the 25 vertices: 17.1875
```

## The mixed Poisson problem

The mixed form of the Poisson problem has the unknowns $\sigma = -\nabla u$ in RT and $u$ in DG. Its equations are

$$
\begin{aligned}
(\sigma, \tau) - (u, \operatorname{div} \tau) &= -\langle u_D, \tau \cdot n \rangle && \text{for every } \tau, \\
(\operatorname{div} \sigma, v) &= (f, v) && \text{for every } v,
\end{aligned}
$$

where $(\cdot, \cdot)$ is the integral of the product over the square and $\langle \cdot, \cdot \rangle$ that over its boundary. The Dirichlet datum $u_D$ therefore enters the linear form through the normal component of the test functions $\tau$ on the boundary. With $u = x^2 + y^2$, $\sigma = -2 \mathbf{x}$, with $\mathbf{x} = (x, y)$, is in $\mathrm{RT}_1$ and $f = -4$:

```cpp
fe::SpaceOptions piola;
piola.l2_piola = true;
const fe::FunctionSpace<double, 2> rt(mesh, fe::Family::RT, 1), dg(mesh, fe::Family::DG, 1, piola);
const fe::ProductSpace<double, 2> mixed({{&rt}, {&dg}});  // field 0: sigma; field 1: u
auto m = fe::bilinear_form<double>(mixed, mixed, 4);
m.add(0, fe::Operator::value, 0, fe::Operator::value, mesh)
    .add(0, fe::Operator::div, 1, fe::Operator::value, mesh, -1.0)
    .add(1, fe::Operator::value, 0, fe::Operator::div, mesh);
auto r = fe::linear_form<double>(mixed, 4);
r.add(1, fe::Operator::value, mesh, -4.0)
    .add(0, fe::Operator::normal_component, gamma, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> g) {
      g.row(0) = -x.colwise().squaredNorm();  // -u_D
    });
Eigen::SparseMatrix<double> M;
fe::Matrix<double> R;
fe::assemble(m, r, M, R);  // 272 unknowns
const Eigen::SparseLU<Eigen::SparseMatrix<double>> lu(M);
const fe::Vector<double> x = lu.solve(R).col(0);
// sigma equals the interpolation of -2 x within 1.8e-15, and u its L2 projection on DG1 within 6.9e-17
```

Since $\sigma$ is in $\mathrm{RT}_1$ and the divergence of $\mathrm{RT}_1$ is $\mathrm{DG}_1$, the discrete $\sigma$ is exact and the discrete $u$ is the $L^2$ projection of $u$ on $\mathrm{DG}_1$, which the example computes apart with the mass matrix of $\mathrm{DG}_1$.

## Errors

Besides the errors of the section [Operators](operators.md), `add` throws `std::invalid_argument` if a space neither lives on the domain nor on a mesh of higher dimension that the domain derives from, if the link of a derived mesh has no local entity per cell (a mesh made by `submesh` is not a domain), and if a cell of the link is not a cell of the mesh of the space. It cannot check that the domain was made from the mesh of the space rather than from another mesh with as many cells, which is a requirement of the user: such a domain gives wrong integrals, or an error of `source_points` during assembly if a cell of the link does not contain the cell of the domain.

The domain must outlive the form, and a temporary domain is refused at compile time. A normal operator on the vertices gives:

```cpp
a.add(fe::Operator::normal_derivative, fe::Operator::value, vertices);
// throws "fe: BilinearForm::add: the operator normal_derivative does not apply to field 0 (1 copy of a space of dimension 2 in dimension 2, integrated on cells of dimension 0): it needs a scalar family without l2_piola, integrated on lines in the plane or surfaces in space"
```

The [kernels](kernels.md) stay on the mesh of the spaces: they cover the cells, the boundary facets and the interior facets, with values on both sides of an interior facet, which a derived mesh does not give.
