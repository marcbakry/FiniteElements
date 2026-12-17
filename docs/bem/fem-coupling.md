# Coupling with finite elements

Boundary elements need a constant medium. Where the medium varies, finite elements in its volume (module 5) and boundary elements on its surface solve the problem together, in one block matrix of module `linalg` whose blocks are sparse or hierarchical. The example is a transparent cube in a fluid, lit by the plane wave $e^{i k z}$. The square of its index of refraction, $m(x)$, grows from 1 on its surface to 2 at its centre.

The three unknowns are $u$ in the volume, its trace $w$ on the surface, and the normal derivative $l$ of the field on the surface, with the normal out of the cube. The equations are those of C. Johnson and J.-C. Nédélec:

$$
\begin{aligned}
(\nabla u, \nabla v) - k^2 (m u, v) - \langle l, v \rangle &= 0, \\
\langle w, q \rangle - \langle u, q \rangle &= 0, \\
\langle (\tfrac12 + K) \, w, p \rangle + \langle V l, p \rangle &= \langle e^{i k z}, p \rangle.
\end{aligned}
$$

- The first equation is that of the finite elements in the cube.
- The second equation makes $w$ the trace of $u$.
- The third equation is that of the boundary elements for the fluid outside, whose normal points into the cube ([Boundary operators and their assembly](boundary-operators.md)). Its right side is the incident wave.

The parentheses are integrals over the cube, and the brackets are integrals over its surface. Module 5 gives the first two lines as sparse matrices, with a `System` of the three spaces ([Systems](../assembly/systems.md)), and module `bem` gives the last one as H-matrices.

```cpp
const fe::DerivedMesh<T, 2, 3> surface = fe::boundary(body);                // body: a cube of 216 hexahedra
const fe::FunctionSpace<T, 3> U(body, fe::Family::Lagrange, 2);             // u
const fe::FunctionSpace<T, 2, 3> W(surface.mesh, fe::Family::Lagrange, 2);  // w
const fe::FunctionSpace<T, 2, 3> L(surface.mesh, fe::Family::DG, 1);        // l
fe::System<T, 3> system;
system.add(U), system.add(W), system.add(L);

// The finite elements, and what couples the spaces on the surface.
const auto value = fe::Operator::value, grad = fe::Operator::grad;
auto a = fe::bilinear_form<C>(U, U, 6);
a.add(grad, grad, body).add(value, value, body, [=](fe::PointsIn<T, 3> x, fe::MatrixOut<C> out) {
  for (fe::Index q = 0; q < x.cols(); ++q)
    out(0, q) = -k * k * (1 + contrast * (1 - 2 * x.col(q).cwiseAbs().maxCoeff()));  // contrast = 1
});
auto c = fe::bilinear_form<C>(U, L, 6);
c.add(value, value, surface, C(-1));
auto t = fe::bilinear_form<C>(W, U, 6);
t.add(value, value, surface, C(-1));
auto m = fe::bilinear_form<C>(W, W, 6);
m.add(value, value, surface.mesh);
auto incident = fe::linear_form<C>(L, 6);
incident.add(value, surface.mesh, [k](fe::PointsIn<T, 3> x, fe::MatrixOut<C> out) {
  for (fe::Index q = 0; q < x.cols(); ++q) out(0, q) = std::polar(1.0, k * x(2, q));
});
std::vector<Eigen::SparseMatrix<C>> sparse;  // 3 x 3 blocks
fe::Matrix<C> b;
fe::assemble(system, {a, c, t, m}, {incident}, sparse, b);

// The boundary elements: the model has the fluid outside (0) and the cube inside (1).
auto K = fe::boundary_operator<C>(model, {{&L}}, {{&W}}), V = fe::boundary_operator<C>(model, {{&L}});
K.add_local(0, value, 0, value, 0.5)
    .add(0, value, 0, value, fe::Side::outside, fe::helmholtz(fe::KernelPart::normal_y));
V.add(0, value, 0, value, fe::Side::outside, fe::helmholtz());
fe::HMatrix<C> HK, HV;
fe::assemble(K, HK, options);
fe::assemble(V, HV, options);

// One block matrix: six blocks are not zero, four of them sparse.
const std::vector<fe::Index> sizes = {U.num_dofs(), W.num_dofs(), L.num_dofs()};
fe::BlockMatrix<C> A(sizes, sizes);
A.put(0, 0, std::move(sparse[0]));
A.put(0, 2, std::move(sparse[2]));
A.put(1, 0, std::move(sparse[3]));
A.put(1, 1, std::move(sparse[4]));
A.put(2, 1, std::move(HK));  // brings the clusters of w and of l
A.put(2, 2, std::move(HV));
A.set_clusters(0, std::make_shared<const fe::ClusterTree<T>>(U.dof_points(), options.clusters));

fe::MatrixOptions coarse = options;
coarse.hierarchical.tolerance = 1e-2;
const fe::Decomposition<C> M(A.copy(), fe::Factorization::lu, coarse);
fe::Matrix<C> x = fe::Matrix<C>::Zero(A.rows(), 1);  // u, then w, then l
const auto result = fe::gmres(A, b, x, &M, iterations);
// 2197 + 866 + 864 unknowns, 10 iterations to 1e-8; the wave changes by 31 % in the cube
```

A cube without contrast, $m = 1$, checks the coupling: the wave must cross it unchanged, and it does within $3.1 \times 10^{-4}$, in the norm of the vector of its values. The unknowns of each field are those of its block, so `x.col(0).head(U.num_dofs())` is the field in the cube.

Four points matter.

- The order of the blocks is that of the elimination, and no row is exchanged between blocks. The three diagonal blocks must stay invertible. The finite element matrix alone is singular at the frequencies where the cube resonates with a rigid wall, such as $k = \pi$ without contrast. GMRES makes up for it here: it needs 5 to 15 iterations for every $k$ tried from 3.1 to 5.6, the resonances included.
- The equation of the fluid has no unique solution at the resonances of the inside with $u = 0$ on the surface, as the direct equations of the [ready-made formulations](formulations.md). At the first of them, $k = 5.44$, the error of the cube without contrast is $5.6 \times 10^{-3}$, against $1.5 \times 10^{-3}$ around it. A large body has many of these frequencies, and needs the combination of Burton and Miller with the normal derivative of the equation.
- The right side of `fe::assemble` has the rows of the whole system, so the loads of every field go into the same matrix.
- `fe::assemble(op, A, formats, options)` adds into the blocks that an operator reaches and leaves the others, sparse ones included. It throws `std::invalid_argument` where the operator has terms on a sparse block.
