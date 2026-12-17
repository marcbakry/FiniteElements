# Tutorial 5: Stokes, as one matrix and as blocks

The Stokes problem is

$$
-\Delta u + \nabla p = f, \qquad \operatorname{div} u = 0 \quad \text{in } \Omega, \qquad u = 0 \quad \text{on } \partial\Omega,
$$

on the unit square $\Omega$. The exact solution is

$$
u = \begin{pmatrix} \pi \sin^2(\pi x) \sin(2 \pi y) \\ -\pi \sin(2 \pi x) \sin^2(\pi y) \end{pmatrix}, \qquad
p = \cos(\pi x) \cos(\pi y).
$$

The velocity is divergence-free and zero on the boundary, and the pressure has zero mean. The function `force` writes $f = -\Delta u + \nabla p$.

The weak form is the following. The velocity $u$ vanishes on the boundary, and

$$
\int_\Omega \nabla u : \nabla v - \int_\Omega p \operatorname{div} v - \int_\Omega q \operatorname{div} u = \int_\Omega f \cdot v
$$

for every velocity $v$ that vanishes on the boundary and every pressure $q$. This is the Stokes problem of the section [Storages and blocks](../../assembly/storages.md), here in Taylor-Hood $P_2$-$P_1$. The velocity is zero on the whole boundary. The pressure is defined up to a constant, so it is fixed at its first DOF, at the corner (0, 0), to its exact value. The system is solved first as one matrix, with a direct solver:

```cpp
const fe::FunctionSpace<double, 2> p2(mesh, fe::Family::Lagrange, 2), p1(mesh, fe::Family::Lagrange, 1);
const fe::ProductSpace<double, 2> th({{&p2, 2}, {&p1, 1}});  // field 0: the velocity; field 1: the pressure

// grad u : grad v - p div v - q div u = f . v
auto a = fe::bilinear_form<double>(th, th, 6);
a.add(0, fe::Operator::grad, 0, fe::Operator::grad, mesh)
    .add(0, fe::Operator::div, 1, fe::Operator::value, mesh, -1.0)
    .add(1, fe::Operator::value, 0, fe::Operator::div, mesh, -1.0);
auto l = fe::linear_form<double>(th, 6);
l.add(0, fe::Operator::value, mesh, force);

// u = 0 on the boundary, and p exact at its first DOF, the corner (0, 0)
fe::AffineConstraints<double> constraints(th.num_dofs());
fe::constrain_trace(constraints, th, 0, fe::all_copies);
const Eigen::Vector2d corner = p1.dof_points().col(0);
constraints.constrain(th.dof(1, 0, 0), std::cos(pi * corner.x()) * std::cos(pi * corner.y()));
constraints.close();

// One matrix, for a direct solver
Eigen::SparseMatrix<double> A;
fe::Matrix<double> B;
fe::assemble(a, l, constraints, fe::ConstraintMethod::reduction, A, B);
const Eigen::SparseLU<Eigen::SparseMatrix<double>> lu(A);
const fe::Vector<double> x = fe::expand(constraints, lu.solve(B));

const double u_l2 = fe::error_norm(th, x, 0, fe::Operator::value, mesh, velocity, 8);
const double p_l2 = fe::error_norm(th, x, 1, fe::Operator::value, mesh, pressure, 8);
// orders 2.99, 2.98 and 2.99 for u, and 3.22, 2.48 and 2.08 for p, in L2
```

The orders tend to 3 for the velocity and 2 for the pressure, the orders of Taylor-Hood in $L^2$. On the finest mesh, the errors are $1.67 \times 10^{-4}$ and $1.67 \times 10^{-3}$.

The blocks of the reduced system serve the solvers that work field by field. Here, the conjugate gradient solves the system of the Schur complement of the pressure,

$$
S = D K^{-1} G,
$$

where $K$ is the block of the velocity, $G$ the block of the gradient (velocity rows, pressure columns) and $D$ that of the divergence. The mass matrix $Q$ of the pressure preconditions $S$. It is the block (1, 1) of a second form, assembled with the same constraints, so that its rows are the free pressures too:

```cpp
std::vector<Eigen::SparseMatrix<double>> blocks;
fe::Matrix<double> F;
fe::assemble(a, l, constraints, fe::ConstraintMethod::reduction, blocks, F);
auto mass = fe::bilinear_form<double>(th, th, 2);
mass.add(1, fe::Operator::value, 1, fe::Operator::value, mesh);
std::vector<Eigen::SparseMatrix<double>> mass_blocks;
fe::assemble(mass, constraints, fe::ConstraintMethod::reduction, mass_blocks);
const Eigen::SparseMatrix<double>&K = blocks[0], &G = blocks[1], &D = blocks[2];
const fe::Index nu = K.rows(), np = D.rows();
const fe::Vector<double> f = F.col(0).head(nu), g = F.col(0).tail(np);
const Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> velocity_solver(K), Q(mass_blocks[3]);
fe::Vector<double> p = fe::Vector<double>::Zero(np);
fe::Vector<double> r = D * velocity_solver.solve(f) - g;  // S p = D K^-1 f - g, with p = 0 first
fe::Vector<double> z = Q.solve(r), d = z;
double rz = r.dot(z);
const double stop = 1e-24 * r.squaredNorm();
int steps = 0;
while (r.squaredNorm() > stop) {
  const fe::Vector<double> Sd = D * velocity_solver.solve(G * d);
  const double alpha = rz / d.dot(Sd);
  p += alpha * d;
  r -= alpha * Sd;
  z = Q.solve(r);
  const double next = r.dot(z);
  d = z + (next / rz) * d;
  rz = next;
  ++steps;
}
fe::Vector<double> free(nu + np);
free << velocity_solver.solve(f - G * p), p;  // the velocity from the first equation
const fe::Vector<double> y = fe::expand(constraints, free);
// 18, 26, 29 and 31 iterations; y differs from x by 3.09e-09 at most
```

The right sides $F$ have the rows of the reduced system, the free velocities first and then the free pressures, as the blocks do. With the mass matrix, the number of iterations depends little on the mesh. The two solutions differ by $3.1 \times 10^{-9}$ at most, on the finest mesh: this is a rounding error of the two solvers on a system whose pressure is fixed at one point, far below the error of the discretisation.
