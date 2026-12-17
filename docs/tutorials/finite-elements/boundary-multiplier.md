# Tutorial 8: A multiplier on the boundary

The multiplier problem of the section [Systems](../../assembly/systems.md) imposes $u = u_D$ on the boundary with a multiplier $\lambda$, here in $P_2$ with the trace of $P_2$ for the multiplier. The weak form is

$$
\begin{aligned}
\int_\Omega \nabla u \cdot \nabla v + \int_{\partial\Omega} \lambda \, v &= \int_\Omega f \, v && \text{for every } v, \\
\int_{\partial\Omega} \mu \, u &= \int_{\partial\Omega} \mu \, u_D && \text{for every } \mu.
\end{aligned}
$$

The exact solution is $u = x^2 y^2 + \sin(\pi x) \sin(\pi y)$, with $f = 2 \pi^2 \sin(\pi x) \sin(\pi y) - 2 (x^2 + y^2)$. It also satisfies

$$
\int_\Omega \nabla u \cdot \nabla v = \int_\Omega f \, v + \int_{\partial\Omega} \frac{\partial u}{\partial n} \, v,
$$

so $\lambda = -\partial u / \partial n$.

The normal derivative of this $u$ is continuous at the four corners, where the outward normal turns. A continuous multiplier can therefore approximate it, while a normal derivative that jumps at a corner would limit the order of $\lambda$. The function `lambda` writes $-\nabla u \cdot n$, with the normal of the side of each point:

```cpp
const fe::FunctionSpace<double, 2> V(mesh, fe::Family::Lagrange, 2);
const fe::FunctionSpace<double, 1, 2> M(gamma.mesh, fe::Family::Lagrange, 2);  // the trace of V
fe::System<double, 2> system;
system.add(V);
system.add(M);

// grad u . grad v + <lambda, v> = (f, v) and <mu, u> = <mu, u_D>
auto a = fe::bilinear_form<double>(V, V, 6);
a.add(fe::Operator::grad, fe::Operator::grad, mesh);
auto b = fe::bilinear_form<double>(M, V, 4);
b.add(fe::Operator::value, fe::Operator::value, gamma);
auto bt = fe::bilinear_form<double>(V, M, 4);
bt.add(fe::Operator::value, fe::Operator::value, gamma);
auto f = fe::linear_form<double>(V, 6);
f.add(fe::Operator::value, mesh, source);
auto g = fe::linear_form<double>(M, 6);
g.add(fe::Operator::value, gamma, exact);

Eigen::SparseMatrix<double> A;
fe::Matrix<double> B;
fe::assemble(system, {a, b, bt}, {f, g}, A, B);
const Eigen::SparseLU<Eigen::SparseMatrix<double>> lu(A);
const fe::Vector<double> x = lu.solve(B);

const double u_l2 = fe::error_norm(V, x.segment(system.offset(0), system.size(0)), fe::Operator::value, mesh,
                                   exact, 8);
const double lambda_l2 = fe::error_norm(M, x.segment(system.offset(1), system.size(1)), fe::Operator::value,
                                        gamma.mesh, lambda, 8);  // on the mesh where M lives
// orders 2.98, 3.00 and 3.00 for u, and 1.90, 1.97 and 1.99 for lambda, in L2
```

The order of $u$ is 3, as with constraints in [tutorial 3](poisson.md). The multiplier is a normal derivative, and it converges one order below $u$, as the gradient does in [tutorial 3](poisson.md). On the finest mesh, the errors are $9.07 \times 10^{-6}$ for $u$ and $8.59 \times 10^{-3}$ for $\lambda$. Each member is read from $x$ through a block at its offset, without copy. The error of $\lambda$ is measured on the boundary mesh, where $M$ lives, so its domain is `gamma.mesh`. The linear form $f$ has the degree of $a$, so it is assembled in the same pass, while $b$, `bt` and $g$ are assembled one after the other ([Systems](../../assembly/systems.md)).
