# 36.5 The mixed Poisson problem

The mixed form of $-\Delta u = f$, with $u = 0$ on the boundary, seeks $\sigma = -\nabla u$ in an $H(\mathrm{div})$ space and $u$ in an $L^2$ space, such that

$$
\begin{aligned}
\int_\Omega \left( \sigma \cdot \tau - u \operatorname{div} \tau \right) &= 0 && \text{for every } \tau, \\
-\int_\Omega \operatorname{div} \sigma \, v &= -\int_\Omega f \, v && \text{for every } v.
\end{aligned}
$$

The boundary condition $u = 0$ is natural here. It would enter the first equation as the integral of $-u \, \tau \cdot n$ over the boundary, which vanishes. The pair $\mathrm{RT}_1 \times \mathrm{DG}_1$ on triangles converges at order 2 for $u$ in $L^2$. The fields have one copy each, so the numbering does not matter, and `div_bf()` gives the divergence of the RT functions:

```cpp
const fe::FunctionSpace<double, 2> rt(mesh, fe::Family::RT, 1);
const fe::FunctionSpace<double, 2> dg(mesh, fe::Family::DG, 1);
const fe::ProductSpace<double, 2> product({{&rt, 1}, {&dg, 1}});  // sigma, then u
const int sigma = 0, u = 1;
// ... for each cell, after values.reinit(c, fe::quadrature<double, 2>(fe::Shape::triangle, 6)):
const fe::CellValues<double, 2>& s = values.field(sigma);
const fe::CellValues<double, 2>& v = values.field(u);
const int n = s.size(), m = v.size(), ru = values.row(u);
const auto S = s.bf();      // n x 2 at each point: the vector functions
const auto D = s.div_bf();  // n x 1: their divergence
const auto V = v.bf();      // m x 1
K.setZero(values.size(), values.size());
for (int q = 0; q < s.num_points(); ++q) {
  const double w = s.weights()(q);
  const double f = 2 * pi * pi * exact(s.points()(0, q), s.points()(1, q));
  K.topLeftCorner(n, n) += w * S[q] * S[q].transpose();  // sigma . tau
  K.block(0, ru, n, m) -= w * D[q] * V[q].transpose();    // -u div(tau)
  K.block(ru, 0, m, n) -= w * V[q] * D[q].transpose();    // -v div(sigma)
  for (int i = 0; i < m; ++i) b(values.dofs()[ru + i]) -= w * f * V[q](i, 0);
}
scatter(K, values.dofs(), entries);
```

With the exact solution $u = \sin(\pi x) \sin(\pi y)$ and $f = 2 \pi^2 u$, the system is solved by a sparse LU factorization without constraints. The $L^2$ error of $u$ is $4.95 \times 10^{-3}$ on the square cut into $2 \times 8 \times 8$ triangles and $1.24 \times 10^{-3}$ on $2 \times 16 \times 16$ triangles, so the rate is 1.99.
