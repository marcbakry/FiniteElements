# Solving by reduction

The functions of `fe/constraints/linear_system.hpp` apply closed constraints to a system. The first method, the reduction, builds the system of the free unknowns. It has three functions:

- `reduce(constraints, A)` returns $C^T A C$, the matrix of the free unknowns.
- `reduce_rhs(constraints, A, B)` returns $C^T (B - A g)$, the right sides of the free unknowns. The term $A g$ moves the known values to the right side. The matrix $A$ is the original one, and it is read only when some value $g_i$ is not zero.
- `expand(constraints, Xr)` returns $C X_r + g$, every unknown from the free ones. This is the full solution, which you can write to a file or pass to the functions of module 3.

The matrix $A$ and the right sides $B$ are left unchanged. Multiplying by $C^T$ on the left adds the equation of each constrained unknown to the equations of its masters, which is what the variational form requires, whether $A$ is symmetric or not. For a Dirichlet condition, which has no master, it simply drops the equation of the constrained unknown. With complex scalars, $C^T$ becomes the conjugate transpose $C^H$ in this section and the following ones, as the section [Complex scalars](complex.md) explains. For real scalars the two are the same.

The example solves $-u'' = f$ on $[0, 1]$ by finite differences on 5 nodes, with $u(0) = 1$ and $u(1) = 3$, for two right sides at once:

```cpp
const double h = 0.25;
fe::Matrix<double> A = fe::Matrix<double>::Zero(5, 5);  // every row is (-1, 2, -1) / h^2, the end rows included
for (int i = 0; i < 5; ++i) {
  A(i, i) = 2 / (h * h);
  if (i > 0) A(i, i - 1) = -1 / (h * h);
  if (i < 4) A(i, i + 1) = -1 / (h * h);
}
fe::Matrix<double> B(5, 2);  // two right sides: f = 0 and f = 1
B.col(0).setZero();
B.col(1).setOnes();
fe::AffineConstraints<double> ends(5);
ends.constrain(0, 1.0);  // u(0) = 1
ends.constrain(4, 3.0);  // u(1) = 3
ends.close();

const fe::Matrix<double> Ar = fe::reduce(ends, A);        // 3 x 3, the unknowns x_1, x_2 and x_3
const fe::Matrix<double> Br = fe::reduce_rhs(ends, A, B);  // 3 x 2
const fe::Matrix<double> X = fe::expand(ends, Ar.partialPivLu().solve(Br));  // 5 x 2, every unknown
// Ar.row(1) = (-16, 32, -16)
// Br.col(0) = (16, 0, 48) and Br.col(1) = (17, 1, 49): the values of u(0) and u(1) moved to the right side
// X.col(0) = (1, 1.5, 2, 2.5, 3): the straight line through the two values
// X.col(1) = (1, 1.59375, 2.125, 2.59375, 3): f = 1 adds x (1 - x) / 2
```

`reduce_rhs` and `expand` also have versions that write into storage you provide, `reduce_rhs(constraints, A, B, Br)` and `expand(constraints, Xr, X)`. The output must have the right size ($\mathtt{num\_free} \times k$ and $\mathtt{num\_dofs} \times k$), and it must not overlap the input. A block of a larger matrix is accepted.

The reduced system is smaller, and no artificial value enters it, so its conditioning and its eigenvalues are those of the problem. When $A$ is symmetric, $C^T A C$ is symmetric too, and it is positive definite when $A$ is positive definite. Its rows and columns are numbered like the free unknowns, so `free_dofs` gives the unknown behind each of them.
