# Products without a matrix

The functions `fe::apply` and `fe::diagonal` of `fe/assembly/matrix_free.hpp`, included by `fe/fe.hpp`, give the product of the matrix of a bilinear form with vectors, and its diagonal, without storing the matrix. The function `apply` visits the cells and facets that the terms of the form reach, as `assemble` does, and adds the local product of each to the output instead of adding its local matrix to a storage. On each cell, the values of the spaces are placed at the points of the rules as for the assembly, with the same Jacobians, Piola transforms, normals and engineering shears. For a term written with operators,

$$
\int (A_{\text{test}} \, v)^T \, K \, (A_{\text{trial}} \, u),
$$

the local product is computed at the points without the local matrix. The trial operator is applied to the entries of $X$ at the DOFs of the cell, the result is multiplied by the weight and by $K$ at each point, and the test operator is applied to it.

A kernel fills its local matrix, as in the assembly, and its product with those entries is added. Every term of the sections from [A Poisson problem](poisson.md) to [Integration meshes](integration-meshes.md) applies, on the mesh of the spaces and on derived meshes, with products of spaces and complex scalars.

The functions keep nothing between two calls, so the values of the cells are computed again at each product. They are the following.

- `apply(a, X, Y, options)` adds $A X$ to $Y$, $A$ being the matrix that `assemble(a, A)` builds. $X$ has one row per DOF of the trial space and $Y$ one row per DOF of the test space, with the same number of columns. The spaces may live on different meshes, as for `assemble(a, A)`.
- `apply(a, constraints, X, Y, options)` adds $C^H A C X$ to $Y$, the matrix of the free unknowns that `assemble(a, constraints, fe::ConstraintMethod::reduction, A)` builds ([Constraints during assembly](constraints.md)). $X$ and $Y$ have one row per free unknown, free unknown $r$ being `constraints.free_dofs()[r]`. On each cell, a constrained DOF takes the combination of its masters, without its value $g$, and a constrained row goes to its masters, times the conjugates of their coefficients. The values $g$ are therefore not used, and the product is linear in $X$.
- `diagonal(a, d, options)` adds the diagonal of $A$ to $d$, one entry per DOF, and `diagonal(a, constraints, d, options)` adds the diagonal of $C^H A C$, one entry per free unknown. The test and the trial spaces of the form must be the same object.
- `assemble(a, l, constraints, method, B, options)`, of `fe/assembly/assemble.hpp`, gives the right sides of the constrained system without its matrix: the $B$ that `assemble(a, l, constraints, method, A, B)` gives, to the bit, which is $C^H (L - A g)$ for the reduction. $B$ is sized when it is empty and added to otherwise.

The functions add to $Y$, $d$ and $B$, as `assemble` adds to its storage, so $Y$ must be set to zero first when only $A X$ is wanted, and several forms can add their products to the same vector. $X$, $Y$ and $d$ are views, so a vector, a matrix, a column, or a block of a vector or of a matrix is passed without copy, and `Scalar` comes from the form alone. A row of a matrix, whose entries are not contiguous, is copied when it is $X$ and refused at compile time when it is $Y$. $X$ and $Y$ must not overlap.

With constraints, the test and the trial spaces of the form have the same type, and the constraints must be closed and have one unknown per DOF of each, as for `assemble` with constraints.

## A solve without the matrix

The [first Poisson problem](poisson.md) is solved here on the square cut into $16 \times 16$ pairs of triangles, with its forms $a$ and $l$, its constraints and $P_3$, which gives 2401 DOFs and 2209 free unknowns. The conjugate gradient with a Jacobi preconditioner needs the right side of the free unknowns, the diagonal and a product per iteration:

```cpp
const fe::Index n = static_cast<fe::Index>(constraints.free_dofs().size());  // 2209 free unknowns

fe::Matrix<double> rhs;  // C^T (L - A g), n x 1: the right side of the free unknowns
fe::assemble(a, l, constraints, fe::ConstraintMethod::reduction, rhs);
fe::Vector<double> d = fe::Vector<double>::Zero(n);
fe::diagonal(a, constraints, d);  // the diagonal of C^T A C

fe::Vector<double> x = fe::Vector<double>::Zero(n), r = rhs.col(0), z = r.cwiseQuotient(d), p = z, q(n);
double rz = r.dot(z);
while (r.norm() > 1e-12 * rhs.norm()) {
  q.setZero();
  fe::apply(a, constraints, p, q);  // q = C^T A C p
  const double alpha = rz / p.dot(q);
  x += alpha * p;
  r -= alpha * q;
  z = r.cwiseQuotient(d);
  const double next = r.dot(z);
  p = z + (next / rz) * p;
  rz = next;
}
const fe::Vector<double> u = fe::expand(constraints, x);  // every unknown, the values g included
// 264 iterations; the largest difference with the interpolated exact solution: 7.9e-12
```

The right side and the diagonal are those of `assemble(a, l, constraints, fe::ConstraintMethod::reduction, Ar, Br)` of the section [Constraints during assembly](constraints.md), to the bit, and $x$ differs from the direct solve of that system by $7.8 \times 10^{-12}$, the order of the tolerance of the iterations. The conjugate gradient is written by hand, as in [tutorial 5](../tutorials/finite-elements/stokes.md), since Eigen's iterative solvers take a matrix.

The diagonal is computed from the local matrices, at about the cost of an assembly, so it is computed once per solve. With constraints, it includes the entries of the local matrices between two DOFs that the constraints combine into one free unknown, as the assembly does. The right sides alone follow the passes of the overload with the matrix and discard its entries.

When the constraints have no value $g$, the lifting $-A g$ is zero, so the local matrices are not computed and the right sides cost the linear form alone. With values, the lifting comes from the local matrices, at about the cost of an assembly without its storage.

## Other products

A product needed once, such as an energy or a residual, costs less than an assembly. Several columns are applied in one pass, with the values of the cells computed once for all of them:

```cpp
// The energy u^T A u, and the residual of the conjugate gradient
fe::Vector<double> Au = fe::Vector<double>::Zero(V.num_dofs());
fe::apply(a, u, Au);
const double energy = u.dot(Au);  // 3.13333: the integral of |grad u|^2, 47 / 15, within 1.5e-12
fe::Vector<double> Ax = fe::Vector<double>::Zero(n);
fe::apply(a, constraints, x, Ax);
const double residual = (rhs.col(0) - Ax).norm() / rhs.norm();  // 9.1e-13

// Three columns: the interpolants of 1, whose gradient is 0, of x and of u
fe::Matrix<double> X(V.num_dofs(), 3);
X.col(0).setOnes();
X.col(1) = fe::interpolate(V, [](fe::PointsIn<double, 2> y, fe::MatrixOut<double> v) { v = y.row(0); });
X.col(2) = u;
fe::Matrix<double> Y = fe::Matrix<double>::Zero(V.num_dofs(), 3);
fe::apply(a, X, Y);
// Y differs from A X by 1.2e-16 relative to max |A| |X|, A being the assembled matrix; Y.col(0) is 1.8e-16 at most
```

## Systems

Since `apply` adds and takes blocks, a system is applied form by form, at the offsets of its members. Here is the system of the section [Systems](systems.md) on the same mesh,

$$
\begin{pmatrix} A & B^T \\ B & 0 \end{pmatrix},
$$

with the multiplier in $P_3$ on the boundary (192 DOFs), applied to its solution $s$:

```cpp
fe::Vector<double> y = fe::Vector<double>::Zero(system.num_dofs());  // 2593 unknowns
fe::apply(a, s.segment(system.offset(0), system.size(0)), y.segment(system.offset(0), system.size(0)));   // A u
fe::apply(bt, s.segment(system.offset(1), system.size(1)), y.segment(system.offset(0), system.size(0)));  // B^T lambda
fe::apply(b, s.segment(system.offset(0), system.size(0)), y.segment(system.offset(1), system.size(1)));   // B u
// y differs from S s by 1.1e-16 relative to max |S| |s|, S being the assembled system, and from its right side by
// 1.6e-13 relative to its largest entry, the rounding of the solve
```

## Complex scalars and threads

A complex form applies to complex vectors, and the threads share the cells and facets in rounds, as for the assembly ([Threads](threads.md)). Each thread records its local products, and the records are added in the order of the cells, so the result is the same for any number of threads, to the bit. Here `helmholtz` is the form of the section [Complex scalars](complex.md) on $V$, and $w$ a complex vector:

```cpp
fe::Vector<std::complex<double>> W = fe::Vector<std::complex<double>>::Zero(V.num_dofs());
fe::apply(helmholtz, w, W);  // W differs from H w by 1.2e-16 relative to max |H| |w|, H being the assembled matrix

fe::AssemblyOptions parallel;
parallel.threads = 0;  // every hardware thread
fe::Vector<double> Au_parallel = fe::Vector<double>::Zero(V.num_dofs());
fe::apply(a, u, Au_parallel, parallel);  // the same bits as Au
```

## Times

The times below were measured in Release on a machine with 16 hardware threads, for the Laplacian, `grad` against `grad`, with a rule of degree $2p$, on one thread. A product without the matrix is compared with a product with the assembled sparse matrix and with a refill, an assembly into the pattern of a matrix already built.

- $P_2$ on 524288 triangles, with 1050625 DOFs: a product takes 0.354 s, which is 34 sparse products or 0.67 refill.
- $P_1$ on 1572864 tetrahedra, with 274625 DOFs: a product takes 1.10 s, which is 349 sparse products or 0.94 refill.
- $P_2$ on 196608 tetrahedra, with 274625 DOFs: a product takes 0.250 s, which is 43 sparse products or 0.35 refill.
- $Q_2$ on 32768 hexahedra, with 274625 DOFs: a product takes 0.109 s, which is 8.4 sparse products or 0.13 refill.

The time goes to the values of the cells, the Jacobians and the functions at the points, which the assembly computes too. A product therefore costs about a refill for $P_1$ on tetrahedra, with many small cells, and the gain against the assembly grows with the order. A product of four columns costs from 1 to 2.2 products of one column, 16 threads divide the time by 2.3 to 5, and the diagonal costs from 0.5 to 0.7 refill.

## When to use them

A product without the matrix costs from 8 to 350 sparse products, so an iterative solver that makes many products is faster with an assembled matrix, when the matrix fits in memory. The gain is memory: the functions store nothing proportional to the matrix, while the matrix of $Q_2$ on hexahedra above holds 17.0 million entries, about 200 MB with double values and int indices. The functions therefore serve three cases. The first is a problem whose matrix does not fit in memory, solved by an iterative method. The second is a product needed once, such as a residual, an energy or the load $A u_D$ of a known function. The third is a check of an assembled matrix or of a kernel.

The functions do not keep the values of the cells between two products, which would trade memory for time. They do not use sum factorization, which would make high orders on quadrangles and hexahedra cheaper. They apply the reduction only, since the diagonal of the elimination depends on the whole diagonal of $A$ and its pattern has no use without a matrix. They do not plug into Eigen's iterative solvers, and a linear form, which is already a vector, is assembled by `assemble(l, B)`.

## Errors

The functions throw `std::invalid_argument`, before they write anything, if $X$ or $Y$ does not have the right number of rows, if $X$ and $Y$ do not have the same number of columns, if $X$ and $Y$ overlap, if $d$ does not have one entry per DOF or per free unknown, if the test and trial spaces of `diagonal` are not the same object, if the constraints are not closed or do not have one unknown per DOF of the spaces, if the number of threads is negative, and for an interior facet term on a junction of three cells or more. The right sides alone have the errors of the overload with the matrix. The vector of every DOF, given with the constraints, gives:

```cpp
fe::apply(a, constraints, u, Au);  // u: every DOF
// throws "fe: apply: X has 2401 rows, and the constraints have 2209 free unknowns", and writes nothing
```
