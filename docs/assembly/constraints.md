# Constraints during assembly

The [affine constraints](../constraints/index.md) can be applied while the local matrices are added, rather than to the assembled system. Each entry of a local matrix is then condensed at once: an entry in the row or the column of a constrained unknown goes to the rows and the columns of its masters, and the values $g$ of the constraints go to the right sides. The matrix of the forms is never built, so the memory holds only the system that is solved. Two functions of `fe/assembly/assemble.hpp` take the constraints and a method:

```cpp
fe::assemble(a, l, constraints, method, A, B, options);  // the matrix and its right sides
fe::assemble(a, constraints, method, A, options);        // the matrix alone, for homogeneous constraints
```

The method is a `fe::ConstraintMethod`. With `fe::ConstraintMethod::reduction`, $A$ and $B$ are those of `fe::reduce` and `fe::reduce_rhs` ([Solving by reduction](../constraints/reduction.md)), $C^H A C$ and $C^H (B - A g)$, whose rows and columns are the free unknowns, free unknown $r$ being `constraints.free_dofs()[r]`.

With `fe::ConstraintMethod::elimination`, they are those of `fe::eliminate` ([Solving by elimination](../constraints/elimination.md)): the size and the numbering of the space are kept, the row and the column of each constrained unknown $i$ hold only its diagonal entry $d_i$, and $B_i$ is $d_i g_i$.

The constraints must be closed and must have one unknown per DOF of the space of the forms. The bilinear form has the same space for its test and its trial functions, so the system is square, and the linear form is on that space. The options, the storages, the threads and the two passes for forms of different degrees are those of the previous sections, from [A Poisson problem](poisson.md) to [Threads](threads.md).

The [first Poisson problem](poisson.md) of this module is solved by both methods, with its forms and its constraints:

```cpp
Eigen::SparseMatrix<double> Ar;
fe::Matrix<double> Br;
fe::assemble(a, l, constraints, fe::ConstraintMethod::reduction, Ar, Br);  // 121 x 121, 1573 entries
const Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> reduced(Ar);
const fe::Matrix<double> u = fe::expand(constraints, reduced.solve(Br));

Eigen::SparseMatrix<double> Ae;
fe::Matrix<double> Be;
fe::assemble(a, l, constraints, fe::ConstraintMethod::elimination, Ae, Be);  // 169 x 169, 1621 entries
const Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> eliminated(Ae);
fe::Matrix<double> v = eliminated.solve(Be);
fe::distribute(constraints, v);  // the share of the masters: nothing here, since no constraint has one
// the largest differences with the interpolated exact solution: 3.2e-15 for u and for v
```

Both systems are those of module 4 applied to the matrix and the right side of this [first problem](poisson.md), within $4.4 \times 10^{-16}$. An empty sparse storage gets the pattern of the condensed system: the couplings of the unknowns of each cell after condensation, which include those that the masters create, and, for the elimination, the diagonal entry of every constrained unknown. A constrained row or column of `Ae` therefore holds one entry, while `fe::eliminate` keeps the entries that it clears as explicit zeros. `Ae` has 1621 entries, the 1573 of the reduced matrix and the diagonal entries of the 48 constrained unknowns, while the matrix of module 4 keeps the 2569 entries of the matrix of the forms.

Every [storage](storages.md) can receive a constrained system. A filled sparse matrix or map must hold the entries of the condensed system, and a first call into an empty `Eigen::SparseMatrix` gives that pattern.

Blocks are those of the fields in the numbering of the output, so with the reduction each block has the free unknowns of its fields. The Stokes problem of the section [Storages and blocks](storages.md) has its velocity given on the boundary and its pressure set to zero at the origin, `corner` being the unknown of the pressure there:

```cpp
fe::AffineConstraints<double> walls(product.num_dofs());
fe::constrain_trace(walls, product, velocity, fe::all_copies, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> g) {
  g.row(0) = x.row(1).cwiseProduct(x.row(1));  // u_x = y^2
  g.row(1) = x.row(0).cwiseProduct(x.row(0));  // u_y = x^2
});
walls.constrain(corner, 0.0);  // p(0, 0) = 0
walls.close();

std::vector<Eigen::SparseMatrix<double>> blocks;  // (velocity, velocity), (velocity, pressure), ...
fe::Matrix<double> F;
fe::assemble(stokes, load, walls, fe::ConstraintMethod::reduction, blocks, F);
// blocks of 98 x 98 (1620 entries), 98 x 24 (438), 24 x 98 (438) and 24 x 24 (130); F has 122 rows
```

The velocity has 162 DOFs, 64 of them on the boundary, and the pressure has 25 DOFs, one of them constrained, so the blocks have 98 and 24 rows and $F$ has 122 rows. The four blocks are those of the reduced matrix assembled into an `Eigen::SparseMatrix`, to the bit, and the block of the pressures holds explicit zeros, as in the section [Storages and blocks](storages.md).

## The diagonal of the elimination

The diagonal $d_i$ of a constrained unknown $i$ is the sum of the entries $(i, i)$ of the local matrices of the call, which is $A_{ii}$. Where it is zero, $d_i$ is the mean of the moduli of the non-zero diagonal entries of the call, 1 if there is none, as `fe::eliminate` does. The equation of the pressure of Stokes has no diagonal term, so the constrained pressure at the corner gets the mean of the diagonal of the velocity:

```cpp
Eigen::SparseMatrix<double> E;
fe::Matrix<double> H;
fe::assemble(stokes, load, walls, fe::ConstraintMethod::elimination, E, H);
const Eigen::SparseLU<Eigen::SparseMatrix<double>> lu(E);
fe::Matrix<double> x = lu.solve(H);
fe::distribute(walls, x);
// E.coeff(corner, corner) = 3.95, and the error is 1.9e-12
```

## Several calls

Several calls into the same storage add up, as without constraints. With the reduction, the sum is the system of the sum of the forms, exactly. With the elimination, each call adds its own $d_i$, and $d_i g_i$ to the right sides, so the sum equals one call on the sum of the forms as long as no call replaces a zero diagonal by the mean.

The solution does not depend on the diagonal anyway, since the row of a constrained unknown says $d_i x_i = d_i g_i$ and its column is cleared: a call that replaces a zero diagonal only changes the conditioning. A call whose constraints have values $g$ must receive the right sides, since it adds its share of the lifting $-A g$. A matrix without a load, such as the terms of a second form, is therefore assembled with a linear form without terms, `fe::linear_form<double>(V, degree)`, and the same right sides.

## The matrix alone

The function without right sides does not use the values $g$, so it suits homogeneous constraints and eigenvalue problems. The reduction is the method of eigenvalue problems, since the elimination adds an eigenvalue $d_i(K) / d_i(M)$ for each constrained unknown ([Choosing a method](../constraints/choosing.md)). Here are the eigenvalues of the Laplacian on the unit square with $u = 0$ on the boundary, in $P_2$ on the square cut into $8 \times 8$ pairs of triangles:

```cpp
fe::AffineConstraints<double> zero(V.num_dofs());  // V: P2, 289 DOFs
fe::constrain_trace(zero, V, [](fe::PointsIn<double, 2>, fe::MatrixOut<double> g) { g.setZero(); });
zero.close();
fe::Matrix<double> K, M;
fe::assemble(stiffness, zero, fe::ConstraintMethod::reduction, K);  // 225 x 225
fe::assemble(mass, zero, fe::ConstraintMethod::reduction, M);
const Eigen::GeneralizedSelfAdjointEigenSolver<fe::Matrix<double>> dirichlet(K, M);
// the two lowest eigenvalues: 19.7436 and 49.388, with the relative errors 2.3e-4 and 8.1e-4
```

The two lowest eigenvalues of the continuous problem are $2 \pi^2 = 19.739$ and $5 \pi^2 = 49.348$, the second one double.

## Complex scalars

With complex scalars, the rows take the conjugates of the coefficients, as in the section [Complex scalars](../constraints/complex.md), so a Hermitian form gives a Hermitian system. The Floquet-Bloch conditions

$$
u(x + 1, y) = e^{i \theta_x} u(x, y), \qquad u(x, y + 1) = e^{i \theta_y} u(x, y)
$$

are two periodic conditions with complex factors, on the sides coloured as in the section [Constraints from a function space](../constraints/function-space.md). The forms are the stiffness and the mass with `Scalar` = `std::complex<double>`:

```cpp
using Complex = std::complex<double>;
const double theta_x = 0.7, theta_y = 0.4;
fe::AffineConstraints<Complex> bloch(V.num_dofs());
fe::constrain_periodic(bloch, V, {2}, {4}, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> y) {
  y = x;
  y.row(0).array() -= 1;  // x = 1 onto x = 0
}, std::polar(1.0, theta_x));
fe::constrain_periodic(bloch, V, {3}, {1}, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> y) {
  y = x;
  y.row(1).array() -= 1;  // y = 1 onto y = 0
}, std::polar(1.0, theta_y));
bloch.close();
fe::Matrix<Complex> Kb, Mb;
fe::assemble(complex_stiffness, bloch, fe::ConstraintMethod::reduction, Kb);  // 256 x 256, Hermitian
fe::assemble(complex_mass, bloch, fe::ConstraintMethod::reduction, Mb);
const Eigen::GeneralizedSelfAdjointEigenSolver<fe::Matrix<Complex>> waves(Kb, Mb);
// the two lowest eigenvalues: 0.65 and 31.3401, with the relative errors 4.1e-7 and 2.6e-4
```

The matrix `Kb` differs from its adjoint by $4.4 \times 10^{-16}$. The lowest eigenvalue of the continuous problem is $\theta_x^2 + \theta_y^2 = 0.65$, that of the Bloch wave $e^{i (\theta_x x + \theta_y y)}$, and the next one is $(\theta_x - 2 \pi)^2 + \theta_y^2 = 31.33$.

## Threads and errors

The entries are condensed where the buffers of the threads are added, in the order of the cells, so the result is the same for any number of threads, to the bit. The function throws `std::invalid_argument`, before it writes anything, if the constraints are not closed, if they do not have one unknown per DOF of the space, and for the errors of the storages and the right sides of the section [Storages and blocks](storages.md). The constraints of the Stokes product with the forms of the Poisson problem give:

```cpp
fe::assemble(a, l, walls, fe::ConstraintMethod::reduction, wrong, none);  // walls: the 187 unknowns of Stokes
// throws "fe: assemble: the constraints have 187 unknowns, and the spaces of the forms have 169 and 169 DOFs", and
// writes nothing
```
