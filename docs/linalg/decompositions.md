# 39.4 Decompositions, files and GMRES

## Decompositions

`fe::Decomposition<Scalar>` holds the factors of a square matrix: LU with partial pivoting (`fe::Factorization::lu`, any matrix), Cholesky (`cholesky`, $A = L L^H$, Hermitian positive definite matrices) or $LDL^T$ (`ldlt`, $A = L D L^T$ without pivoting). $LDL^T$ is meant for the complex symmetric matrices ($A^T = A$, not Hermitian) of the Galerkin methods for Helmholtz and Maxwell, to which Cholesky does not apply, and it serves real symmetric matrices too. Cholesky and $LDL^T$ read the lower triangle only.

The matrix is moved into the decomposition, and its storage, in RAM or on disk, becomes that of the factors, so a decomposition takes no memory of its own. To keep the matrix, pass a copy (`A.copy()`).

```cpp
// Two right sides, whose solutions are known: x = 1 and x = (0, 1, 2, ...); a is A of section 39.3 in an Eigen matrix.
fe::MatrixOptions options;
options.threads = 0;
options.tile = 256;  // panels of 256 columns
fe::Decomposition<double> cholesky(fe::DenseMatrix<double>(fe::Matrix<double>(a)), fe::Factorization::cholesky,
                                   options);  // the matrix is moved in, and becomes the factors
fe::Matrix<double> x = b;
cholesky.solve(x, 0);  // both columns at once
// Cholesky: relative error below 1e-10

const fe::Decomposition<double> lu(fe::DenseMatrix<double>(fe::Matrix<double>(general)), fe::Factorization::lu, options);
const fe::Decomposition<C> ldlt(fe::DenseMatrix<C>(fe::Matrix<C>(symmetric)), fe::Factorization::ldlt, options);
// LU and LDL^T: relative errors below 1e-10: true

// On disk: the same algorithm on panels read from the file and written back, with the same bits.
fe::DenseMatrix<double> on_disk(n, n, disk);  // disk: MemoryOptions with Residence::out_of_core
on_disk.add(0, 0, a);
options.memory.budget = 4 * n * 256 * sizeof(double);  // two working panels and two in RAM out of four
const fe::Decomposition<double> from_disk(std::move(on_disk), fe::Factorization::cholesky, options);
fe::Matrix<double> w = b;
from_disk.solve(w, 0);
// on disk, the same bits as in RAM: true
```

The decomposition works on panels of `options.tile` columns. Each panel is updated by the panels on its left and then factorised, by a recursion whose operations are matrix products and triangular solves, run in parallel by pieces of rows or columns. LU pivots over whole columns. The interchanges are applied to the panels on the right as the factorization goes, and kept for the solves; the panels on the left are not rewritten.

On disk, the algorithm is the same, on panels read from the file and written back. Two panels of $n \times \mathtt{tile}$ entries must fit in the budget of `options.memory`, and the first panels that fit in the rest of it stay in RAM, since every later panel reads them. The decomposition of a matrix on disk therefore gives the same bits as the decomposition of the same matrix in RAM with the same tile, and the factors stay where the matrix was.

`solve(B, threads)` replaces $B$ with $A^{-1} B$, in place, with any number of columns, all solved together by matrix-matrix operations. `size()` and `kind()` tell the size and the factorization. A zero pivot (LU and $LDL^T$) and a pivot that is not positive (Cholesky) throw `std::runtime_error` and name the column; a matrix that is not square throws `std::invalid_argument`. On disk, two panels that do not fit in the budget throw `std::runtime_error` and suggest a smaller tile.

On the machine of the tests (8 cores and 16 hardware threads), the LU of a double matrix of size 4000 takes as long on one thread as Eigen's `PartialPivLU`, 3 to 6 seconds as the laptop is cool or warm, and 1.2 to 1.8 seconds on 8 threads, about three to four times less. On disk, with panels of 512 columns and two of its eight panels kept in RAM besides the two working ones, it takes about twice as long as in RAM.

## Files

`save(file)` writes everything needed to rebuild a dense matrix or a decomposition to one file: a header (the format version, the kind, the scalar, the sizes and the factorization), the structure (the width of the panels and the interchanges), and the data, out-of-core data included, copied piece by piece. The files are little-endian and readable on Windows, Linux and macOS. `fe::file_info(file)` reads the header, so that a program that does not know what a file holds can call the right `load`.

```cpp
from_disk.save(folder / "cholesky.fe");
const fe::FileInfo info = fe::file_info(folder / "cholesky.fe");
// the file holds a decomposition: true, of doubles: true, 1000 x 1000, Cholesky: true
const fe::Decomposition<double> loaded = fe::Decomposition<double>::load(folder / "cholesky.fe");
```

`fe::FileInfo` has the members `kind` (`fe::StoredKind::dense`, `hierarchical`, `block` or `decomposition`), `scalar` (`fe::ScalarKind::float32`, `float64`, `complex64` or `complex128`), `rows`, `cols`, `factorization` and `version`. `load(file, memory)` rebuilds the object in RAM or on disk as the budget of the reading program decides, and the factors of a decomposition keep their first panels in RAM within it. A file of another kind or scalar, of another program, or of a later version throws `std::invalid_argument`, and a missing or truncated file throws `std::runtime_error`.

## GMRES

`fe::gmres(A, B, X, M, options)` solves $A X = B$ by restarted [GMRES](../getting-started/references.md#linear-algebra), preconditioned on the right by the decomposition $M$ when it is not null. $A$ is a dense matrix, an H-matrix, a block matrix or a generator (through its `apply`). $X$ holds the initial guesses and receives the solutions.

Each column has its own Krylov space, and the columns that have not converged share each product with $A$ and each solve with $M$, so the products are matrix-matrix ones. A zero column of $B$ gets the solution 0. The function returns one `fe::GmresResult` per column: the iterations, the relative residual $|b - A x| / |b|$ computed at the end, and whether it reached the tolerance.

`fe::GmresOptions` has the tolerance ($10^{-8}$), the number of Krylov vectors per cycle (`restart`, 50), the largest number of iterations (`max_iterations`, 1000), and the threads of the products and solves (`threads`, 1).

Two uses combine it with a decomposition. In the first, $M$ decomposes an approximation of $A$ that is cheaper to decompose, such as an H-LU at a coarse tolerance ([section 39.7](h-matrix-decompositions.md)), and GMRES reaches the accuracy of $A$ in a few iterations. In the second, $M$ decomposes $A$ itself, and a few iterations refine the solutions of $M$, which are the initial guesses.

```cpp
// A Helmholtz matrix between 800 points of a circle of radius 1: A_ij = exp(i k r) / (4 pi r), A_ii = 1, k = 10.
const fe::DenseMatrix<C> matrix(A);
fe::Matrix<C> b(n, 3);  // three right sides: plane waves exp(i k x . d) from three directions d
fe::GmresOptions gmres_options;
gmres_options.tolerance = 1e-10;
fe::Matrix<C> x = fe::Matrix<C>::Zero(n, 3);
const std::vector<fe::GmresResult> plain = fe::gmres(matrix, b, x, nullptr, gmres_options);

// Preconditioned by the decomposition of an approximation: the matrix with every entry perturbed by about 0.1 %, as
// a decomposition at a coarse tolerance would be (an H-LU at 1e-3, section 39.7).
const fe::Decomposition<C> M(fe::DenseMatrix<C>(std::move(approximation)), fe::Factorization::ldlt);
fe::Matrix<C> y = fe::Matrix<C>::Zero(n, 3);
const std::vector<fe::GmresResult> preconditioned = fe::gmres(matrix, b, y, &M, gmres_options);
// iterations without preconditioner: 16, with it: 4, converged: true, residual below 1e-10
```

The decomposition of the approximation takes the iterations from 16 to 4, and GMRES still reaches the accuracy of the matrix itself, since its residuals are those of $A$. The matrix of this example is circulant, since its points are evenly spaced on the circle, so a right side of ones would be one of its eigenvectors, which GMRES solves in one iteration; plane waves have many Fourier modes and make a fair test.
