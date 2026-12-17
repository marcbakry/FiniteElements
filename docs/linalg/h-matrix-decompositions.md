# Decompositions of H-matrices

`fe::Decomposition<Scalar>(std::move(H), kind, options)` computes the factors of an H-matrix as an H-matrix: H-LU, H-Cholesky or H-$LDL^T$. The interface is the one of the section [Decompositions, files and GMRES](decompositions.md), with the same three factorizations, the same `solve` and the same files. The products between the blocks are truncated during the computation, so the factors are approximate, and `options.hierarchical.tolerance` sets their accuracy.

This tolerance is yours to choose, independently of the one of the matrix, and it leads to two uses: a direct solver at a fine tolerance, and a preconditioner of GMRES at a coarse one.

```cpp
// The H-LU of a copy of the H-matrix H, at the tolerance of H itself, 1e-5: a direct solver.
const fe::Decomposition<C> lu(H.copy(), fe::Factorization::lu, options);
solution = exact;  // A 1, whose solution is 1
lu.solve(solution, options.threads);
// H-LU at 1e-5: error below 1e-5: true

// This matrix is complex symmetric: the H-LDL^T is faster than the H-LU. At a coarse tolerance, it preconditions GMRES.
fe::MatrixOptions coarse = options;
coarse.hierarchical.tolerance = 1e-2;
const fe::Decomposition<C> M(H.copy(), fe::Factorization::ldlt, coarse);
solution.setZero();
const auto preconditioned = fe::gmres(H, exact, solution, &M, iterations);
// GMRES to 1e-8: 7 iterations alone, 3 with the H-LDL^T at 1e-2
```

## The matrix

The rows and the columns must have the same cluster tree, otherwise the constructor throws `std::invalid_argument`. The matrix moves into the decomposition, whose factors take its place, in RAM or on disk. GMRES needs the matrix too, so pass a copy in this case. The decomposition keeps the blocks of the matrix: of `options`, it reads `threads`, the budget of `memory`, and the `tolerance` and `max_rank` of `hierarchical`, which bounds the ranks of the factors. Cholesky and $LDL^T$ read the lower triangle only, in the order of the clusters, and release the blocks above it. They take a little more than half the time of LU.

## The choice of the tolerance

The error of a solution is at most about the tolerance times the condition number of the matrix. For a direct solver, take the tolerance of the matrix, or a finer one when the matrix is badly conditioned. When GMRES finishes the work, a tolerance between $10^{-1}$ and $10^{-2}$ is usually the fastest for a few right sides. With many right sides, a finer one saves iterations on each of them. The section [H-matrices of operators](../bem/h-matrices.md) gives measures on boundary operators.

## The pivots

LU exchanges rows inside the dense blocks of the diagonal only, those of the leaves of the cluster tree, and nothing is exchanged between two leaves. The matrices of the Galerkin methods work well in this way, and so do those with a dominant diagonal. A block of the diagonal that is singular throws `std::runtime_error`, as does one that is not positive definite with Cholesky, and the message names a row of this block. Larger leaves leave more freedom to the pivots.

## The solves

`solve(B, threads)` takes any number of right sides. One right side goes through the blocks in order, and gains only about 1.5 from 8 threads. Several right sides are shared among the threads, so that 8 of them take 1.5 to 3 times the time of one. The factors have the same bits for any number of threads. The solutions may differ in their last bits with the number of threads, since this number decides how the columns are grouped.

## Block matrices

A block matrix whose unknowns have clusters is factorised as one H-matrix. The clusters of the unknowns $k$, those of row block $k$ and of column block $k$, are those of the hierarchical blocks of this row and this column, which must all have the same cluster tree. Where there is no such block, `set_clusters(k, tree)` gives them, and without clusters the unknowns $k$ stay together. The other blocks are cut along the clusters of their rows and columns. The parts of the dense blocks and of the blocks of the user are dense. A zero block that receives products becomes hierarchical when its rows and its columns both have clusters, and dense otherwise.

The blocks of a system often have different units, and then entries of very different sizes. Keep one block per unknown in this case: each block has its own accuracy, whereas a single H-matrix of the whole system truncates the small entries relative to the large ones, where a low-rank block contains both.

```cpp
// 20 more unknowns coupled to those of the surface: [H B^T; B D], with dense blocks beside the H-matrix.
fe::BlockMatrix<C> K({n, 20}, {n, 20});
K.put(0, 0, std::move(H));
K.put(0, 1, fe::DenseMatrix<C>(B.transpose()));  // B: 20 x n random entries
K.put(1, 0, fe::DenseMatrix<C>(std::move(B)));
K.put(1, 1, fe::DenseMatrix<C>(std::move(D)));   // D: n times the identity
const fe::Matrix<C> ones = fe::Matrix<C>::Ones(n + 20, 1);
fe::Matrix<C> b(n + 20, 1);
K.multiply(1, ones, 0, b, options.threads);
const fe::Decomposition<C> blocks(std::move(K), fe::Factorization::ldlt, options);  // one H-matrix for all the blocks
blocks.solve(b, options.threads);
// block matrix: error below 1e-5: true
```

The unknowns without clusters make one dense block on the diagonal, which a single thread factorises. This suits a few unknowns, such as the 20 ones above. From about a thousand, give them clusters, so that all the threads share the work. LU then exchanges rows inside the leaves of these clusters only.

## Sparse blocks

A sparse block, such as the matrix of finite elements in a volume, needs the clusters of its rows and of its columns. The decomposition then cuts it as an H-matrix: a part without entries takes no memory, the other parts between close clusters are dense copies of their entries, and those between distant clusters, which are rare, are compressed to the tolerance. The points of the clusters are those of the unknowns. `FunctionSpace::dof_points()` gives them for a space of module 3.

```cpp
// The Laplacian L of a grid of 8000 points x, and a kernel between the 400 points of one side: [L B^T; B H], L and B sparse.
const auto grid = std::make_shared<const fe::ClusterTree<double>>(x, options.clusters);
fe::BlockMatrix<double> K({points, side}, {points, side});
K.put(0, 0, std::move(L));                                          // sparse, by move
K.put(0, 1, Eigen::SparseMatrix<double>(B.transpose()));
K.put(1, 0, std::move(B));
K.put(1, 1, fe::HMatrix<double>(square, square, kernel, options));  // brings the clusters of the second unknowns
K.set_clusters(0, grid);                                            // those of the first ones, for the decomposition
K.multiply(1, ones, 0, b, options.threads);                         // the sparse blocks as they are
const fe::Decomposition<double> M(K.copy(), fe::Factorization::ldlt, coarse);  // coarse: a tolerance of 1e-2
const auto result = fe::gmres(K, b, y, &M, iterations);
// GMRES to 1e-8: 295 iterations alone, 3 with the H-LDL^T at 1e-2; error below 1e-6: true
```

Without clusters, a sparse block becomes a dense one, whatever its number of entries. The factors of a sparse matrix are not sparse: they fill the dense blocks between the close clusters, and these blocks count as full when the decomposition decides between RAM and disk.

The next table gives the time of H-$LDL^T$ on 8 threads for the Laplacian minus $k^2$ on a grid of the unit cube, coupled to the kernel $e^{i k r} / r$ between the points of its surface, with $k = 3$ and leaves of 64. The last column takes a sparse $LDL^T$ of Eigen for the grid, then the Schur complement on the surface.

| Unknowns: grid + surface | 1e-2 | Factors at 1e-2 | 1e-5 | Sparse $LDL^T$ and Schur complement |
|---|---|---|---|---|
| 13,824 + 3,176 | 0.9 s | 0.16 GB | 2.4 s | 4.1 s |
| 46,656 + 7,352 | 3.6 s | 0.58 GB | 14 s | 77 s |
| 110,592 + 13,256 | 11 s | 1.6 GB | 44 s | stopped before its end |

With the decomposition at $10^{-2}$, GMRES reaches $10^{-8}$ in 7 or 8 iterations. At $10^{-5}$, the error of the solution is about $10^{-4}$, and GMRES needs 2 iterations.

The section [Coupling with finite elements](../bem/fem-coupling.md) couples finite elements and boundary elements in this way. Some limits remain. A zero block on the diagonal throws `std::runtime_error`, so a saddle point problem needs another form. The clusters come from the points and not from the pattern of the matrix, so a sparse matrix whose entries link distant points loses the gain.

## On disk

The blocks on disk stay there. The decomposition keeps those that it reads several times in a cache of half the budget, and its factors have the same bits as in RAM. For 16,386 unknowns and 0.56 GB of blocks, a budget of a fifth of this size takes 20 % more time than in RAM, and a budget of a twentieth takes 2.3 times the time in RAM. A solve reads the factors from the file again, for all its right sides together: 8 of them took 0.45 s here, and 0.06 s in RAM.
