# H-matrices of operators

A dense matrix of 50,000 complex unknowns takes 40 GB. The H-matrix of the same operator ([H-matrices](../linalg/h-matrices.md)) takes 1 to 3 GB, and its assembly time grows almost like the number of unknowns. `fe::assemble` fills an `fe::HMatrix` like any other storage:

```cpp
// The rigid sphere of the post-processing example: the same system in an H-matrix, solved by GMRES.
options.hierarchical.tolerance = 1e-5;
options.clusters.leaf_size = 32;
fe::HMatrix<C> H;  // empty: the operator builds its cluster tree
fe::assemble(acoustics.op(), H, options);
fe::Matrix<C> b, y;
acoustics.right_sides(b);
y.setZero(b.rows(), b.cols());
fe::GmresOptions iterations;
iterations.tolerance = 1e-6;
iterations.threads = 0;
const auto results = fe::gmres(H, b, y, nullptr, iterations);
// GMRES converged: true, difference with the dense LU below 1e-4: true
```

## The trees

The whole operator goes into one H-matrix, with every field in one cluster tree. The point of a function is the centre of its support, and its radius the half-size of this support, so every field works in this way: any finite element, several copies, the currents of several interfaces, and the functions of a basis such as the loops and stars. `options.clusters` holds the criteria of the trees, and `options.clusters.leaf_size` the largest size of their leaves, which you choose. The default of 64 gives the fastest assembly, and leaves of 32 take up to a fifth less memory for a tenth more time. A filled H-matrix must have the trees that the operator builds with the same options, and the sum is truncated to the tolerance. A function whose support spreads over the whole surface, such as a global loop, keeps its leaf dense, which only matters when there are many of them.

## The assembly

The entries of the H-matrix are those of the dense matrix, with the same rules for every pair of cells. The dense blocks are computed whole. The low-rank blocks come from ACA+ on these entries, which asks the operator for one row or one column of the block at a time, and for a few entries that check them.

So every operator works in this way, whatever its kernel, its product, its fields and their bases, and the blocks of a kernel of the user too. The tests compare the H-matrices with the dense matrices for the operators of acoustics, electromagnetism and elastostatics, in 2D and 3D, on meshes of orders 1 to 4. They also compare each low-rank block with the exact one. Every block is within the tolerance, and the error of the whole matrices is 3 to 100 times below it.

## Symmetric operators

The single layer, the hypersingular operator, the operators $T$ and $K$ of electromagnetism and the displacements of elastostatics have symmetric matrices. The assembly recognizes them from their terms: the same fields on both sides, and terms that are the transposes of each other, such as $\partial G / \partial n_x$ in a block and $\partial G / \partial n_y$ in the block across the diagonal. It then computes half of the blocks, and half of the integrals of the close cells.

You have nothing to ask for, and the assembly does not read `options.hierarchical.symmetric`. A double layer alone, or a combination such as $K + i V$, is not symmetric and takes about twice as long.

In a block matrix, each block between the same fields has its own symmetry: the four blocks of PMCHWT are symmetric one by one, while the whole system is not.

The default rules of the cells have an accuracy of about $10^{-4}$, so a tolerance below $10^{-5}$ costs memory without making the solution better. `LowRank::svd` computes every entry of the blocks, for checks.

## Kernels that decay

When every kernel of the operator decays, in a conductor for example, the blocks between two clusters are zero as soon as $e^{-\text{decay} \times \text{distance}}$ is below the tolerance, and nothing is computed for them. `options.hierarchical.negligible` gives them a tolerance of their own.

## Hierarchical blocks

A block matrix may mix the formats, one per block. Each field then has its own cluster tree. `fe::block_generator(op, test, trial)` gives a block of an operator as a generator of module `linalg`, or the whole operator without its last arguments. It serves to build an H-matrix on trees of the user, or to keep a block in a block matrix without storing it, which computes its entries again at each product.

```cpp
// One block per field, each in its format, and a block kept as a generator.
fe::BlockMatrix<C> blocks;
fe::assemble(acoustics.op(), blocks, {fe::Format::hierarchical}, options);
fe::BlockMatrix<C> kept({blocks.rows()}, {blocks.cols()});
kept.put(0, 0, fe::block_generator(acoustics.op(), 0, 0));
// hierarchical block: true, the products agree to 1e-5: true
```

The new hierarchical blocks are built one after the other, and each goes to RAM or to disk with what the others left of the budget.

## Solving

The decompositions of H-matrices ([Decompositions of H-matrices](../linalg/h-matrix-decompositions.md)) solve these systems directly, or precondition GMRES. The matrix of a first-kind equation such as the EFIE is badly conditioned, and GMRES alone needs hundreds of iterations.

```cpp
// A coarse H-LU as a preconditioner.
fe::MatrixOptions coarse = options;
coarse.hierarchical.tolerance = 1e-2;
const fe::Decomposition<C> M(H.copy(), fe::Factorization::lu, coarse);
y.setZero();
const auto preconditioned = fe::gmres(H, b, y, &M, iterations);
// GMRES: 15 iterations alone, 1 with an H-LU at 1e-2
```

Symmetric operators have an H-$LDL^T$, which takes 0.5 to 0.7 times the time of the H-LU. The single layer of Laplace and the displacements of elastostatics are positive definite in 3D, and have an H-Cholesky.

For PMCHWT, assemble into a block matrix with hierarchical blocks rather than into one H-matrix. The electric and magnetic currents have different units, and the norms of their blocks go from $10^{4}$ down to $10^{-1}$. On five spheres of glass, with a tolerance of $10^{-3}$, the error was 2.5 % with one H-matrix, and 0.01 % with a block matrix.

The following table gives the time of the decomposition, the error of its solution relative to the exact one, the time of a solve with 1 and 8 right sides, and the number of iterations of GMRES to $10^{-6}$ for 8 right sides, with their total time. The operators are those of waves on the unit sphere, with about 6 cells per wavelength, an H-matrix at $10^{-4}$, leaves of 64 and 8 threads.

| Operator | Tolerance | Decomposition | Error | Solve: 1, 8 | GMRES |
|---|---|---|---|---|---|
| EFIE, $\mathrm{RT}_0$, 49,152 unknowns, $LDL^T$ | 1e-1 | 6.6 s | 1e-1 | 0.12 s, 0.20 s | 13, 7.2 s |
| | 1e-2 | 12 s | 2e-2 | 0.13 s, 0.30 s | 4, 3.0 s |
| | 1e-3 | 20 s | 3e-3 | 0.15 s, 0.36 s | 2, 2.1 s |
| | 1e-4 | 33 s | 3e-4 | 0.18 s, 0.51 s | 2, 2.4 s |
| the same, LU | 1e-1 | 9.9 s | 1e-1 | 0.13 s, 0.20 s | 13, 7.1 s |
| | 1e-4 | 62 s | 3e-4 | 0.18 s, 0.52 s | 2, 2.4 s |
| $\tfrac12 + K - i k V$, $P_1$, 16,386 unknowns, LU | 1e-1 | 1.7 s | 2e-2 | 0.04 s, 0.05 s | 7, 0.9 s |
| | 1e-2 | 2.8 s | 2e-3 | 0.04 s, 0.06 s | 3, 0.6 s |
| | 1e-4 | 6.5 s | 4e-5 | 0.05 s, 0.07 s | 2, 0.4 s |

For comparison, the dense LU of 12,288 complex unknowns takes 80 s on the same machine, and that of 49,152 unknowns would need 39 GB. The decomposition takes less time than the assembly of the matrix, except the LU at $10^{-4}$.

## Cost

The following table compares the two formats for the Helmholtz kernel with $k = 4$ on the unit sphere, with curved triangles of order 2, a tolerance of $10^{-4}$, leaves of 32, and 8 threads on the machine of the tests.

| Operator | Unknowns | Dense: time, memory | H-matrix: time, memory | Product |
|---|---|---|---|---|
| single layer, $P_0$ | 2,048 | 1.0 s, 0.07 GB | 0.6 s, 0.03 GB | 1 ms |
| | 8,192 | 6.2 s, 1.1 GB | 2.6 s, 0.18 GB | 7 ms |
| | 32,768 | 17 GB | 11 s, 0.87 GB | 35 ms |
| single layer, $P_1$ | 4,098 | 7.5 s, 0.27 GB | 5.6 s, 0.08 GB | 4 ms |
| | 16,386 | 4.3 GB | 25 s, 0.43 GB | 19 ms |
| operator T of the EFIE, $\mathrm{RT}_0$ | 12,288 | 15 s, 2.4 GB | 11 s, 0.55 GB | 21 ms |
| | 49,152 | 39 GB | 49 s, 2.7 GB | 0.1 s |

The assembly is 5 to 6 times slower on one thread. For these symmetric operators, the H-matrix is faster than the dense matrix from about 1,000 unknowns. The double layer of $P_1$ with 4,098 unknowns, which is not symmetric, takes 13 s as an H-matrix and 9 s as a dense one. A row of $P_1$ functions needs the six cells around its function, and each of them serves three functions, of which the row uses one.

The close pairs of cells take a large part of the time. Their integrals are kept during the assembly, since the pairs of functions of one pair of cells often fall into different blocks. This takes about 10 kB per cell, which is released at the end. On this machine of 8 cores, 16 threads are not faster than 8.
