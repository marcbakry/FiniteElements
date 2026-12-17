# H-matrices

In many matrices, the entries between two groups of points that are far from each other vary slowly: the block between these groups is nearly a product $U V^H$ of two thin matrices. A hierarchical matrix, or H-matrix, stores such blocks by their factors, and the other ones, between close groups, as dense blocks. A matrix of $n$ rows then takes about $n \log n$ entries instead of $n^2$, and a product with a vector takes as many operations. The points are those of the problem: the nodes of a mesh, the centres of the supports of functions, or any other position that tells which rows are close to which columns.

## Cluster trees

`fe::ClusterTree<Real>(points, options)` groups the rows, or the columns, by position. `points` is a $d \times n$ matrix with one column per row of the matrix, and $d$ is 1, 2 or 3. The constructor `fe::ClusterTree<Real>(points, radii, options)` takes the half-sizes of the supports too, so that the box of a cluster contains the whole supports of its functions. The tree starts from one cluster with every point, and splits each cluster in two until it has at most `options.leaf_size` points.

You choose this size: 64 by default, and any value from 1. A tree does not change once built. The matrices share it through a `std::shared_ptr`, and a square matrix uses the same tree for its rows and its columns. `size()` gives its number of points and `depth()` its number of levels.

```cpp
// The matrix A_ij = exp(i k r_ij) / r_ij between n points of the unit sphere, with A_ii = n / 2.
const fe::Index n = 4000;
const double k = 5;
const auto A = fe::generator<C>(n, n, [&](fe::IndexList rows, fe::IndexList cols, fe::MatrixOut<C> out) {
  for (Eigen::Index j = 0; j < cols.size(); ++j)
    for (Eigen::Index i = 0; i < rows.size(); ++i) {
      const double r = (x.col(rows[i]) - x.col(cols[j])).norm();  // x: the points, 3 x n
      out(i, j) = r == 0 ? C(0.5 * double(n)) : std::polar(1 / r, k * r);
    }
});
fe::MatrixOptions options;
options.threads = 0;
options.hierarchical.tolerance = 1e-5;  // relative accuracy of each block
options.clusters.leaf_size = 32;
const auto tree = std::make_shared<const fe::ClusterTree<double>>(x, options.clusters);
fe::HMatrix<C> H(tree, tree, A, options);
// the H-matrix takes 31 % of the dense matrix

// A product, against the entries themselves.
const fe::Matrix<C> X = fe::Matrix<C>::Ones(n, 1);
fe::Matrix<C> Y(n, 1), exact = fe::Matrix<C>::Zero(n, 1);
H.multiply(1, X, 0, Y, options.threads);
A.apply(1, X, exact);
// product: error below 1e-5: true
```

## The matrix

`fe::HMatrix<Scalar>(rows, cols, generator, options)` builds the matrix of a generator ([Dense matrices and matrices defined by their entries](dense-matrices.md)) on two cluster trees. Row $i$ of the matrix is row $i$ of the generator: the order of the points inside the trees stays internal. The build asks the generator for whole dense blocks, and for a few rows and columns of the others. These requests come from several threads at once.

When the matrix is symmetric ($A = A^T$, without conjugation), say so with `options.hierarchical.symmetric = true`. The build then asks the generator for the blocks on one side of the diagonal only, and stores their transposes on the other side, which halves its time. The H-matrix code knows nothing of the origin of the entries, so it trusts you: nothing checks that they are symmetric. The rows and the columns must have the same clusters, otherwise the constructor throws `std::invalid_argument`. The memory of the matrix does not change, since both sides are stored.

The members of an H-matrix are the following.

- `rows()`, `cols()` and `in_core()` give its sizes and where its blocks live.
- `multiply(alpha, X, beta, Y, threads)` computes $Y = \alpha H X + \beta Y$ with any number of columns, as for a dense matrix. The result has the same bits for any number of threads.
- `scale(alpha)` multiplies the matrix by a number, exactly.
- `memory()` gives the bytes of its blocks, and `compression()` the same number divided by the bytes of the dense matrix.
- `copy(memory)` makes an explicit copy, which shares the trees.
- `save(file)` and `HMatrix<Scalar>::load(file, memory)` write and read the matrix with its trees ([Decompositions, files and GMRES](decompositions.md)). The trees of a matrix read back are equal to those of the matrix saved, so the two can be added and multiplied.

## The criteria

`options.hierarchical` holds every criterion of the format, and `options.clusters` those of the trees that module `bem` builds.

| Option | Meaning | Default |
|---|---|---|
| `tolerance` | relative accuracy of each block, in the Frobenius norm | 1e-4 |
| `method` | how the low-rank blocks are built: `LowRank::aca_plus`, `aca` or `svd` | `aca_plus` |
| `recompress` | a QR and an SVD after the approximation, which give each block its smallest rank | true |
| `max_rank` | the largest rank of a block; 0 for no limit | 0 |
| `eta` | a block is low rank when $\min(\operatorname{diam} I, \operatorname{diam} J) \le \eta \operatorname{dist}(I, J)$ for its two clusters | 2 |
| `admissible` | a function of the two boxes (`fe::Box`, [Dense matrices and matrices defined by their entries](dense-matrices.md)) that replaces this rule: true for a low-rank block | none |
| `negligible` | the tolerance given to the `negligible` path of the generator; 0 for `tolerance` | 0 |
| `symmetric` | the matrix is symmetric: half of its blocks are computed | false |
| `clusters.leaf_size` | clusters of at most this size are not split; any value from 1 | 64 |
| `clusters.splitting` | `Splitting::box` cuts the longest side of the box in the middle, `principal` cuts across the principal axis at the mean, and `median` makes two halves of the same size | `box` |
| `clusters.split` | a function that replaces `splitting`: it receives the indices of a cluster, puts those of the first part first and returns their number, or 0 to keep the cluster whole | none |

The three methods differ as follows.

- `aca_plus` (ACA+) builds a block from a few of its rows and columns, chosen with the help of reference rows and columns. A block of rank $k$ asks for about $k + 1$ rows and $k + 1$ columns of the matrix, one at a time, then for $8 \times 8$ entries spread over the block, which check the result.

Some blocks have several parts that hardly see each other: the components of a displacement, the directions of a current on flat faces, or the unknowns of a system. ACA+ recognizes them when a row is like none of its references. It then adds references where none of them looks, and checks $16 \times 16$ entries.
- `aca` ([adaptive cross approximation](../getting-started/references.md#linear-algebra) with partial pivoting) chooses each row from the column before. It costs the same, and can stop too early on blocks whose rows are zero in places. For the double layer between the faces of a cube, its error was 2 % for any tolerance, and it was 2 % too in a case of elastostatics. ACA+ was right in both.

On the 70,000 blocks of the comparison below, ACA left about 330 of them with more than twice the error asked for.
- `svd` computes every entry and truncates the singular value decomposition. Its ranks are the smallest ones, at a much larger cost: it serves to check the others.

ACA and ACA+ stop when an estimate of the error is below a third of the tolerance, and the recompression truncates the block to the tolerance. The estimate comes from a few rows, columns and entries, so it is not a proof. ACA+ was compared with the exact blocks on 70,000 blocks of the operators of acoustics, electromagnetism, elasticity and Stokes flow, for tolerances from $10^{-3}$ to $10^{-6}$: no block had more than twice the error asked for. Out of 324 artificial blocks made of 2 to 7 separate parts, one did.

The memory of the two factors starts with 16 columns and grows by 16 columns when they are full, so it follows the rank of the block, and never its size.

A block that a low rank would not make smaller is stored as a dense block. A block that reaches `max_rank` before the tolerance stays at this rank, and the build gives one warning with the number of such blocks. An entry that is not finite throws `std::invalid_argument`.

## Memory

The build follows the rule of the section [Memory and out-of-core storage](memory.md). When the dense matrix would not fit in the budget, the build estimates the memory of the H-matrix from the ranks of a sample of 32 blocks. Beyond the budget, the blocks go to a scratch file, one by one as they are built. Every function works in the same way then. A product reads each block once, and the sums and products of H-matrices keep the blocks that they read several times in a cache of half the budget.

## Arithmetic

`fe::add(alpha, B, A, options)` computes $A \mathrel{+}= \alpha B$, and `fe::multiply(alpha, A, B, beta, C, options)` computes $C = \alpha A B + \beta C$. Each block of the result is truncated to `options.hierarchical.tolerance`, and the work is parallel. The two matrices of a sum must have the same cluster trees, but may have different blocks. In a product, the column tree of $A$ must be the row tree of $B$. An empty $C$ gets its trees from the factors and its blocks from the criteria of `options`. $C$ must be neither $A$ nor $B$, and a matrix cannot be added to itself: `scale` doubles it.

Two trees are the same when they group the same points in the same clusters, even if they were built apart.

```cpp
// H-arithmetic: S = H - H H / n.
fe::HMatrix<C> HH;  // empty: it gets the trees of the factors
fe::multiply(1.0 / double(n), H, H, 0.0, HH, options);
fe::HMatrix<C> S = H.copy();
fe::add(-1.0, HH, S, options);
// H - H H / n: error below 1e-4: true

// GMRES on the H-matrix: the solution of A x = A 1 is 1.
fe::Matrix<C> solution = fe::Matrix<C>::Zero(n, 1);
const auto result = fe::gmres(H, exact, solution, nullptr, iterations);  // a tolerance of 1e-8
// GMRES converged: true, error below 1e-4: true

// A file holds the trees and the blocks. On disk, the same matrix works in the same way.
H.save(folder / "sphere.fe");
fe::MemoryOptions disk;
disk.residence = fe::Residence::out_of_core;
disk.folder = folder;
const fe::HMatrix<C> again = fe::HMatrix<C>::load(folder / "sphere.fe", disk);
// read back on disk: in core false, the same product: true
```

The truncations are relative to the blocks of the result, and to the partial sums that lead to them. When two matrices cancel in part, as in $A - B$ with $B$ close to $A$, the result is accurate relative to $A$ and $B$, not to their difference. $A - A$ is exactly zero, and stores nothing.

## The dense blocks as a sparse matrix

`fe::dense_leaves(H, threads)` returns the leaves of $H$ that are stored as dense blocks, in an `Eigen::SparseMatrix<Scalar>` of the size of $H$. $H$ is this sparse matrix plus its low-rank blocks. Most of these leaves are the blocks between close clusters. The others are the few far blocks that a low rank would not make smaller. The rows and the columns are those of the matrix, not those of the trees, and every entry of these leaves is stored, zeros included.

The result is always in RAM, and the leaves of an H-matrix on disk are read one by one. An `Eigen::SparseMatrix` has `int` indices, so the function throws `std::runtime_error` beyond $2^{31} - 1$ entries. For the EFIE of the section [H-matrices of operators](../bem/h-matrices.md) with 49,152 unknowns and leaves of 64, the result has 62 million entries, or 1,266 per row, and takes 1.2 GB and 0.2 s on 8 threads.

```cpp
// The dense blocks of H, those between close clusters, as a sparse matrix.
const Eigen::SparseMatrix<C> close = fe::dense_leaves(H, options.threads);
// dense leaves: 5 % of the entries
```

## Cost

The following table gives the time of a build and of a product with 20 vectors, the memory relative to the dense matrix, and the time of $H H$, for 20,000 points of a sphere and 8 threads of the machine of the tests.

| Matrix | Tolerance | Build | Product | Memory | $H H$ |
|---|---|---|---|---|---|
| $1 / r$, real | 1e-3 | 0.2 s | 0.02 s | 5 % | 1.6 s |
| $1 / r$, real | 1e-6 | 0.5 s | 0.03 s | 9 % | |
| $e^{10 i r} / r$ | 1e-4 | 1.0 s | 0.09 s | 8 % | |
| $e^{5 i r} / r$ | 1e-3 | 0.6 s | 0.08 s | 6 % | 9.8 s |

Waves have no low rank between clusters that are many wavelengths wide, so the gain of the format falls when the frequency grows with the size of the mesh.
