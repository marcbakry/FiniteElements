# Block matrices

A block matrix is a grid of blocks, each in its own format: such as the blocks of a formulation with several unknowns. `fe::BlockMatrix<Scalar>(row_sizes, col_sizes)` creates a grid of zero blocks of the given sizes. `put(r, c, block)` puts a block, by move for a `DenseMatrix` or an `HMatrix` ([H-matrices](h-matrices.md)), in RAM or on disk, and by `std::shared_ptr` for a matrix defined by the user (a `MatrixGenerator`), which is never copied.

A sparse matrix, an `Eigen::SparseMatrix<Scalar>`, is put by move too, and stays in RAM. A null pointer makes a block zero again. A block never put stays zero, and nothing is stored for it.

```cpp
// Two unknowns, u (600 rows) and p (200 rows): [A_uu A_up; 0 A_pp], each block in its own format.
fe::BlockMatrix<double> K({600, 200}, {600, 200});            // row blocks and column blocks
K.put(0, 0, fe::DenseMatrix<double>(kernel(600, 50)));          // dense, in RAM
K.put(0, 1, std::make_shared<Coupling>());                      // defined by the user, kept as it is
fe::DenseMatrix<double> pp(200, 200, disk);                     // dense, on disk
pp.add(0, 0, kernel(200, 10));
K.put(1, 1, std::move(pp));                                     // block (1, 0) stays zero
// formats: true true, block (1, 1) in core: false

K.multiply(1.0, ones, 0.0, b);  // b = K 1: the solution of K x = b is x = 1
const fe::Decomposition<double> lu(std::move(K), fe::Factorization::lu, options);  // the blocks become the factors
fe::Vector<double> x = b;
lu.solve(x);
// block LU: error below 1e-10: true
```

`kernel(n, length)` is the matrix $e^{-|i - j| / \mathtt{length}}$ of the section [Dense matrices and matrices defined by their entries](dense-matrices.md), `Coupling` a class derived from `fe::MatrixGenerator<double>` whose entries are $0.01 \cos(i + j)$, and `disk` memory options with `fe::Residence::out_of_core`. The matrix has a condition number of about 45,000, and the error of its block LU, $5 \times 10^{-12}$, is that of Eigen's `PartialPivLU` of the same matrix.

The members of a block matrix are the following.

- `block_rows()`, `block_cols()`, `rows()` and `cols()` give the numbers of blocks and of entries. `row_offset(r)`, `row_size(r)`, `col_offset(c)` and `col_size(c)` place the blocks: the rows of row block $r$ are `row_offset(r)` to `row_offset(r) + row_size(r) - 1`.
- `format(r, c)` returns `fe::Format::zero`, `dense`, `hierarchical`, `user` or `sparse`. The residence of a block is that of the matrix put there, so a block on disk is not a format of its own.
- `dense(r, c)` returns a dense block, to read it, `hierarchical(r, c)` an H-matrix, and `sparse(r, c)` a sparse matrix. They throw `std::invalid_argument` for a block of another format.
- `set_clusters(k, tree)` gives the clusters of the unknowns $k$, those of row block $k$ and of column block $k$, for a decomposition ([Decompositions of H-matrices](h-matrix-decompositions.md)).
- `multiply(alpha, X, beta, Y, threads)` computes $Y = \alpha K X + \beta Y$, as for a dense matrix. Zero blocks are skipped, the sparse blocks are used as they are, and the blocks of the user go through their `apply`.
- `copy(memory)` makes an explicit copy, with the clusters. Its dense and hierarchical blocks go on disk together when the blocks do not fit in the budget together, and the blocks of the user are shared, since they are read-only.
- `save(file)` and `BlockMatrix<Scalar>::load(file, memory)` write and read the matrix, as in the section [Decompositions, files and GMRES](decompositions.md). A block of the user cannot be saved, and `save` then throws `std::invalid_argument` before it writes anything. `load` puts every dense and hierarchical block in RAM or every one on disk, from the budget of the whole matrix. The file holds the clusters of `set_clusters` too.

`fe::add(alpha, B, A, options)` adds two block matrices with the same blocks, block by block: dense blocks are added as dense matrices, hierarchical ones as H-matrices and sparse ones as sparse matrices, a zero block of $A$ receives the block of $B$, and the zero blocks of $B$ add nothing. A block of the user in either matrix throws `std::invalid_argument`, since its entries are not stored, and so does a block that has different formats in the two matrices, unless one of them is zero. `fe::gmres` accepts a block matrix as its operator.

## Decompositions of block matrices

`fe::Decomposition<Scalar>(std::move(K), kind, options)` factorises a block matrix whose diagonal blocks are square, by the right-looking block algorithm. For each $k$, the diagonal block $A_{kk}$ is factorised as a dense matrix, with the algorithm of the section [Decompositions, files and GMRES](decompositions.md). The blocks of its row and column are solved against its factors, and the blocks below and to its right receive the products, $A_{ij} \mathrel{-}= A_{ik} A_{kj}$.

LU pivots inside each diagonal block, not across blocks. A zero diagonal block therefore throws `std::runtime_error`, and so can a diagonal block that becomes singular, such as the zero block of a saddle point problem: such a system must be ordered so that its diagonal blocks stay invertible. Cholesky and $LDL^T$ read the lower blocks only, and the lower triangle of the diagonal blocks. The sparse blocks and the blocks of the user are built as dense blocks first. A zero block that receives a product becomes a dense block, which is the fill-in.

Every block may be in RAM or on disk, the diagonal ones included. An operation on a block on disk reads it by panels of columns, or by slabs of rows for the solves on its right, and writes it back. The decomposition reads its budget once. The new blocks, which are the fill-in, the sparse blocks and the blocks of the user, go on disk when they do not fit in it with the blocks in RAM. The rest of the budget sizes the panels, and a diagonal block on disk needs two panels of `options.tile` columns in it, as in the section [Decompositions, files and GMRES](decompositions.md). The solve then applies the factors block by block, with any number of right sides. The factors save to a file and load from it as those of a dense matrix do.

A block matrix with a hierarchical block, or with clusters given by `set_clusters`, is factorised in another way, which the section [Decompositions of H-matrices](h-matrix-decompositions.md) describes. It is the way to take for large sparse blocks.
