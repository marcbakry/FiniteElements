# Dense matrices and matrices defined by their entries

## Matrices defined by their entries

Every format of the module is built from a `fe::MatrixGenerator<Scalar>`, which gives the entries of a matrix by blocks. A class of the user derives from it and implements `rows()`, `cols()` and `entries(rows, cols, out)`, which writes `out(i, j)` $= A($`rows[i]`, `cols[j]`$)$. The lists `rows` and `cols` are vectors of `fe::Index` (`fe::IndexList`), in any order.

The builds ask for blocks, never for one entry at a time, and they call `entries` from several threads at once, so it must not modify shared state. For small programs and tests, `fe::generator<Scalar>(rows, cols, f)` makes a generator from a callable.

A generator may also give two optional paths, which speed up a construction. `negligible(row_box, col_box, tolerance)` tells that a block is negligible without computing it, for kernels that decay exponentially; the [H-matrices](h-matrices.md) use it. It receives the boxes that contain the supports of the rows and of the columns: a `fe::Box` has two corners, `lower` and `upper`, with one value per dimension.

`apply(alpha, X, Y)` computes $Y \mathrel{+}= \alpha A X$ without forming $A$, for a fast method; its default computes the product through `entries`, by blocks of $256 \times 256$, on one thread.

## Options of the builds

`fe::MatrixOptions` is the last argument of every build. Its members are `threads` (1 by default, 0 for every hardware thread), `tile` (2048, the size of the pieces of the dense builds and of the panels of the decompositions), `memory` ([Memory and out-of-core storage](memory.md)), and `hierarchical` and `clusters` for the H-matrices ([H-matrices](h-matrices.md)).

## Dense matrices

`fe::DenseMatrix<Scalar>` is built in four ways: empty, as `rows` by `cols` zeros where its memory options decide, by adopting an Eigen matrix without copy, or from a generator. A matrix built from a generator in RAM asks for blocks of $256 \times 256$ on `options.threads` threads. On disk, it is built by blocks of `options.tile` by `options.tile` entries, each computed in RAM and then written.

```cpp
// The matrix A_ij = exp(-|i - j| / 100) of size 1000, defined by its entries: the builds ask for blocks of them.
const auto A = fe::generator<double>(1000, 1000, [](fe::IndexList rows, fe::IndexList cols, fe::MatrixOut<double> out) {
  for (Eigen::Index j = 0; j < cols.size(); ++j)
    for (Eigen::Index i = 0; i < rows.size(); ++i)
      out(i, j) = std::exp(-std::abs(static_cast<double>(rows[i] - cols[j])) / 100);
});

fe::MatrixOptions options;
options.threads = 0;  // every hardware thread
const fe::DenseMatrix<double> in_ram(A, options);
options.memory.residence = fe::Residence::out_of_core;  // on disk, whatever the budget
options.memory.folder = folder;
options.tile = 256;  // built by blocks of 256 x 256, each computed in RAM and then written
const fe::DenseMatrix<double> on_disk(A, options);

// The same functions work in both cases: blocks, products, copies and sums.
fe::Matrix<double> block(2, 3);
on_disk.read(10, 20, block);  // rows 10 and 11, columns 20 to 22
const fe::Vector<double> ones = fe::Vector<double>::Ones(1000);
fe::Vector<double> y(1000), z(1000);
in_ram.multiply(1.0, ones, 0.0, y, 0);  // y = A 1, on every hardware thread
on_disk.multiply(1.0, ones, 0.0, z, 0);
// A(10, 20) = 0.904837, (A 1)_0 = 100.496, (A 1)_500 = 198.654, the products agree within 0

fe::DenseMatrix<double> twice = on_disk.copy();  // an explicit copy, in RAM here (the default budget)
fe::add(1.0, in_ram, twice);                     // twice += 1.0 in_ram
// the copy is in core: true, 2 A(0, 0) = 2
```

The first row of $A$ sums to

$$
\frac{1 - e^{-10}}{1 - e^{-0.01}} = 100.496.
$$

The two products agree to the bit here, since the matrix on disk takes 8 MB and is read in one panel, so both products do the same operations; with several panels, they agree within rounding.

The members of a dense matrix are the following.

- `rows()`, `cols()` and `in_core()` give its sizes and where it lives.
- `matrix()` returns the matrix itself as an `Eigen::Map`, in RAM only; it throws `std::invalid_argument` for a matrix on disk.
- `read(row, col, block)` copies the block that starts at (row, col), of the size of `block`, into `block`, and `add(row, col, block)` adds `block` to it, in both cases. `block` may be a block of a larger matrix.
- `multiply(alpha, X, beta, Y, threads)` computes $Y = \alpha A X + \beta Y$ with any number of columns. With $\beta = 0$, $Y$ is not read, so it may hold anything, NaN included. $X$ and $Y$ must not overlap. On disk, the matrix is read once per product, by panels of at most 64 MB.
- `copy(memory)` makes an explicit copy, in RAM or on disk as its memory options decide. A dense matrix can be moved but not copied otherwise, so that a copy never happens by accident.
- `save(file)` and `DenseMatrix<Scalar>::load(file, memory)` write and read the matrix ([Decompositions, files and GMRES](decompositions.md)).

The free function `fe::add(alpha, B, A, options)` computes $A \mathrel{+}= \alpha B$ for two dense matrices of the same size, in RAM or on disk; subtraction is the sum with $\alpha = -1$. The scalar comes from the matrices, so `fe::add(2, B, A)` works for complex matrices too.
