# Storages and blocks

Every assembly adds to the storage it is given. The storage is one of the following.

- A dense matrix, `fe::Matrix<Scalar>&`. An empty one is sized and set to zero.
- A sparse matrix, `Eigen::SparseMatrix<Scalar, Options, I>&`, column-major or row-major. An empty one, with no stored entry, is sized, given the pattern of the forms and compressed. One that is not empty must have the right size and contain every entry that the forms reach. This is checked before anything is added, and the message names a missing entry.
- The arrays of a sparse matrix of the user, `Eigen::Map<Eigen::SparseMatrix<Scalar, Options, I>>`, which must hold the pattern already, for example copied from a matrix assembled once. The indices of an outer vector need not be sorted. The map is a temporary, passed by value.
- Triplets, `std::vector<Eigen::Triplet<Scalar, I>>&`, appended to, with the repeated entries kept.
- Blocks, `std::vector<fe::Matrix<Scalar>>&` or `std::vector<Eigen::SparseMatrix<Scalar, Options, I>>&`. An empty vector becomes $R \times S$ blocks, block $(r, s)$ at position $r S + s$, where $R$ and $S$ are the numbers of fields of the test and trial spaces. Each block follows the rules above, with the DOFs of field $r$ of the test space as rows and those of field $s$ of the trial space as columns, counted from the start of each field.
- The right sides are always a dense matrix, `fe::Matrix<Scalar>&`, with `columns()` columns.

The [Stokes problem](../space/products/taylor-hood.md) of the product spaces takes three terms and a datum with forms. The datum $f = (-1, -1)$ is a constant matrix of 2 rows, the components of the 2 copies of the velocity:

```cpp
const fe::ProductSpace<double, 2> product({{&p2, 2}, {&p1, 1}});  // 187 DOFs: u_x, u_y, p
const int velocity = 0, pressure = 1;

// grad(u_a) . grad(v_a) - p div(v) - q div(u) = f . v, with f = (-1, -1)
auto a = fe::bilinear_form<double>(product, product, 4);
a.add(velocity, fe::Operator::grad, velocity, fe::Operator::grad, mesh)
    .add(velocity, fe::Operator::div, pressure, fe::Operator::value, mesh, -1.0)
    .add(pressure, fe::Operator::value, velocity, fe::Operator::div, mesh, -1.0);
auto l = fe::linear_form<double>(product, 4);
l.add(velocity, fe::Operator::value, mesh, fe::Matrix<double>::Constant(2, 1, -1.0));

Eigen::SparseMatrix<double> A;
fe::Matrix<double> B;
fe::assemble(a, l, A, B);  // 187 x 187 with 4721 entries
```

Between the gradients of the velocity, the number 1 is the identity on their 4 components, the derivatives of the two copies, so the term is the sum of $\nabla u_a \cdot \nabla v_a$. With the constraints of this [Stokes problem](../space/products/taylor-hood.md), set by `constrain_trace` on the field with `fe::all_copies` ([Constraints on the fields of a product](../constraints/products.md)), the largest difference with the exact solution is $2.1 \times 10^{-12}$, a rounding error of the indefinite system, as in the section [Taylor-Hood](../space/products/taylor-hood.md).

The same form gives the four blocks of the system, or triplets, or the CSR arrays of the user:

```cpp
std::vector<Eigen::SparseMatrix<double>> blocks;
fe::assemble(a, blocks);  // 162 x 162 (3204 entries), 162 x 25 (690), 25 x 162 (690), 25 x 25 (137)

std::vector<Eigen::Triplet<double>> triplets;
fe::assemble(a, triplets);  // 7200 triplets

// CSR arrays that hold the pattern, here copied from a matrix assembled once
Eigen::SparseMatrix<double, Eigen::RowMajor> csr;
fe::assemble(a, csr);
std::vector<int> outer(csr.outerIndexPtr(), csr.outerIndexPtr() + csr.rows() + 1);
std::vector<int> inner(csr.innerIndexPtr(), csr.innerIndexPtr() + csr.nonZeros());
std::vector<double> values(inner.size(), 0.0);
fe::assemble(a, Eigen::Map<Eigen::SparseMatrix<double, Eigen::RowMajor>>(csr.rows(), csr.cols(), csr.nonZeros(),
                                                                          outer.data(), inner.data(), values.data()));
// values now holds the entries of a, in the order of the arrays
```

The pattern covers every coupling of the DOFs of a cell, whatever the terms, so the pressure block (1, 1) holds the 137 couplings of $P_1$ with zero values. The block (0, 1) equals the corresponding part of $A$.

A storage that is not empty is added to, so assembling twice into $A$ gives $2 a$. To refill a sparse matrix with the same pattern, as in time stepping or a Newton method, set its values to zero and assemble again. No memory is allocated, and the values stay in the same arrays:

```cpp
A.coeffs().setZero();
fe::assemble(a, A);  // A holds a again
```

A sparse matrix without an entry that the forms reach throws before anything is added, and is left unchanged:

```cpp
Eigen::SparseMatrix<double> diagonal(187, 187);
diagonal.setIdentity();
fe::assemble(a, diagonal);
// throws "fe: assemble: the sparse matrix has no entry (1, 0), which the forms reach; give an empty matrix to have its pattern built"
```

The function `fe::assemble(a, l, A, B)` needs $l$ on the test space of $a$, the same object, and the same degree for both forms to share the pass over the cells. With different degrees, it assembles them one after the other. A dense matrix or right sides of the wrong size throw, with the size that the forms need.
