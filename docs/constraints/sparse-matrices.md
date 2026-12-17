# Sparse matrices

The functions of the sections [Solving by reduction](reduction.md) and [Solving by elimination](elimination.md) also accept a sparse matrix $A$, in three formats, while the right sides and the solutions stay dense:

- An `Eigen::SparseMatrix`, in either storage order: column-major (Eigen's default) or row-major.
- An `Eigen::Map` of a `SparseMatrix` over arrays that you hold yourself, in the CSR format (row-major) or the CSC format (column-major), such as the arrays of another solver library.
- A `std::vector` of `Eigen::Triplet`, the form in which an assembly collects its entries before building the matrix.

`reduce` returns $C^T A C$ in the format it receives. For a `SparseMatrix` or a map, the result is a `SparseMatrix` with the same storage order and index type, whose `outerIndexPtr()`, `innerIndexPtr()` and `valuePtr()` are CSR or CSC arrays again. For triplets, the result is a vector of triplets in the numbering of the free unknowns. `reduce_rhs` accepts $A$ in any of the formats. `expand` and `distribute` only work on the dense solutions, so they are the same as before.

`eliminate` changes $A$ in place, in a way that depends on the format:

- For a `SparseMatrix`, the pattern is kept, and the cleared entries stay in it as explicit zeros. A constraint with masters moves the entries of its row and of its column to the rows and columns of its masters, and the pattern may lack some of these positions. Every constrained unknown also needs its diagonal entry. The function inserts the entries that the pattern lacks, as zeros, before it moves the values, and then compresses the matrix.
- For a map, only the values change, because the arrays belong to you. If the pattern lacks an entry that the constraints need, the function throws `std::invalid_argument`, naming the entry, before it changes $A$ or $B$. Dirichlet conditions only need the diagonal entries, which the matrices of finite elements always have.
- For triplets, the triplets of the constrained rows and columns are removed. The values moved to the masters are appended, followed by one diagonal triplet per constrained unknown. The triplets of the free rows and columns keep their values and their order.

Every format accepts repeated entries at the same position, and the entry is their sum, as with Eigen's `setFromTriplets`. In a map, the inner indices of a row (CSR) or of a column (CSC) may also come in any order, so you never have to merge the entries before applying constraints.

If a solver needs merged entries, `fe::merge_duplicates(entries)` sorts a vector of triplets by row and column and merges the triplets of the same position. `fe::merge_duplicates(map)` does the same on compressed arrays, sorting the inner indices of each row or column, and returns the new number of entries, which a map built afterwards must use. Both sum the repeated entries by default, and both accept an operator `op(earlier, later)` to merge them differently.

The example solves $-\Delta u = 2$ on the unit square cut into $4 \times 4$ quadrangles, with $Q_2$ elements, $u = 0$ on the sides $y = 0$ and $y = 1$, and $u$ periodic in $x$. The exact solution $y (1 - y)$ is in the space and satisfies both conditions, so the discrete solution is exact. The constraints come from the points of the DOFs (`dof_points`, [Numbering](../space/numbering.md)):

```cpp
// entries: the cell stiffness matrices as triplets, as in tutorial 1; b: the integrals of 2 v.
const fe::PointMatrix<double, 2> points = space.dof_points();
const auto near = [](double a, double b) { return std::abs(a - b) < 1e-12; };
fe::AffineConstraints<double> constraints(n);  // n = 81 DOFs
for (fe::Index j = 0; j < n; ++j) {            // x_j = x_k for j on the side x = 1, k on x = 0 at the same height
  if (!near(points(0, j), 1)) continue;
  for (fe::Index k = 0; k < n; ++k)
    if (near(points(0, k), 0) && near(points(1, k), points(1, j))) constraints.constrain(j, {{k, 1.0}});
}
for (fe::Index j = 0; j < n; ++j)  // u = 0 on y = 0 and y = 1, added last so that it wins at the corners
  if (near(points(1, j), 0) || near(points(1, j), 1)) constraints.constrain(j, 0.0);
constraints.close();  // 25 constrained: 7 periodic lines (the corners went to the walls) and 18 Dirichlet lines

// 1. Reduction of an Eigen::SparseMatrix, solved by a sparse Cholesky factorization.
Eigen::SparseMatrix<double> A(n, n);
A.setFromTriplets(entries.begin(), entries.end());                  // 1296 triplets summed into 1089 entries
const Eigen::SparseMatrix<double> Ar = fe::reduce(constraints, A);  // 56 x 56, 736 entries
const Eigen::SimplicialLLT<Eigen::SparseMatrix<double>> llt(Ar);
const fe::Vector<double> u = fe::expand(constraints, llt.solve(fe::reduce_rhs(constraints, A, b)));

// 2. Elimination of the triplets, before the matrix is built.
std::vector<Eigen::Triplet<double>> eliminated = entries;
fe::Vector<double> b2 = b;
fe::eliminate(constraints, eliminated, b2);  // 961 triplets, the last 25 on the diagonal
Eigen::SparseMatrix<double> A2(n, n);
A2.setFromTriplets(eliminated.begin(), eliminated.end());
fe::Vector<double> u2 = Eigen::SimplicialLLT<Eigen::SparseMatrix<double>>(A2).solve(b2);
fe::distribute(constraints, u2);

// 3. CSR arrays held by another library (outer, inner, stored), seen through an Eigen::Map.
Eigen::Map<Eigen::SparseMatrix<double, Eigen::RowMajor>> map(n, n, nnz, outer.data(), inner.data(), stored.data());
fe::eliminate(constraints, map, b3);
// throws "fe: eliminate: the pattern of A has no entry (3, 7), to which the constraint of unknown 9 moves a value;
//         use an Eigen::SparseMatrix, whose pattern can grow, or the reduction", and changes neither map nor b3
fe::eliminate(walls, map, b3);  // walls: the condition on y = 0 and y = 1 alone, which needs only the diagonal

// 4. The elimination of the SparseMatrix inserts the entries that its pattern lacks.
fe::eliminate(constraints, A, b4);  // 1089 entries before, 1181 after
// u, u2 and the solution of step 4 are y (1 - y) at the DOFs, up to rounding (largest error below 1e-12)

// Repeated entries merged, for a solver that needs it.
std::vector<Eigen::Triplet<double>> merged = entries;
fe::merge_duplicates(merged);  // 1089 triplets, one per entry of A, sorted by row and column
```

The periodic lines move the entries of the DOFs of the side $x = 1$ to their partners on the side $x = 0$. These partners then get couplings with the neighbours of the DOFs of $x = 1$, which lie on the other side of the square, and the matrix of the mesh has no such entries. The map cannot hold them, so it throws, while the reduction and the `SparseMatrix` version handle them. When the pattern of your arrays cannot grow and the constraints have masters, use the reduction, or build the eliminated system from triplets as in step 2. The section [Periodic conditions](periodic.md) builds the same constraints with two calls, `constrain_periodic` and `constrain_trace`, instead of the loops over the points.
