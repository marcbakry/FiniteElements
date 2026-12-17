# 35.4 Solving by elimination

The second method keeps the size and the numbering of the system, and modifies $A$ and $B$ in place:

- `eliminate(constraints, A, B)` changes $A$ and $B$ as follows. On the rows and columns of the free unknowns, $A$ becomes $C^T A C$ and $B$ becomes $C^T (B - A g)$, as in the reduction. The row and the column of each constrained unknown $i$ become zero, except the diagonal entry, which keeps its value $d_i = A_{ii}$, and $B_i$ becomes $d_i g_i$. Where $A_{ii}$ is zero, $d_i$ is the mean of the absolute values of the non-zero diagonal entries of $A$, or 1 if there are none. $B$ may have any number of columns, none included.
- `distribute(constraints, X)` sets $x_i = \sum_k c_{ik} \, x_k + g_i$ for every constrained unknown, in each column of $X$. After the solve of an eliminated system, each constrained unknown holds its value $g_i$, and `distribute` adds the contribution of its masters. It changes nothing for constraints without masters, such as Dirichlet conditions, but calling it always is harmless.

```cpp
fe::Matrix<double> A2 = A, B2 = B;  // copies here, to compare with the reduction; eliminate works in place
fe::eliminate(ends, A2, B2);
// A2.row(0) = (32, 0, 0, 0, 0) and A2.col(0) = (32, 0, 0, 0, 0): the diagonal entry A_00 = 32 is kept
// A2.row(1) = (0, 32, -16, 0, 0)
// B2.col(0) = (32, 16, 0, 48, 96): d_i g_i on the constrained rows, B - A g on the free ones
fe::Matrix<double> Y = A2.partialPivLu().solve(B2);
fe::distribute(ends, Y);  // nothing to add for these constraints, which have no master
// Y.col(1) = (1, 1.59375, 2.125, 2.59375, 3), as with the reduction
```

The rows and the columns of the constrained unknowns are both cleared, even when $A$ is not symmetric. The known values therefore move to the right side, and the free unknowns do not depend on the value $d_i$ put on the diagonal. When $A$ is symmetric, the eliminated matrix is symmetric too, and it is positive definite when $A$ is positive definite.
