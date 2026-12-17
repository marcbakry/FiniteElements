# 35.5 Choosing a method

Both methods give the same solution, so the choice depends on what you need around the solve:

- The reduction gives a smaller system without any artificial diagonal value. It is the method to use for eigenvalue problems: with the elimination, each constrained unknown would add a spurious eigenvalue $d_i(A) / d_i(M)$ to the problem $A x = \lambda M x$. It leaves $A$ unchanged, so new right sides can be reduced later with `reduce_rhs`, for example at each step of a time loop with a fixed matrix. It costs a new matrix and a change of numbering, which `expand` undoes.
- The elimination keeps the numbering of the unknowns, so the solution needs no expansion and the preallocated storage of the system is reused. It does not allocate a second matrix. The right sides must be given in the same call as the matrix, because the original columns of $A$ are needed to move the known values to the right side.

The example below has a constraint with a master and a matrix that is not symmetric. It solves

$$
-u'' + 4 u' + u = \cos(2 \pi x)
$$

on $[0, 1]$ with a periodic condition, by $P_1$ elements of size 0.25 with a lumped mass:

```cpp
// A and b assembled element by element on the nodes 0 to 4 (see the example program); the convection term makes A
// non-symmetric. The periodic condition ties x_4 to x_0.
fe::AffineConstraints<double> periodic(5);
periodic.constrain(4, {{0, 1.0}});  // x_4 = x_0
periodic.close();

// By reduction: 4 unknowns, x_0 to x_3; the equation of x_4 is added to that of x_0.
const fe::Vector<double> x =
    fe::expand(periodic, fe::reduce(periodic, A).partialPivLu().solve(fe::reduce_rhs(periodic, A, b)));
// By elimination: after the solve, y_4 is still 0, its value g; distribute sets it to y_0.
fe::eliminate(periodic, A, b);
fe::Vector<double> y = A.partialPivLu().solve(b);
fe::distribute(periodic, y);
// x = (0.0245353, 0.0118959, -0.0245353, -0.0118959, 0.0245353), and y is the same up to rounding
```

The solution has the form $(a, b, -a, -b, a)$, and the equations of the nodes 0 and 1 give $8.25 a + 4 b = 0.25$ and $8.25 b = 4 a$, which the program checks. Without the convection term, $b$ would be zero: the term $4 u'$ moves the peak of the solution towards increasing $x$, the direction of the flow.
