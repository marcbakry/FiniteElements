# Periodic conditions

The call `fe::constrain_periodic(constraints, space, colors, target_colors, transform, factor, first)` ties each DOF of the facets of `colors` to its partner on the facets of `target_colors`. For each DOF $j$ of `space.boundary_dofs(colors)`, the partner $k$ is the DOF of `space.boundary_dofs(target_colors)` whose point (`dof_points`, [Numbering](../space/numbering.md)) is the image of the point of $j$ by the transform, and the function sets

$$
x_{\mathtt{first} + j} = \text{factor} \; x_{\mathtt{first} + k}.
$$

The DOFs of the colours are therefore the constrained ones, and their partners stay free. The transform is a batch callable, like the functions of `interpolate` ([Interpolation](../space/operations/interpolation.md)): `transform(x, y)` receives $\mathrm{SpaceDim} \times m$ physical points in $x$ and writes their images into $y$, which has the same size. A translation, a rotation or any other map of one side onto the other can be used, and the factor -1, which is 1 by default, gives an antiperiodic condition. The argument `first` places the space in a system of several blocks, as for `constrain_trace`.

The partners are found from the points of the DOFs, so the function accepts the scalar point families only, Lagrange and Serendipity, whose DOFs are values at points. It throws `std::invalid_argument` for the other families. Two points match when their distance is below $\sqrt{\epsilon}$ times the diagonal of the bounding box of the mesh, which is about $1.5 \times 10^{-8}$ times the size of the mesh in double precision and $3.5 \times 10^{-4}$ times its size in float.

The pairing must be one to one. The function throws `std::invalid_argument`, before it constrains anything, in four cases. The first case is a DOF without a partner, and the message gives the distance to the nearest DOF of the target colours.

The second case is a DOF with several partners, which happens with a broken space, whose cells have their own DOFs at the same point. The third case is two DOFs with the same partner.

The last case is a difference between the numbers of DOFs of the colours and of the target colours. The last two cases arise when the two sides are meshed differently, for example when hanging facets lie on one side only. The function also warns through `fe::warn` for a colour that no facet has, and it then ties the DOFs of the other colours.

A DOF that is its own image, such as the centre of a rotation when it lies on the boundary, gives the line $x_j = \text{factor} \; x_j$. With the factor 1, this line says nothing, so the DOF stays free. With any other factor, it means $x_j = 0$, so the DOF is set to zero.

Several conditions are several calls, and a DOF reached by two calls takes the line of the last one, as with `constrain`. A doubly periodic condition is therefore two calls, and `close` ([Building the constraints](building.md)) ties the corners together through the chains of constraints. A Dirichlet condition on other sides is added after the periodic condition, so that it wins at the corners that they share.

The first example builds the constraints of the section [Sparse matrices](sparse-matrices.md) in two calls. The sides of the unit square have the colours of the section [Constraints from a function space](function-space.md), 1 ($y = 0$), 2 ($x = 1$), 3 ($y = 1$) and 4 ($x = 0$), and the transform takes the side $x = 1$ onto the side $x = 0$:

```cpp
void shift_x(fe::PointsIn<double, 2> x, fe::MatrixOut<double> y) {  // (x, y) -> (x - 1, y)
  y = x;
  y.row(0).array() -= 1;
}

fe::AffineConstraints<double> constraints(space.num_dofs());   // Q2 on 4 x 4 quadrangles: 81 DOFs
fe::constrain_periodic(constraints, space, {2}, {4}, shift_x);  // each DOF of x = 1 tied to its partner on x = 0
fe::constrain_trace(constraints, space, {1, 3});                // u = 0 on y = 0 and y = 1, last to win at the corners
constraints.close();  // 25 constrained: the same constraints as the loop over the points of the DOFs
```

The second example solves

$$
-\Delta u + u = f
$$

on the unit square, with $Q_2$ elements and $u$ periodic in $x$ and in $y$. The exact solution is $u = \cos(2 \pi (x + y))$, so $f = (8 \pi^2 + 1) \, u$. The matrix and the load are assembled as triplets, as in the section [Sparse matrices](sparse-matrices.md), and the reduced matrix is symmetric positive definite:

```cpp
void shift_y(fe::PointsIn<double, 2> x, fe::MatrixOut<double> y) {  // (x, y) -> (x, y - 1)
  y = x;
  y.row(1).array() -= 1;
}

fe::AffineConstraints<double> periodic(space.num_dofs());
fe::constrain_periodic(periodic, space, {2}, {4}, shift_x);  // x = 1 onto x = 0
fe::constrain_periodic(periodic, space, {3}, {1}, shift_y);  // y = 1 onto y = 0
periodic.close();  // k = 8: 289 DOFs, 33 constrained, and the 256 free DOFs are those of a torus
const Eigen::SparseMatrix<double> Ar = fe::reduce(periodic, A);
const Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt(Ar);
const fe::Vector<double> u = fe::expand(periodic, ldlt.solve(fe::reduce_rhs(periodic, A, b)));
```

The corner (1, 1) is a DOF of the colours in both calls, so the line of the second call, which ties it to (1, 0), replaces that of the first. The first call ties (1, 0) to (0, 0), and the second call ties (0, 1) to (0, 0). After `close`, the four corners therefore depend on the corner (0, 0), which is free. The error in $L^2$ decreases at order 3, the order of $Q_2$. With $k = 8$, the space has 289 DOFs, 33 of them constrained, and the error is $2.73 \times 10^{-3}$. With $k = 16$, the space has 1089 DOFs, 65 of them constrained, and the error is $3.47 \times 10^{-4}$.

The third example is the sector of a domain with a fourfold symmetry, such as the cross-section of a motor. The unit square stands for the quarter $x \ge 0$, $y \ge 0$ of the square $[-1, 1] \times [-1, 1]$, and the quarter turn about the origin takes its side $y = 0$ onto its side $x = 0$. The corner (0, 0) is the centre of the turn, so its DOF is its own image:

```cpp
const auto quarter_turn = [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> y) {  // (x, y) -> (-y, x)
  y.row(0) = -x.row(1);
  y.row(1) = x.row(0);
};
fe::constrain_periodic(sector, space, {1}, {4}, quarter_turn);      // Q2 on 2 x 2 quadrangles: 5 DOFs on each side
// 4 constrained: the DOF of the centre stays free
fe::constrain_periodic(anti, space, {1}, {4}, quarter_turn, -1.0);  // antiperiodic
// 5 constrained: the DOF of the centre is set to zero
```

The last example shows two errors. A transform given the wrong way, from the target colours to the colours, finds no partner, and a space of another family is refused:

```cpp
const auto wrong_way = [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> y) {  // (x, y) -> (x + 1, y)
  y = x;
  y.row(0).array() += 1;
};
fe::constrain_periodic(constraints, space, {2}, {4}, wrong_way);
// throws "fe: constrain_periodic: DOF 4 at (1, 0) has no partner: no DOF of the target colours lies at its image
//         (2, 0); the nearest is at distance 2", and constrains nothing
fe::constrain_periodic(constraints, rt, {2}, {4}, shift_x);  // rt: RT_0 on the same mesh
// throws "fe: constrain_periodic: RT is not a scalar point family (Lagrange or Serendipity)"
```
