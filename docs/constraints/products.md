# Constraints on the fields of a product

A product space ([Product spaces](../space/products/index.md)) numbers several fields as one system of unknowns, a vector Lagrange field being a scalar space with one copy per component. The functions of the sections [Constraints from a function space](function-space.md) and [Periodic conditions](periodic.md) have versions that take a product, a field and a copy. Two more functions couple the copies of a vector field: the no-penetration condition $u \cdot n = g$, and the periodic condition that turns a vector field with the points. All of them are declared in `fe/constraints/space_constraints.hpp`, and all of them take real or complex constraints, as the section [Complex scalars](complex.md) describes. The examples of this section are in `examples/user_guide_product_examples.cpp`, with the helpers of the section [Product spaces](../space/products/index.md), and their sides have the colours of the section [Constraints from a function space](function-space.md).

## One field of a product

The three functions on a space become functions on one field of a product:

```cpp
fe::constrain_trace(constraints, product, field, copy, f, colors, first);   // u = f on the facets of the colours
fe::constrain_trace(constraints, product, field, copy, colors, first);      // u = 0
fe::constrain_periodic(constraints, product, field, copy, colors, target_colors, transform, factor, first);
```

The argument `copy` is a copy of the field, from 0 to `copies(field) - 1`, or `fe::all_copies` for every copy. With one copy, $f$ writes the rows of that copy, as for a space: one row for a scalar space, `SpaceDim` rows for an $H(\mathrm{curl})$ space, and the scalar flux $g \cdot n$ for an $H(\mathrm{div})$ space. With `fe::all_copies`, $f$ writes these rows for each copy, copy after copy, as for the interpolation of a product ([A vector Lagrange field](../space/products/vector-lagrange.md)), so a vector Lagrange field gets its SpaceDim components at once. The function $f$ is then called once per copy, or twice with complex constraints ([Complex scalars](complex.md)).

The periodic condition ties copy $c$ of each DOF to copy $c$ of its partner, and its partners are those of the version on a space.

The product gives the position of each DOF, so both numberings work, and `first` places the product in a larger system, 0 being the default. In the numbering by component, these calls give the same constraints as the functions on the space with the first DOF `first + product.dof(field, c, 0)` of each copy ([Taylor-Hood](../space/products/taylor-hood.md)).

The functions throw `std::invalid_argument` for a field or a copy out of range and for a product that does not fit in the constraints from `first`, besides the errors of the sections [Constraints from a function space](function-space.md) and [Periodic conditions](periodic.md), and they constrain nothing then.

The example is a channel periodic in $x$ between a fixed wall at $y = 0$ and a wall that moves at $u = (1, 0)$ at $y = 1$. Its velocity is a $Q_2$ field with 2 copies, numbered by node, on the unit square cut into $4 \times 4$ quadrangles:

```cpp
const fe::FunctionSpace<double, 2> q2(mesh, fe::Family::Lagrange, 2);                // 81 DOFs
const fe::ProductSpace<double, 2> velocity({{&q2, 2}}, fe::Numbering::by_node);  // 162 DOFs
fe::AffineConstraints<double> constraints(velocity.num_dofs());
fe::constrain_periodic(constraints, velocity, 0, fe::all_copies, {2}, {4}, shift_x);  // u(1, y) = u(0, y)
fe::constrain_trace(constraints, velocity, 0, fe::all_copies, {1});                    // u = 0 on y = 0
fe::constrain_trace(constraints, velocity, 0, fe::all_copies, [](fe::PointsIn<double, 2>, fe::MatrixOut<double> u) {
  u.row(0).setOnes();  // u_x = 1 on y = 1
  u.row(1).setZero();  // u_y = 0
}, {3});
constraints.close();  // 50 constrained: 25 per copy
```

The same calls copy by copy, on the space q2 with the first DOF of each copy in the numbering by component, give the same 50 constraints. The vector Laplace problem $-\Delta u = 0$ under these constraints has the Couette flow $u = (y, 0)$ as its solution, which lies in the space, and the largest error at the DOFs is $1.1 \times 10^{-15}$. A copy out of range throws "fe: constrain_trace: copy 2 of field 0 out of range (2 copies; all_copies for every copy)", and a periodic condition on an RT field throws "fe: constrain_periodic: RT is not a scalar point family (Lagrange or Serendipity)".

## No-penetration

The no-penetration condition, or slip condition, prescribes the normal component of a vector field and leaves its tangential components free. A fluid along a wall that it does not cross, a solid on a roller support and a given flux through an inflow side are examples:

```cpp
fe::constrain_normal_component(constraints, product, field, g, colors, first, corner_angle);  // u . n = g
fe::constrain_normal_component(constraints, product, field, colors, first, corner_angle);     // u . n = 0
```

The field must be a vector field, a Lagrange or Serendipity space with SpaceDim copies, on cells of the dimension of the space. The function $g$ is a batch callable `g(x, values)` that writes the scalar $g$ at the $\mathrm{SpaceDim} \times m$ points $x$ into values (`fe::MatrixOut<Scalar>`, $1 \times m$). It is called once, at the points of the DOFs of the facets, and $n$ is the unit normal pointing out of the domain. Without colours, the condition applies on every boundary facet. The default corner angle is $\pi / 4$, 45 degrees.

The normal at a DOF is not that of one facet. A DOF on a vertex or an edge is shared by facets with different normals, and on a curved mesh the cells around a vertex do not even share their normal there. The function uses the consistent normal of [Engelman, Sani and Gresho](../getting-started/references.md#constraints),

$$
N_j = \int_\Gamma \varphi_j \, n,
$$

where $\Gamma$ stands for the selected facets around DOF $j$, on the cells of the mesh as they are. The condition is

$$
u_j \cdot \frac{N_j}{|N_j|} = g(x_j).
$$

This integral is exact, because $n$ times the length or area element is a polynomial on the cells of module 2. The discrete flux through the facets is

$$
\int_\Gamma u_h \cdot n = \sum_j u_j \cdot N_j.
$$

With $g = 0$, it is therefore zero to rounding, as the incompressibility of a discrete flow requires, while the normal of the geometry at each DOF would leave a small flux through a curved wall.

Some functions have a consistent normal near zero: the vertex functions of $P_2$ on a flat triangular face have a zero mean there, and so add nothing to the flux. When $|N_j|$ is below a tenth of $\int_\Gamma |\varphi_j|$, or when $N_j$ turns away from the normal near the DOF by the corner angle or more, the function takes that normal near the DOF instead, which is $\int_\Gamma \varphi_j^2 \, n$ normalised.

The facets around a DOF form groups of close normals, two facets being in the same group when their normals differ by less than the corner angle. Each group gives one condition, so the result depends on the place of the DOF:

- on a smooth or slightly faceted wall, one group gives one condition, and the tangential components stay free;
- at a corner in 2D, or on the edge between two walls in 3D, two groups give two conditions, which fix $u$ in 2D and leave it free along the edge in 3D;
- at a corner of a box in 3D, three groups fix $u$.

The conditions of a DOF are solved by Gaussian elimination with complete pivoting: each one constrains the copy of its largest pivot, and the copies that no condition constrains are its masters, so `close` and both solution methods handle them like any other constraint. A corner angle of $\pi$ puts every facet of a DOF in one group, which gives one condition along the mean normal at the corners.

The homogeneous version also accepts interior facets, for a baffle inside the domain: the normal of an interior facet is taken out of its first cell, and the grouping ignores its sign, so the two sides of the baffle form one group. The version with $g$ throws for an interior facet, where the direction of $n$, and so the sign of $g$, is not defined.

As for every constraint, the last call that reaches an unknown wins. A DOF that a slip wall shares with a side where $u$ is given should therefore get the condition of that side last.

The function throws `std::invalid_argument` for another kind of field, for cells of a lower dimension than the space, for a corner angle outside $(0, \pi]$, and when the product does not fit in the constraints from `first`. It constrains nothing then. It warns through `fe::warn` for a colour that no facet has.

The first example is a Stokes flow in a bend with curved slip walls. The quarter of the annulus $1 < r < 2$ is cut into $n \times n$ quadrangles of order 2, whose nodes lie on the circles (`bend(n)` in the examples program), with the colours 1 on $r = 1$, 2 on $r = 2$, 3 on $y = 0$ and 4 on $x = 0$. The flow $u = (1 + 1 / r^2) \, (-y, x)$, a rigid rotation plus a free vortex, with $p = 0$, solves the Stokes equations and is tangent to both circles. It is the flow between two concentric cylinders. The Stokes matrix is that of the section [Taylor-Hood](../space/products/taylor-hood.md) with $Q_2 \times Q_1$, and the right side holds the traction of the exact flow on the walls,

$$
\int_{\text{arcs}} (\nabla u \, n) \cdot v,
$$

since a slip wall leaves the tangential traction to the weak form:

```cpp
const fe::ProductSpace<double, 2> flow({{&q2, 2}, {&q1, 1}});
fe::AffineConstraints<double> constraints(flow.num_dofs());
fe::constrain_normal_component(constraints, flow, velocity, {1, 2});  // slip: u . n = 0 on both arcs
fe::constrain_trace(constraints, flow, velocity, fe::all_copies, [](fe::PointsIn<double, 2> x,
                                                                    fe::MatrixOut<double> u) {
  for (Eigen::Index q = 0; q < x.cols(); ++q) u.col(q) = vortex(x(0, q), x(1, q));
}, {3, 4});                                              // the inflow and the outflow, last to win at the corners
constraints.constrain(flow.dof(pressure, 0, 0), 0.0);  // p is defined up to a constant
constraints.close();
```

The $L^2$ error of the velocity is $2.66 \times 10^{-4}$ for $n = 4$ and $3.39 \times 10^{-5}$ for $n = 8$, so it decreases at the rate 2.97, close to 3, the order of $Q_2$ in $L^2$, on the curved cells. The discrete flux through the walls is $2.3 \times 10^{-16}$ for $n = 4$ and $1.5 \times 10^{-15}$ for $n = 8$, zero to rounding.

The second example is a baffle, the interior facets on $x = 1/2$ of the unit square, with the colour 7:

```cpp
fe::constrain_normal_component(constraints, velocity, 0, {7});  // nothing crosses the baffle
// 9 constrained: u_x = 0 at each DOF of the baffle, its two ends included, and u_y free
fe::constrain_normal_component(constraints, velocity, 0, g, {7});
// throws "fe: constrain_normal_component: the facet 6 (colour 7) is inside the mesh, where the direction
//         of the normal is not defined; the version without g accepts it, for an impermeable wall"
```

The third example is an elastic block on rollers, in a channel whose bottom and sides it cannot cross but along which it slides. The unit square, cut into $4 \times 4$ quadrangles with $Q_2$ elements, carries its own weight, with $\lambda = 2$ and $\mu = 1$, and the whole problem is turned by 30 degrees, so that no wall is along an axis. In the frame of the block, the solution is

$$
u = \left( 0, \; -\frac{y - y^2 / 2}{\lambda + 2 \mu} \right),
$$

which lies in the space. The matrix is that of the section [Elasticity](../space/products/elasticity.md), and the load is the weight, (0, -1) turned with the block:

```cpp
fe::AffineConstraints<double> support(u.num_dofs());
fe::constrain_normal_component(support, u, 0, {1, 2, 4});  // rollers on the bottom and on both sides
support.close();  // 27 constrained: one copy at each DOF, both at the two bottom corners
```

The bottom corners touch two walls, whose normals differ by 90 degrees, so both copies are constrained there and $u = 0$. The reduced matrix is symmetric positive definite, since the rollers leave no rigid motion. The largest error at the DOFs is $3.3 \times 10^{-16}$.

## Periodic conditions that turn a vector field

A sector of a rotating machine or of a symmetric structure repeats by rotation, and a vector field then satisfies

$$
u(R x) = R \, u(x),
$$

so its components turn with the points. The version of `constrain_periodic` above pairs copy $c$ with copy $c$, which is wrong as soon as $R$ is not the identity. The overload that takes the matrix $R$ pairs them through $R$:

```cpp
fe::constrain_periodic(constraints, product, field, colors, target_colors, transform, rotation, factor, first);
```

It differs from the version on one field by its fourth argument, a list of colours here and a copy there. Each DOF $j$ of the colours is paired with the DOF $k$ of the target colours whose point is the image of its point by `transform`, $x_k = R \, x_j + t$, as in the section [Periodic conditions](periodic.md). The constraints are

$$
u_j = \text{factor} \; R^T u_k,
$$

so $u(R x + t) = R \, u(x)$ for the factor 1. Copy $c$ of DOF $j$ gets the line

$$
u_{j,c} = \text{factor} \sum_d R_{dc} \, u_{k,d},
$$

whose masters are the copies of $k$ with a non-zero coefficient.

The matrix `rotation` is the $\mathrm{SpaceDim} \times \mathrm{SpaceDim}$ matrix $R$ of the linear part of the transform, a rotation or a reflection, orthogonal within $\sqrt{\epsilon}$. The field must be a vector field. The factor -1 gives an antiperiodic condition, and a complex factor a Floquet-Bloch condition between sectors. With $R$ the identity, the constraints are those of the version on one field with `fe::all_copies`, so a translation needs neither the matrix nor this overload. A screw symmetry, a rotation followed by a translation along its axis, is one call, since `transform` includes the translation.

A DOF that is its own image, on the axis of the rotation or on the line or plane of a reflection, satisfies $(I - \text{factor} \; R^T) \, u_j = 0$. The components that this system leaves free stay free, and the others are constrained in terms of them by the elimination of the no-penetration condition. A rotation of the plane sets $u = 0$ at its centre when the factor is 1. A rotation of space about an axis sets the components across the axis to zero and leaves the component along it free. A reflection across the side $y = 0$ onto itself, with $R = \operatorname{diag}(1, -1)$, sets $u_y = 0$ there, a symmetry condition, and the factor -1 sets $u_x = 0$, an antisymmetry condition.

The function throws `std::invalid_argument` as the version on a space does, for another kind of field, for a matrix that is not $\mathrm{SpaceDim} \times \mathrm{SpaceDim}$ or not orthogonal, and when the product does not fit in the constraints from `first`.

The example is the square $[-1, 1]^2$, which a quarter turn $R$ maps onto itself, and its quarter $[0, 1]^2$, whose side $y = 0$ (colour 1) the quarter turn takes onto its side $x = 0$ (colour 4). The vector Laplace problem $-\Delta u = f$ with $u = 0$ on the boundary is solved on the whole square, cut into $8 \times 8$ quadrangles, and on the quarter, cut into $4 \times 4$, with $Q_2$ elements. The load is

$$
f = z + i z + \bar z^3, \qquad z = x + i y,
$$

where the complex number $f$ stands for the vector $(\operatorname{Re} f, \operatorname{Im} f)$. It turns with the quarter turn: $f(R x) = R \, f(x)$.

```cpp
fe::Matrix<double> R(2, 2);
R << 0, -1, 1, 0;  // the quarter turn, (x, y) -> (-y, x)
const auto turn = [&R](fe::PointsIn<double, 2> x, fe::MatrixOut<double> y) { y = R * x; };
fe::AffineConstraints<double> symmetric(w.num_dofs());          // w: the vector Q2 field on the quarter, 162 DOFs
fe::constrain_periodic(symmetric, w, 0, {1}, {4}, turn, R);    // u_j = R^T u_k: u(R x) = R u(x)
fe::constrain_trace(symmetric, w, 0, fe::all_copies, {2, 3});  // u = 0 on the outer sides
symmetric.close();  // 50 constrained, the centre (0, 0) included: u = 0 there
```

The DOF at the centre is its own image, and $I - R^T$ is invertible, so $u = 0$ there. The solution on the quarter and that on the whole square agree at the DOFs of the quarter within $8.3 \times 10^{-17}$, since the discrete problem on the whole square is invariant under the quarter turn.

A load with $f(R x) = e^{-i m \pi / 2} R \, f(x)$ gives the mode $m$ of the four quarters, and the factor $e^{i m \pi / 2}$ constrains the quarter to it. For $m = 1$, the factor is $i$, and $I - i R^T$ is singular, since $R$ has the eigenvalue $i$ with the eigenvector $(1, -i)$. One combination of the copies stays free at the centre, where the mode can be non-zero:

```cpp
fe::AffineConstraints<std::complex<double>> mode(w.num_dofs());
fe::constrain_periodic(mode, w, 0, {1}, {4}, turn, R, std::complex<double>(0, 1));  // the factor i: m = 1
fe::constrain_trace(mode, w, 0, fe::all_copies, {2, 3});
mode.close();  // 49 constrained: one copy only at the centre
```

With the load $f = \bar z \, ((x, y) + (-y, x))$, complex, the solution on the quarter agrees with that on the whole square within $1.7 \times 10^{-16}$.
