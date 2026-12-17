# Values on cells

```cpp
explicit CellValues(const FunctionSpace<T, Dim, SpaceDim>& space);
```

A `CellValues` evaluates the global basis functions of a space on one cell at a time. `reinit` chooses the cell and the points; the accessors then compute what is asked, once, and keep it until the next `reinit`.

## Placing the points

There are six `reinit` functions:

- `reinit(cell, rule)` uses the points of a quadrature rule on the shape of the cell. The basis at these points is computed once per element and rule, and the space keeps it.
- `reinit(cell, xi)` uses any reference points of the cell, given as a `Dim x n` matrix. The basis is then evaluated at each call, and the weights are the measure factors alone, as if every rule weight were 1.
- `reinit(cell, facet, rule)` uses the points of a rule on the facet `facet` of the cell, given by its local number ([Facets and edges of a cell](../facets/index.md)). The points are taken in the reference orientation of the mesh facet, so the two cells of an interior facet get the same physical points in the same order.
- `reinit(cell, facet, eta)` uses any points of the reference element of the facet, given as a `(Dim - 1) x n` matrix.
- `reinit_across(cell, facet, rule)` and `reinit_across(cell, facet, eta)` evaluate the cell on the other side of the facet, at the points that `reinit(cell, facet, ...)` places ([Facets and edges of a cell](../facets/index.md)).

## What reinit fixed

The function `cell()` returns the current cell, or -1 before the first `reinit`. The function `size()` returns the number of rows of every quantity, and `num_points()` returns the number of points. The function `dofs()` returns the global DOFs of the rows, which are those of `cell_dofs(cell)`, and `space()` returns the space.

## Geometry at the points

The function `points()` returns the physical points, as a `SpaceDim x n` matrix. The function `weights()` returns the integration weights. After a reinit on a cell, each weight is the rule weight times $|\det J|$, or times $\sqrt{\det(J^T J)}$ on surfaces and on lines in space. After a reinit on a facet, each weight is the rule weight times the length or area element of the facet. In both cases, the integral of a function $f$ over the cell or the facet is approximately

$$
\int f \approx \sum_q w_q \, f(x_q), \qquad w_q = \mathtt{weights()(}q\mathtt{)}.
$$

The function `jacobians()` returns the Jacobian of the map of the cell at each point, as a `std::vector` of `SpaceDim x Dim` matrices.

The function `normals()` returns unit normals, as a `SpaceDim x n` matrix. After a reinit on a facet, they point out of the cell. On surfaces, these normals lie in the tangent plane of the cell, so they are the conormals of the facet. After a reinit on a cell, `normals()` gives the normals of a surface in space or of a line in the plane, and the other cells have none.

## The basis functions

Each of the functions below returns a `fe::PointValues`, which holds the values at all the points and gives them point by point. For each point $q$, `p[q]` is a matrix with one row per function and one column per component, and row $i$ is the global function `dofs()[i]`. The matrix `p.matrix()` is the whole block, of size `size() x (columns x num_points())`, with the points one after the other. The following quantities are available:

- `bf()` gives the values of the functions. It has 1 column for scalar families, and SpaceDim columns for the $H(\mathrm{div})$ and $H(\mathrm{curl})$ families.
- `grad_bf()` gives the gradients of the functions of scalar families, with SpaceDim columns. On surfaces and on lines in space, these are the tangential gradients.
- `hessian_bf()` gives the Hessians, with $\mathrm{SpaceDim} \times \mathrm{SpaceDim}$ columns: the second derivative $\partial^2 \varphi / \partial x_a \, \partial x_b$ is in column $\mathrm{SpaceDim} \, a + b$. It is available on plane and volume cells only.
- `laplacian_bf()` gives the Laplacians, in 1 column, under the same conditions as the Hessians.
- `div_bf()` gives the divergences of the functions of $H(\mathrm{div})$ families. On surfaces, these are the surface divergences.
- `curl_bf()` gives the curls of the functions of $H(\mathrm{curl})$ families. The curl is a scalar in 2D, and also on surfaces, where it is $n \cdot \operatorname{curl}$; it is a vector in 3D.
- `curlS_bf()` gives the surface curls $\nabla \varphi \times n$ of the functions of scalar families, after a reinit on a cell. It has 3 columns on surfaces in space, and 1 column on lines in the plane, where it is $-\mathrm{d} \varphi / \mathrm{d} s$.

## Maps

Let $J$ be the Jacobian of the cell, and let $g$ be $\det J$, or $\sqrt{\det(J^T J)}$ on surfaces and on lines in space. The functions are mapped from the reference cell as follows:

- The identity map is used by Lagrange, Serendipity, DG and DG_points. It gives

    $$
    u = \hat u, \qquad \nabla u = J^{-T} \, \hat\nabla \hat u.
    $$

- The contravariant Piola map is used by the $H(\mathrm{div})$ families. It gives

    $$
    u = \frac{1}{g} \, J \hat u, \qquad \operatorname{div} u = \frac{1}{g} \, \widehat{\operatorname{div}} \, \hat u.
    $$

- The covariant Piola map is used by the $H(\mathrm{curl})$ families. The value, the curl in 3D and the scalar curl in 2D are

    $$
    u = J^{-T} \hat u, \qquad
    \operatorname{curl} u = \frac{1}{g} \, J \, \widehat{\operatorname{curl}} \, \hat u \ \text{ (3D)}, \qquad
    \operatorname{curl} u = \frac{1}{g} \, \widehat{\operatorname{curl}} \, \hat u \ \text{ (2D)}.
    $$

- The l2_piola map gives $u = \hat u / g$, and no derivative is defined for it.

The hat marks the quantities of the reference cell. On surfaces and on lines in space, $J^{-T}$ stands for $J (J^T J)^{-1}$, which gives tangential vectors.
