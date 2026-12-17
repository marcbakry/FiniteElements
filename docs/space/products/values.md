# Values of every field on a cell

A `fe::ProductValues` gives the values of every field of a product on one cell at a time, as a `CellValues` does for one space ([Values on cells](../cell-values/index.md)). It holds one `CellValues` per distinct space of the product. The copies of a field share it, and so do two fields with the same space. Its `reinit` functions are those of `CellValues`, on a cell, on a facet and across a facet, at the points of a rule or at any points, and they place the same points for every space.

The local rows of a cell are always in the same order, whatever the numbering: field after field, copy after copy, and inside a copy the rows of `field(f)`, which is the `CellValues` of the space of field $f$. The block of copy $c$ of field $f$ starts at row `row(f, c)` and has `field(f).size()` rows, and `size()` is the total number of rows. Only `dofs()`, the DOFs of the product of the local rows, depends on the numbering: row `row(f, c) + i` is the DOF `product.dof(f, c, field(f).dofs()[i])`. Here is cell 1 of the example, by node:

```cpp
fe::ProductValues<double, 2> values(by_node);
values.reinit(1, fe::quadrature<double, 2>(fe::Shape::triangle, 2));
p1.cell_dofs(1);  // {0, 2, 3}
p0.cell_dofs(1);  // {1}
values.size();    // 7: 3 rows of u_x, 3 rows of u_y, 1 row of p
values.row(0, 1); // 3: the rows of u_y start after the 3 rows of u_x
values.row(1);    // 6: the row of the pressure
values.dofs();    // {0, 4, 6, 1, 5, 7, 9}: 2 j for u_x, 2 j + 1 for u_y, 8 + j for p
```

A kernel thus addresses the block of copy $c$ of field $f$ with `row(f, c)` and `field(f).size()`. This holds on every cell, the cells along hanging facets included, where the size of a field can change from cell to cell ([Non-conforming meshes](../non-conforming/index.md)). The function `field(f)` returns the same object for every copy of field $f$, and its basis functions are those of one copy.

For a vector Lagrange field, copy $c$ of function $i$ is function $i$ of the scalar space times the unit vector of direction $c$, so a kernel reads the derivatives of component $c$ from the columns of the gradients, as the examples below do.

The function `cell()` returns the current cell, which after `reinit_across` is the cell across, and `product()` returns the product.

A `ProductValues` is a work object, like `CellValues`: use one per thread. It keeps the address of the product, so the product must outlive it and must not move, and a temporary product is refused at compile time.
