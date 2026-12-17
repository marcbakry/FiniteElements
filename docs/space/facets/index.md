# Facets and edges of a cell

This section shows how to visit the facets of a cell (its edges in 2D, its faces in 3D), tell the boundary from the interior, read the colours, and integrate on them. It also covers the edges of 3D cells, and the facets seen from both sides.

## Colours

Every cell, face, edge and node has a colour ([Colours](../../mesh/colours.md)). The colours of the cells are given by `mesh.colors()`, those of the facets by `mesh.colors(Dim - 1)`, those of the edges by `mesh.colors(1)`, and those of the nodes by `mesh.colors(0)`, indexed by node number. On a const mesh, each of them is a `std::vector<int>`; on a mutable mesh, it is a writable view. The colour of a cell often stands for a material, and it is read inside the assembly loop:

```cpp
// The colour of a cell as a material coefficient: k = 1 in steel (colour 10), 2 in copper (colour 11)
double integral_k = 0;
for (fe::Index cell = 0; cell < mesh.num_cells(); ++cell) {
  const double k = mesh.colors()[static_cast<std::size_t>(cell)] == 11 ? 2.0 : 1.0;
  values.reinit(cell, fe::quadrature<double, 2>(mesh.cell_shape(cell), 1));
  integral_k += k * values.weights().sum();
}
// integral_k = 1.25 = 0.75 x 1 + 0.25 x 2
```

## Local and global numbers

The facets of a cell have local numbers $f = 0, 1, \dots$, in the order of the reference element of module 0 ([Reference elements](../../reference/reference-elements.md)). The mesh gives everything else about them.

The global number of facet $f$ of cell $c$ is `mesh.cell_entities(c, Dim - 1)[f]`. It is an edge number in 2D, and a face number in 3D.

The cells across the facet are given by `mesh.neighbours(c, f)`, as a list of `fe::CellEntity`. The member `cell` of each entry is a cell across, and its member `entity` is the local number of the facet in that cell. The list is empty on the boundary. A conforming interior facet has one cell across, and a junction (a facet shared by three cells or more) has several. Across a hanging facet ([Non-conforming meshes](../non-conforming/index.md)), the coarse side sees all the fine cells, and each fine side sees the coarse cell.

The colour of the facet is `mesh.colors(Dim - 1)[global]`, where `global` is its global number. It is `fe::no_color` (-1) if the facet has no colour. The map `mesh.color_names(Dim - 1)` gives the names of the colours.

Finally, `fe::reference_element<T, Dim>(mesh.cell_shape(c))` returns the reference element of the cell. Its function `entity_shape(Dim - 1, f)` gives the shape of facet $f$, which is a line in 2D, and a triangle or a quadrangle in 3D; this shape is needed to choose the quadrature rule. Its function `entity_map<Dim - 1>(f)` places the reference element of the facet in the reference cell, and its function `num_entities(Dim - 1)` returns the number of facets.

After `values.reinit(c, f, rule)`, the points `points()` lie on the facet, and the weights `weights()` include the length or area element of the facet. The normals `normals()` point out of cell $c$, and the basis functions are those of cell $c$, restricted to the facet.
