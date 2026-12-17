# Numbering

The global DOFs are numbered by dimension of the mesh entities: first the DOFs of the vertices, then those of the edges, of the faces, and of the cells (their interiors). Each mesh entity owns a contiguous range of numbers. Inside a range, the order is that of the trace element on the entity, in the reference orientation of the entity (increasing node numbers, [Orientation of shared sub-entities](../reference/orientation.md)). A broken space numbers its DOFs cell after cell.

```cpp
const fe::FunctionSpace<double, 2> p2(mesh, fe::Family::Lagrange, 2);
p2.num_dofs();   // 25 = 9 vertices + 13 edges + 3 quadrangle interiors (P2 has no interior DOF on triangles)

// The global DOFs of the functions of a cell, in the order of its element: 4 vertices, 4 edges, the interior
const fe::Span<fe::Index> dofs = p2.cell_dofs(0);   // {0, 1, 2, 3, 9, 10, 11, 12, 22}

// The DOFs owned by each entity of cell 0: the entities from the topology of the mesh
const fe::Span<fe::Index> vertices = mesh.cell_entities(0, 0);  // vertex numbers (not node numbers)
const fe::Span<fe::Index> edges = mesh.cell_entities(0, 1);     // edge numbers
for (int v = 0; v < static_cast<int>(vertices.size()); ++v) {
  const fe::DofRange range = p2.entity_dofs(0, vertices[v]);  // DOFs range.first to range.first + range.size - 1
  // vertex 0: DOF 0, vertex 1: DOF 1, vertex 2: DOF 2, vertex 3: DOF 3 (range.size = 1)
}
for (int e = 0; e < static_cast<int>(edges.size()); ++e) {
  const fe::DofRange range = p2.entity_dofs(1, edges[e]);
  // edge 0: DOF 9, edge 1: DOF 10, edge 2: DOF 11, edge 3: DOF 12 (range.size = 1)
}
p2.entity_dofs(2, 0);   // the interior of cell 0: first 22, size 1
p2.entity_dofs(2, 3);   // the interior of triangle 3: size 0

// Where the DOFs are: the point of each DOF, mapped by its cell (2 x num_dofs())
const fe::PointMatrix<double, 2> where = p2.dof_points();
// where.col(22) = (0.25, 0.25): the centre of cell 0

// The DOFs whose functions are not zero on the boundary, on some colours of facets
p2.boundary_dofs();         // the whole boundary: 16 DOFs
p2.boundary_dofs({2});      // the right side: {4, 5, 8, 15, 19}, all at x = 1
p2.boundary_dofs({1, 4});   // the bottom and left sides: 9 DOFs

// A broken space: the DOFs of the cells, one after the other; the vertices and edges own none
const fe::FunctionSpace<double, 2> p2_broken(mesh, fe::Family::Lagrange, 2, broken);
p2_broken.cell_dofs(1);            // {9, 10, ..., 17}
p2_broken.entity_dofs(1, 0).size;  // 0
```

The function `cell_dofs(cell)` lists the global DOFs of the basis functions that are not zero on the cell. On most cells, there is one DOF per function of the element, in the order of the element, with the orientations of the shared edges and faces already applied. As a result, two cells that share an edge give the same global functions on it, whatever their orientations. Along a hanging facet the list is different, as the section [Non-conforming meshes](non-conforming/index.md) explains.

The function `entity_dofs(dim, e)` returns a `fe::DofRange`, whose members `first` and `size` describe the DOFs owned by entity $e$ of dimension dim. When dim is equal to Dim, the entity is the interior of cell $e$. These DOFs are those of the trace element on the entity, in the reference orientation of the entity. A hanging vertex, edge or face owns no DOF.

The function `boundary_dofs(colors)` selects the facets of the given colours, whether they lie on the boundary or inside the mesh; when no colours are given, it selects every boundary facet. It returns the DOFs whose trace on these facets is not zero. For $H^1$ families, these are the DOFs of the vertices, edges and faces of the facets. For $H(\mathrm{div})$ families they are the normal DOFs, and for $H(\mathrm{curl})$ families they are the tangential DOFs. The list is sorted and has no repeats. DG and DG_points have no trace, so they return an empty list, while a broken space returns the DOFs of every cell that touches the facets. On a mesh of lines (Dim = 1), the colours are those of the vertex nodes, given by `colors(0)`.

The function `dof_points()` places each DOF in physical space. A point DOF is placed at its point, and a moment is placed at the centroid of its edge, face or cell. The DOFs of a shared entity get the same point from every cell. The points are computed again at each call.
