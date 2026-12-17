# Topology

The mesh numbers its vertices, edges and faces, and links them to the cells, the first time one of the functions below is called. Entities are numbered in order of first appearance, cell after cell, in local order; adding cells only appends new entities.

```cpp
mesh.cell_entities(0, 1);              // {0, 1, 2, 3}: the global numbers of the 4 edges of the square
mesh.cell_entity_orientations(0, 1);   // {0, 1, 0, 0}: their orientation indices (fe::orientation)
mesh.cell_entities(1, 0);              // {1, 4, 2}: vertex numbers (dimension 0), not node numbers
mesh.vertex_node(4);                   // 4: the node of vertex 4
mesh.entity_vertices(1, 3);            // {1, 2}: node numbers, increasing (orientation 0)
mesh.entity_cells(1, 3);               // (0, 3) and (1, 1): the cells of edge 3 and its local number in them
for (const fe::CellEntity& other : mesh.neighbours(0, 3)) { /* cell 1, its facet 1 */ }
mesh.neighbours(0, 0).size();          // 0: facet 0 of cell 0 is on the boundary
mesh.conforming();                     // true
```

`cell_entity_orientations` gives, for each sub-entity of a cell, the index that `fe::orientation` ([Orientation of shared sub-entities](../reference/orientation.md)) computes from the node numbers of its vertices. This index is what `dof_transformation` ([Conformity](../elements/members/conformity.md)) needs.

`neighbours(cell, facet)` lists the cells on the other side of a facet. There is none on the boundary, one in a conforming mesh, and several where more than two cells meet, as at a junction of BEM panels. Across a hanging facet of a non-conforming mesh ([Refinement](refinement.md)), it lists every fine cell from the coarse side, and the coarse cell from each fine side.

`hanging_map(cell, facet)`, called from a fine side of a hanging facet, gives an affine map (an `AffineMap<T, Dim, Dim - 1>`). This map goes from the reference coordinates of the facet, as `entity_map<Dim - 1>(facet)` of module 0 parametrizes it, to the reference coordinates of the coarse cell, which is the cell of `neighbours(cell, facet)`. A point of the fine facet and its image are the same physical point, also on curved cells. The function throws `std::invalid_argument` for a facet that is not a fine side, and for meshes of lines and points, where nothing hangs.

`conforming()` is false as long as a facet hangs. Only non-conforming refinement makes hanging facets, so a mesh built from cells or read from a file is conforming. A junction of three or more cells, such as BEM panels that share an edge, is conforming, because nothing hangs there.
