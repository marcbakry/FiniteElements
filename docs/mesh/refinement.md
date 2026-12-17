# Refinement

`fe/mesh/refinement.hpp` refines meshes and returns a `fe::Refinement`. This structure holds the new `mesh` and, for each new cell, its `parent`, which is a cell of the source, and its `child`, which is the affine map of its reference element into that of its parent $\xi_{\text{parent}} = \mathtt{origin} + \mathtt{jacobian} \, \xi_{\text{child}}$. The nodes of the source keep their numbers and colours, and the new nodes follow them, placed by the map of their parent. The geometry of curved cells is therefore kept exactly. A hierarchy of several levels is the list of these objects.

```cpp
const fe::Refinement<double, 2, 2> fine = fe::refine(mesh);  // every cell
// 8 cells and 12 nodes; parents {0, 0, 0, 0, 1, 1, 1, 1}
fine.child[7];  // origin (0.5, 0.5), jacobian [-0.5 0; 0 -0.5]: the middle triangle of cell 1, turned
```

`refine(mesh)` splits every cell into $2^{\mathrm{Dim}}$ children, which are the cells $2^{\mathrm{Dim}} c$ to $2^{\mathrm{Dim}} (c + 1) - 1$ when the mesh has no pyramid.

Lines, quadrangles and hexahedra are halved in each direction, and their children come in lexicographic order. Triangles give their 3 corners and their middle triangle. Tetrahedra give their 4 corners and the 4 tetrahedra of their inner octahedron, cut along its shortest diagonal. Prisms give the 4 children of their bottom triangle in their lower half, then the same 4 in their upper half. Pyramids give 10 children: the 4 pyramids at the corners of the base, the pyramid at the apex, the upside-down pyramid between them, and 4 tetrahedra, one under each triangular face. In every case, the children of a cell follow those of the cell before it.

`refine(mesh, cells, conformity, max_level_difference = 1)` refines the listed cells. Each source cell is replaced by its children, in order, and a cell that is not refined is kept; its parent is then itself, and its map is the identity.

With `fe::Conformity::non_conforming`, the listed cells get the $2^{\mathrm{Dim}}$ children of `refine(mesh)`. The facets of their neighbours that the children cover in part become hanging facets, which the mesh records. Then `neighbours`, `conforming()` and `boundary` take them into account, the functions of the section [Meshes from meshes](derived-meshes.md) keep them, and a later refinement of a coarse cell reuses the nodes that hang on its facets.

```cpp
const fe::Refinement<double, 2, 2> local = fe::refine(mesh, {0}, fe::Conformity::non_conforming);
local.mesh.conforming();               // false: 5 cells, the triangle is now cell 4
local.mesh.neighbours(4, 1).size();    // 2: two children of the square along its left side
fe::boundary(local.mesh).mesh.num_cells();  // 8 lines
```

The argument `max_level_difference` limits the number of levels between a hanging facet and the facets that cover it, and in 3D between an edge and the edges that lie on it; the other cells are refined as needed. The value 1 is the 2:1 rule of deal.II, which allows at most one hanging node per coarse edge. The value 0 refines every cell connected to a listed one, and a negative value sets no limit.

With `fe::Conformity::conforming`, the refinement keeps the mesh conforming. Each shape is treated as follows:

- Triangles use newest-vertex bisection. The edge opposite vertex 0 is split first, and each piece gets the new node as its vertex 0, so that a later call goes on correctly. A listed triangle is bisected twice, and then every triangle with a split edge is bisected too.
- A listed quadrangle gives its 4 children, and so does a quadrangle whose 4 edges are split. A quadrangle with 1 to 3 split edges is cut into triangles around a new node at its middle. These triangles interpolate the map of the quadrangle, exactly for parallelograms.
- Tetrahedra use the bisection of [Arnold, Mukherjee and Pouly](../getting-started/references.md#meshes). Their marks (a refinement edge, an edge on each face, and a flag) are kept in the mesh between calls, and a mesh without marks is marked by its longest edges. A listed tetrahedron is bisected 3 times, which gives 8 tetrahedra, and then every tetrahedron with a split edge is bisected.
- Hexahedra cannot be refined in this mode, and they throw.

Local refinement, in both modes, throws for a mesh that has prisms or pyramids, even when only other cells are listed. Use `refine(mesh)` for these meshes.

```cpp
fe::refine(mesh, {1}, fe::Conformity::conforming);  // 9 triangles: 4 in the triangle, 5 that close the square
fe::refine(cube, {0}, fe::Conformity::conforming);  // cube: the unit cube as 6 tetrahedra around its diagonal
// 26 tetrahedra: the 6 share the diagonal, which the first bisection splits
```

`fe::label_longest_edges(mesh)` rotates the nodes of each triangle so that vertex 0 faces its longest edge; in case of a tie, it chooses the edge with the smaller node numbers. Call it once on the first mesh, and conforming refinement then spreads much less. Below, the triangle turns to start at node 2:

```cpp
fe::label_longest_edges(labelled);  // 1 triangle turned: nodes {2, 1, 4}
```
