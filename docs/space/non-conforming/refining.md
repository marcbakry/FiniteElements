# Refining and checking the colours

```cpp
// Refine cell 0 and the first triangle into 4 children each, then the child of cell 0 in the corner (0, 0)
fe::Index triangle = 0;
while (mesh.cell_shape(triangle) != fe::Shape::triangle) ++triangle;   // 3
const fe::Refinement<double, 2, 2> first = fe::refine(mesh, {0, triangle}, fe::Conformity::non_conforming);
const fe::Refinement<double, 2, 2> second = fe::refine(first.mesh, {0}, fe::Conformity::non_conforming);
const fe::Mesh<double, 2>& fine = second.mesh;
fine.num_cells();    // 14
fine.conforming();   // false: hanging edges
```

The refinement keeps the colours. Each child takes the colour of its parent cell. The pieces of a coloured edge keep its colour, and the new edges inside a cell get none. The names are kept. `parent` links each new cell to the cell it comes from, so the chain of `parent` vectors leads back to the mesh that was read:

```cpp
for (fe::Index c = 0; c < fine.num_cells(); ++c) {
  const fe::Index original = first.parent[static_cast<std::size_t>(second.parent[static_cast<std::size_t>(c)])];
  // fine.colors()[c] == mesh.colors()[original]: true for the 14 cells
}

// The colours of the boundary edges: boundary() makes a mesh of lines whose cells carry the colours of the edges
const fe::DerivedMesh<double, 1, 2> skin = fe::boundary(fine);
std::map<int, int> pieces;
std::map<int, double> lengths;
for (fe::Index c = 0; c < skin.mesh.num_cells(); ++c) {
  ++pieces[skin.mesh.colors()[static_cast<std::size_t>(c)]];
  lengths[skin.mesh.colors()[static_cast<std::size_t>(c)]] += skin.mesh.measure(c);
}
// bottom: 4 edges, length 1; right: 3 edges, length 1; top: 2 edges, length 1; left: 4 edges, length 1
// fine.colors(1): 41 edges, 28 without colour (the edges inside the square)
```

The loop over the facets of the section [The edges of a 2D cell](../facets/edges-2d.md) gives the same lengths on the refined mesh: it is the other way to check the colours of the facets.
