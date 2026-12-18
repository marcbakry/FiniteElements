# Files

`read_mesh` and `write_mesh` (`fe/mesh/io.hpp`) choose the format from the extension of the file:

- Gmsh files (`.msh`) are read in the versions 2.2, 4.1 and 4.2, in text and in binary, and they are written in the version 4.1, which every recent Gmsh reads. The polygons and polyhedra of the version 4.2 throw when they are read, as the other elements that the framework does not support do. The colours are the physical tags, or the elementary tags if you ask for them.
- Medit files (`.mesh`) are read and written for the orders 1 to 4, with the `*Ordering` keywords. The colours are the references.
- Legacy VTK files (`.vtk`) are read in text and in binary, and they are written with the layout of the version 4.2. The colours are stored in an array, which is called `color` by default.
- VTU files (`.vtu`) are read in the text, base64 and appended forms, and they are written in text or in base64. The colours are stored in an array, as for VTK.

Every format stores prisms and pyramids. Gmsh stores them up to the order 9, Medit up to the order 4 (with the keywords `Prisms`, `Pyramids` and their high-order versions), and VTK and VTU store prisms of any order as Lagrange wedges. VTK 9.3 has no Lagrange pyramid, so VTK and VTU store the pyramids of order 1 only, and writing a pyramid of a higher order there throws. The incomplete cells of Gmsh and VTK (the prism of 15 nodes, the pyramid of 13 nodes and the quadratic wedge) throw when they are read, as the incomplete hexahedra do.

```cpp
mesh.colors(0)[4] = 3;
fe::write_mesh(mesh, "guide_mesh.msh");  // the colours become physical groups
const fe::Mesh<double, 2> back = fe::read_mesh<double, 2>("guide_mesh.msh");
// 2 cells, 5 nodes, colours {1, 2}, node 4 of colour 3
const fe::Mesh<double, 2, 3> flat = fe::read_mesh<double, 2, 3>("guide_mesh.msh");  // the same cells in space

// Data arrays, referenced without copy: one value per cell, or a column per node
const fe::Vector<double> quality = mesh.quality(fe::Quality::scaled_jacobian);
fe::Matrix<double> velocity = fe::Matrix<double>::Zero(2, mesh.num_nodes());
fe::write_mesh(mesh, "guide_mesh.vtu", {{"quality", quality, true}, {"velocity", velocity}});
fe::WriteOptions binary;
binary.binary = true;
fe::write_mesh(mesh, "guide_mesh.vtk", {}, binary);
```

## Reading

The elements of dimension `Dim` become the cells. Those of lower dimension colour the faces, edges and nodes of the cells, and an element that is not an entity of the cells is ignored, with a warning. Only the nodes that the cells use are kept, in the order of the file. `ReadOptions` gives the name of the VTK and VTU array of colours (`color_array`, "color" by default), and lets the Gmsh elementary tags replace the physical tags (`elementary_tags`, false by default).

## Writing

Coloured faces and edges are written as elements of lower dimension, and coloured nodes as Gmsh points, Medit references or a point array. Data arrays go to the VTK, VTU and Gmsh files; Medit ignores them, with a warning. A data array is a `fe::DataArray<T>`, made from a name, the values and the flag `on_cells`, as in the example above. It holds one value per node for a vector, and one column per node for a matrix. With `on_cells = true`, it holds one value or one column per cell. The array refers to the values without copying them, so they must stay alive during the call. A cell that a format cannot store is written as the equispaced Lagrange element of its largest order, with a warning.

## What is not stored

The hanging facets ([Refinement](refinement.md)) and the marks of the tetrahedra are not written. A mesh read back is therefore conforming, and its tetrahedra are marked anew when they are refined.

## Node orders

`fe::node_permutation(key, format)` gives the node order of a format, for your own readers, as `ours[i] = theirs[permutation[i]]`. For example, it is `{0, 1, 2, 3, 4, 6, 7, 5, 8}` for the $Q_2$ quadrangle in Gmsh.
