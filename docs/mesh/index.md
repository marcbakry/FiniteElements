# Meshes

!!! abstract "Module 2: `mesh`"

    The CMake target is `fe::mesh`, and the headers are `fe/mesh/*.hpp`, which `fe/fe.hpp` includes. The CMake option is `FE_ENABLE_MESH`, and the module needs module 1, [`elements`](../elements/index.md). The examples of these pages are in `examples/user_guide_mesh_examples.cpp`, which ctest runs as `UserGuideMeshExamples`.

Module 2 (`fe::mesh`, headers `fe/mesh/*.hpp`) holds meshes made of the elements of module 1. A mesh is a `fe::Mesh<T, Dim, SpaceDim>`: its cells have the dimension `Dim`, and its nodes have `SpaceDim` coordinates, with `0 <= Dim <= SpaceDim <= 3` and `SpaceDim = Dim` by default. A plane mesh is a `Mesh<T, 2>`, a BEM surface is a `Mesh<T, 2, 3>`, and a wire in the plane is a `Mesh<T, 1, 2>`.

## The geometry of a cell is an element of module 1

Each cell has a Lagrange or serendipity element, of any order and with any node family. Its nodes are numbered like the DOFs of that element: the vertices first, then the edges, the faces and the interior, in the local order of module 0. The map of the cell is

$$
F(\xi) = \sum_i x_i \, \varphi_i(\xi),
$$

where $x_i$ holds the coordinates of node $i$.

## One dimension, mixed shapes

The cells of a mesh all have the dimension `Dim`, but triangles and quadrangles (or tetrahedra, pyramids, prisms and hexahedra) can be mixed, with any orders.

## No copies

A mesh can be moved but not copied, and `clone()` makes a copy on purpose. The functions return views on the data of the mesh (`fe::Span`, `Eigen::Ref`), which remain valid while the mesh lives and its cells do not change.

## Threads

The `const` member functions can be called from several threads. The topology ([Topology](topology.md)) is built the first time it is used.

## Precompiled types

The library is compiled for `float` and `double`, and for the 9 pairs (`Dim`, `SpaceDim`).

The header `fe/mesh/types.hpp` defines the following types:

- `fe::Span<V>` is a read-only view, with `begin()`, `end()`, `size()` and `[i]`.
- `fe::IndexMatrix` holds the cells given to the mesh, with one column per cell and one row per node.
- `fe::CellEntity` names a cell and one of its local sub-entities, in its members `cell` and `entity`.
- `fe::no_color` is `-1`, the colour of an entity that lies outside every physical group.
- `fe::MeshLink` links a mesh built by a function of the section [Meshes from meshes](derived-meshes.md) to its source, through its members `cell`, `entity`, `mesh` and `node`.
- `fe::DerivedMesh<T, Dim, SpaceDim>` holds such a mesh and its link, in its members `mesh` and `link`.
