# Function spaces

!!! abstract "Module 3: `space`"

    The CMake target is `fe::space`, and the headers are `fe/space/*.hpp`, which `fe/fe.hpp` includes. The CMake option is `FE_ENABLE_SPACE`, and the module needs module 2, [`mesh`](../mesh/index.md). The examples of these pages are in `examples/user_guide_space_examples.cpp`, which ctest runs as `UserGuideSpaceExamples`, and those of the section [Product spaces](products/index.md) are in `examples/user_guide_product_examples.cpp`, which ctest runs as `UserGuideProductExamples`.

Module 3 (namespace `fe`, headers `fe/space/*.hpp`, CMake target `fe::space`, option `FE_ENABLE_SPACE`) puts the finite elements of module 1 on the meshes of module 2. It has three parts.

The first part is the class `fe::FunctionSpace<T, Dim, SpaceDim>`, declared in `fe/space/function_space.hpp`. A function space is one family of elements on a mesh, together with the global numbering of its degrees of freedom (DOFs). It finds the DOFs that the cells share, and it applies the orientations of the shared edges and faces. As a result, the global basis functions are continuous where the family requires it: their values are continuous for $H^1$ families, their normal components for $H(\mathrm{div})$ families, and their tangential components for $H(\mathrm{curl})$ families.

The second part is the class `fe::CellValues<T, Dim, SpaceDim>`, declared in `fe/space/cell_values.hpp`. It gives the global basis functions on one cell, in physical coordinates. They can be read at the points of a quadrature rule, or at any points of the cell or of one of its facets. It gives their values, gradients, Hessians, Laplacians, divergences, curls and surface curls, together with the points, the integration weights, the Jacobians and the normals.

The third part is a set of free functions, declared in `fe/space/operations.hpp`. They interpolate a function into a space, and they give the values of a discrete function at the nodes of the mesh for visualisation. They also build the exact matrices of the derivatives and of the traces between two spaces.

The module does not assemble global matrices. The examples below do it by hand, and module 5, [`assembly`](../assembly/index.md), does it for you. Module 4 ([`constraints`](../constraints/index.md)) applies constraints, such as Dirichlet conditions, to the matrices you have assembled. A global matrix is a sum of local matrices, and the local matrix of a cell goes to the rows and columns `values.dofs()` of that cell. The examples below use the sparse matrices of Eigen.

A finite element program goes through the following steps:

1. The program reads or builds a mesh ([Building a mesh](../mesh/building.md) and [Files](../mesh/files.md)), and refines it if needed ([Refinement](../mesh/refinement.md)).
2. It builds a space on that mesh, by choosing a family, an order and options ([Creating a space](creating.md)).
3. It creates one `CellValues` per thread.
4. It loops over the cells. For each cell, it takes a quadrature rule for the shape of the cell, calls `reinit`, reads the values of the basis functions, builds the local matrix, and adds it to the global matrix at the rows `dofs()`.
5. It loops over the facets of the cells, for the boundary conditions and for the terms on facets ([Facets and edges of a cell](facets/index.md)).
6. It interpolates the data, solves the linear system, and looks at the solution ([Interpolation and visualisation](operations/index.md)).

## Lifetimes and copies

A space keeps the address of its mesh. The mesh must therefore outlive the space, and its cells must not change while the space exists, although its nodes may move. A space built from a temporary mesh does not compile. In the same way, a `CellValues` keeps the address of its space, so the space must outlive it. Spaces and `CellValues` objects can be moved but not copied, and nothing in the module copies a mesh.

The views that a `CellValues` returns (the points, the weights, the values of the basis functions, and so on) point into its own buffers. They remain valid until its next `reinit`, so copy a view into a `fe::Matrix` if you need to keep it longer. Quadrature rules come from `fe::quadrature` ([Quadrature](../reference/quadrature.md)) and live until the end of the program. A `CellValues` keeps their address, and the space keeps the values of the basis at their points, so the basis of an element is evaluated only once per rule.

## Types

Every class and function exists for `float` and `double`, and for the pairs (Dim, SpaceDim) (1, 1), (1, 2), (2, 2), (1, 3), (2, 3) and (3, 3). These pairs cover lines, plane cells, surface cells and volumes.

## Threads

The const functions of a space can be called from several threads at once. A `CellValues` is a work object, so use one per thread ([Threads and performance](performance.md)).

## Errors

Invalid arguments throw `std::invalid_argument` with a message that starts with `fe:` and names the function, as in the other modules. The section [Creating a space](creating.md) shows one.

The examples of [tutorial 1](../tutorials/finite-elements/first-program.md) and of the sections from [Creating a space](creating.md) to [Threads and performance](performance.md) all use the same mesh. It is the unit square, read from a file, and it is made of three quadrangles of colour 10 ("steel") and two triangles of colour 11 ("copper"):

```
  (0,1) 7 ---------- 8 ---------- 9 (1,1)
        |            |          / |
        |            |         /  |
        |            | cell 4 /   |
        |   cell 2   | copper/    |
        |   steel    |      /     |
        |            |     /      |
        |            |    / cell 3|
        |            |   / copper |
        |            |  /         |
        |            | /          |
        4 ---------- 5 ---------- 6
        |            |            |
        |   cell 0   |   cell 1   |
        |   steel    |   steel    |
        |            |            |
  (0,0) 1 ---------- 2 ---------- 3 (1,0)
```

The node numbers in the drawing are those of the file, which start from 1; the mesh numbers its nodes from 0, in the same order. The sides of the square are coloured 1 (bottom), 2 (right), 3 (top) and 4 (left). Some sections also use a volume, made of the three steel quadrangles extruded along $z$ ([Facets and edges of a cell](facets/index.md)).
