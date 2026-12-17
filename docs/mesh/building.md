# 15. Building a mesh

```cpp
fe::PointMatrix<double, 2> nodes(2, 5);
nodes << 0, 1, 1, 0, 2,  // x
    0, 0, 1, 1, 0.5;     // y
fe::Mesh<double, 2> mesh(std::move(nodes));  // the nodes are moved in, not copied
fe::IndexMatrix quadrangle(4, 1), triangle(3, 1);
quadrangle << 0, 1, 2, 3;  // one column per cell, its nodes in the order of the element
triangle << 1, 4, 2;
mesh.add_cells({fe::Family::Lagrange, fe::Shape::quadrangle, 1, {}}, quadrangle, {1});  // colour 1
mesh.add_cells({fe::Family::Lagrange, fe::Shape::triangle, 1, {}}, triangle, {2});      // colour 2

mesh.num_cells();      // 2
mesh.num_nodes();      // 5: every node, used or not
mesh.num_vertices();   // 5: the corners of the cells
mesh.num_entities(1);  // 6 edges (num_entities(d) for d = 0 to Dim)
mesh.cell_shape(1);    // fe::Shape::triangle; also cell_key(1), cell_orders(1)[0] = 1
mesh.cell_nodes(1);    // {1, 4, 2}
mesh.cell_element(1);  // the P1 triangle of module 1 (a light handle, shared by the cells of its kind)
mesh.bounding_box();   // (0, 0) to (2, 1)

mesh.nodes().col(4) << 2.0, 0.5;               // in place; the number of nodes cannot change
const fe::Mesh<double, 2> copy = mesh.clone();  // meshes are moved, or copied on purpose
```

`add_cells(key, cells, colors)` appends cells of one kind, given with one column per cell, and one colour per cell or none (`fe::no_color`). It throws `std::invalid_argument`, without changing the mesh, in the following cases: a family other than Lagrange or serendipity, a shape of another dimension, a wrong number of rows, a node out of range, two vertices on one node, or a wrong number of colours. For a node out of range, the message is `fe: Mesh::add_cells: node 9 of column 0 is not a node of the mesh (5 nodes)`.

High-order cells follow the DOF order of their element. For a triangle of order 2, the vertices come first, and then the middles of its edges (1, 2), (0, 2) and (0, 1):

```cpp
points << 0, 1, 0, 0.6, 0, 0.5,  // the middle of edge (1, 2) moved out to (0.6, 0.6)
    0, 0, 1, 0.6, 0.5, 0;
curved.add_cells({fe::Family::Lagrange, fe::Shape::triangle, 2, {}}, six);  // six = {0, 1, 2, 3, 4, 5}
curved.measure(0);  // 0.633333 (straight: 0.5)
```

`remove_unused_nodes()` removes the nodes that no cell uses, keeps the order and the colours of the other nodes, and returns the old number of each kept node.
