# 31.2 Visualisation

`node_values(space, u)` gives the values of the discrete function at the nodes of the mesh, which are its vertices and its high-order nodes, numbered as in the mesh. The result is a matrix of size `value_size() x num_nodes()`, which can be passed directly to `write_mesh` ([section 21](../../mesh/files.md)). At a node shared by several cells, the value is the mean of the values of the cells. This mean is exact for continuous functions, and it averages the jumps of discontinuous ones.

```cpp
const fe::Matrix<double> at_nodes = fe::node_values(p2, u);   // 1 x 9; at node 8, the corner (1, 1): 3
fe::write_mesh(mesh, "guide_solution.vtu", {{"u", at_nodes}}); // open it in ParaView: the array "u" on the nodes
```
