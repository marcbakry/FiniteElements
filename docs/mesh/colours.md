# 17. Colours

Every cell, face, edge and node has a colour, which is an `int`: the physical group of a file, or `fe::no_color` (`-1`). The function `colors(d)` returns the colours of the entities of dimension `d`. For `d = Dim`, which is the default, it gives one colour per cell. For `0 < d < Dim`, it gives one colour per face or edge, numbered as in the topology. For `d = 0`, it gives one colour per node, for the vertices and the high-order nodes alike, so the colour of vertex $v$ is `colors(0)[vertex_node(v)]`.

```cpp
const fe::Index right = mesh.cell_entities(0, 1)[3];  // the edge between the two cells (edge 3)
mesh.colors(1)[right] = 7;                            // writable views of fixed size
mesh.colors(0)[4] = 3;                                // colours of the nodes, by node number
mesh.color_names(1)[7] = "interface";                 // the names of the colours, per dimension
std::as_const(mesh).colors();                         // {1, 2}: the const version returns a std::vector
std::as_const(mesh).colors(0)[0];                     // -1: fe::no_color
```

Colours belong to the entities, not to their numbers. They follow the edges and faces when the cells change (through `add_cells`, `remove_unused_nodes` or `reverse_orientation`), but the numbering is then rebuilt, so ask for `colors(d)` again.
