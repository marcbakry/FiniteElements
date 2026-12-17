# 36.7 Views of the components

The function `component(u, field, copy)` returns a view of one copy of a field inside a vector of `num_dofs()` entries, without copying: entry $j$ of the view is the entry `dof(field, copy, j)` of $u$. The view is an `Eigen::Map` with an inner stride, 1 by component, where the copy is a contiguous segment, and the number of copies by node. It is writable when $u$ is, read-only when $u$ is const, and it stays valid while the data of $u$ stay where they are. The vector $u$ can be a `fe::Vector`, real or complex, or a segment, an `Eigen::Map` or an `Eigen::Ref` of one, which places the product inside a larger system:

```cpp
const fe::ProductSpace<double, 2> product({{&p1, 2}, {&p0, 1}}, fe::Numbering::by_node);  // the mesh of 36.1
fe::Vector<double> u = fe::Vector<double>::LinSpaced(10, 0, 9);  // u_i = i
auto uy = product.component(u, 0, 1);                   // 1, 3, 5, 7: an Eigen::Map with an inner stride of 2
uy *= 10;                                               // writes into u: 10, 30, 50, 70
product.component(u, 1, 0).mean();                      // 8.5, the mean of the pressure (8 + 9) / 2

// A product placed after 3 other unknowns of a larger system: a segment of it
fe::Vector<double> system = fe::Vector<double>::Zero(13);
product.component(system.segment(3, product.num_dofs()), 0, 0).setOnes();  // u_x: entries 3, 5, 7 and 9
```

The function throws `std::invalid_argument` if $u$ does not have `num_dofs()` entries, and if the field or the copy is out of range. A view can be copied into a `fe::Vector` to pass one component to a function of module 3, such as `fe::node_values(space, fe::Vector<double>(view))`.
