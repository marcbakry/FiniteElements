# Fields and numberings

A product is built from a list of fields, each a `fe::Field` that holds the address of a space and its number of copies (1 by default). The fields are numbered one after the other, field 0 first, and the numbering of the copies inside a field is chosen at construction. Take the two triangles of the unit square, the $P_1$ space with its 4 DOFs, and the $P_0$ space with its 2 DOFs. The velocity has 2 copies of $P_1$ and the pressure 1 copy of $P_0$:

```cpp
const fe::Mesh<double, 2> mesh = square(1, fe::Shape::triangle);       // 4 vertices, 2 triangles
const fe::FunctionSpace<double, 2> p1(mesh, fe::Family::Lagrange, 1);  // 4 DOFs
const fe::FunctionSpace<double, 2> p0(mesh, fe::Family::DG, 0);        // 2 DOFs
const fe::ProductSpace<double, 2> by_component({{&p1, 2}, {&p0, 1}});  // the velocity (2 copies), the pressure
const fe::ProductSpace<double, 2> by_node({{&p1, 2}, {&p0, 1}}, fe::Numbering::by_node);

by_component.num_dofs();  // 10
by_component.offset(1);   // 8: the pressure starts after the 2 x 4 DOFs of the velocity
by_component.size(0);     // 8
by_component.size(1);     // 2

// product.dof(field, copy, j): the DOF of the product that is copy `copy` of DOF j of the space of the field
// by component: u_x 0 1 2 3, u_y 4 5 6 7, p 8 9
// by node:      u_x 0 2 4 6, u_y 1 3 5 7, p 8 9
by_component.dof(0, 1, 2);  // 6: u_y of DOF 2
by_node.dof(0, 1, 2);       // 5
```

The place of copy $c$ of DOF $j$ of a field depends on the numbering. With $n$ the number of DOFs of its space and $k$ its number of copies, it is

$$
\begin{aligned}
\text{offset} + c \, n + j &\quad \text{with } \mathtt{by\_component}, \\
\text{offset} + k \, j + c &\quad \text{with } \mathtt{by\_node}.
\end{aligned}
$$

With the numbering `fe::Numbering::by_component`, the default, all the $x$ components come first, then all the $y$ components. With `fe::Numbering::by_node`, the $k$ components of a DOF are side by side. The numbering only changes the order inside a field with several copies. A field with one copy, such as the pressure, has the same DOFs in both, and the fields are always one after the other.

The numbering by component keeps each component in a contiguous range of DOFs, which is the range of a scalar space. The functions of module 4 that take a first DOF apply to it directly ([Taylor-Hood](taylor-hood.md)), and a matrix splits into the blocks of the scalar space. The numbering by node keeps the unknowns of a node together. It is the layout that a block size $k$ describes in PETSc, and it gives a matrix made of dense $k \times k$ blocks, which some solvers and preconditioners prefer. The local rows of a cell do not depend on the numbering ([Values of every field on a cell](values.md)), so the same assembly code serves both ([Elasticity](elasticity.md)).

The function `space(f)` returns the space of a field, `copies(f)` its number of copies, `num_fields()` the number of fields, `mesh()` the mesh of the spaces and `numbering()` the numbering. The constructor throws `std::invalid_argument` for an empty list, a null space, a number of copies below 1, and spaces on different mesh objects. Every function that takes a field, a copy or a DOF throws `std::invalid_argument` when it is out of range, with a message that names the function:

```cpp
by_component.dof(0, 2, 0);
// throws "fe: ProductSpace::dof: copy 2 of field 0 out of range (2 copies)"
```

A product refers to the spaces of its fields and copies nothing, so the spaces, and their mesh, must outlive it. A product can be moved but not copied. Its functions are const, so it can be shared by several threads.
