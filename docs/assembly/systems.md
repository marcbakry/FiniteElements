# Systems

A form between spaces on different meshes, such as a multiplier on the boundary against a volume space, is one block of a larger system. The class `fe::System<T, SpaceDim>` of `fe/assembly/system.hpp`, included by `fe/fe.hpp`, numbers spaces and products one after the other, and `fe::assemble` places the forms between them at the offsets of their spaces. A system keeps the addresses of its members, which must outlive it, and copies nothing; it can be moved, not copied. Its functions are the following.

- `add(space)` adds a `FunctionSpace` or a `ProductSpace` of any dimension at the end and returns its index, the member. It throws `std::invalid_argument` if the object is already a member, and a temporary is refused at compile time.
- `num_members()` and `num_dofs()` give the number of members and of unknowns.
- `offset(member)` and `size(member)` give the first unknown of a member and its number of unknowns: member $k$ holds the unknowns `offset(k)` to `offset(k) + size(k) - 1`, in its own numbering.
- `num_blocks()` gives the number of fields of all the members, a plain space being one field, and `first_block(member)` the block of the first field of a member. These are the blocks of a vector of blocks ([Storages and blocks](storages.md)).

The [first Poisson problem](poisson.md) can impose $u = u_D$ on the boundary by a multiplier $\lambda$, in $P_3$ on the boundary mesh, rather than by constraints. The equations are

$$
\begin{aligned}
\int_\Omega \nabla u \cdot \nabla v + \int_{\partial\Omega} \lambda \, v &= \int_\Omega f \, v && \text{for every } v, \\
\int_{\partial\Omega} \mu \, u &= \int_{\partial\Omega} \mu \, u_D && \text{for every } \mu.
\end{aligned}
$$

The functions `exact` and `source` write $u_D = x^3 + y^2$ and $f = -6 x - 2$, as in the [first Poisson problem](poisson.md):

```cpp
const fe::Mesh<double, 2> mesh = square(4, fe::Shape::triangle);
const fe::DerivedMesh<double, 1, 2> gamma = fe::boundary(mesh);
const fe::FunctionSpace<double, 2> V(mesh, fe::Family::Lagrange, 3);          // 169 DOFs
const fe::FunctionSpace<double, 1, 2> M(gamma.mesh, fe::Family::Lagrange, 3);  // the multiplier: 48 DOFs
fe::System<double, 2> system;
system.add(V);  // member 0: unknowns 0 to 168
system.add(M);  // member 1: unknowns 169 to 216

auto a = fe::bilinear_form<double>(V, V, 4);
a.add(fe::Operator::grad, fe::Operator::grad, mesh);
auto b = fe::bilinear_form<double>(M, V, 6);  // rows in M, columns in V: the integral of mu u on the boundary
b.add(fe::Operator::value, fe::Operator::value, gamma);
auto bt = fe::bilinear_form<double>(V, M, 6);
bt.add(fe::Operator::value, fe::Operator::value, gamma);
auto f = fe::linear_form<double>(V, 4);
f.add(fe::Operator::value, mesh, source);  // f = -6 x - 2
auto g = fe::linear_form<double>(M, 6);
g.add(fe::Operator::value, gamma, exact);  // u_D

Eigen::SparseMatrix<double> A;  // [A B^T; B 0], with the pattern of the three forms
fe::Matrix<double> B;
fe::assemble(system, {a, b, bt}, {f, g}, A, B);  // 217 x 217, 3769 entries
const Eigen::SparseLU<Eigen::SparseMatrix<double>> lu(A);
const fe::Matrix<double> x = lu.solve(B);
const fe::Vector<double> u = x.col(0).head(V.num_dofs());  // the multiplier is x.col(0).tail(M.num_dofs())
// u differs from the solution with constraints by 2.0e-14, and from the exact solution by 2.0e-14
```

The trace of $V$ on the boundary is $M$, so the multiplier imposes $u = u_D$ exactly where $u_D \text{ is a trace}$ of $P_3$, as here, and the solution is that of the [first Poisson problem](poisson.md) with constraints.

The function `fe::assemble(system, forms, loads, A, B, options)` takes the bilinear forms and the linear forms as two lists between braces. Their forms have different types, so the lists hold `fe::BilinearFormRef<Scalar, T, SpaceDim>` and `fe::LinearFormRef<Scalar, T, SpaceDim>`, to which every form converts implicitly and which keep its address without copying it. `Scalar` comes from $B$, and `T` and `SpaceDim` from the system, so the forms convert without deduction.

The system finds the members of each form by the addresses of its spaces, and places its local matrices at their offsets. Each form keeps its own domains and its own degree. A pair of members without a form gives a zero block, without entries in the pattern of a sparse matrix, and a pair with several forms gets their sum.

The storages are those of the section [Storages and blocks](storages.md), square with `num_dofs()` rows, and a vector of blocks has `num_blocks()` by `num_blocks()` blocks:

```cpp
std::vector<Eigen::SparseMatrix<double>> blocks;
fe::Matrix<double> B2;
fe::assemble(system, {a, b, bt}, {f, g}, blocks, B2);
// blocks of 169 x 169 (2569 entries), 169 x 48 (600), 48 x 169 (600) and 48 x 48 (no entry)
```

$B$ has `num_dofs()` rows and the columns of the linear forms, which must all have the same number of columns. Without a linear form, the list is `{}` and $B$ has no column. A linear form whose space is both the test and the trial space of a bilinear form of the same degree is assembled in the same pass as the first such form, as `fe::assemble(a, l, A, B)` does; the other forms are assembled one after the other. The threads are those of the section [Threads](threads.md), and the result does not depend on their number.

## Constraints

The same function with constraints and a method, `fe::assemble(system, forms, loads, constraints, method, A, B, options)`, applies constraints on the whole system during assembly, as in the section [Constraints during assembly](constraints.md). The constraints have `num_dofs()` unknowns, and those of a member are set with the offset of the member as the argument `first` of the functions of module 4, such as `fe::constrain_trace(constraints, V, u_D, colors, system.offset(0))`. Without a linear form, $B$ has no column and the values $g$ of the constraints are not used.

## When to use a system

A system is needed only when the spaces live on different meshes. A single space or a single product is assembled directly, and a product is the better choice when its fields share a mesh: the mixed Poisson problem of the section [Integration meshes](integration-meshes.md), as a system of `rt` and `dg` with three forms, gives the same matrix and right side, but the pattern of the product also holds the block of $u$ and $v$ of each cell, where the system has no form.

## Errors

The function throws `std::invalid_argument`, before it writes anything, if a space of a form is not a member, if the linear forms do not have the same number of columns, if the constraints do not have `num_dofs()` unknowns, and for the errors of the section [Storages and blocks](storages.md). A form on a space that is not a member gives:

```cpp
fe::assemble(system, {a, w}, {f}, wrong, none);  // w on a P1 space W, which is not a member
// throws "fe: assemble: the test space of form 1 is not a member of the system", and writes nothing
```
