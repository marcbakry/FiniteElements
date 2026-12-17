# Operators

The enumeration `fe::Operator` names the operator applied to the test or the trial functions in a term. Each operator gives a number of components at each point, and its names and components follow those of `CellValues` ([Values on cells](../space/cell-values/index.md)). On a plain space, they are the following.

- `value` is the value $v$, with 1 component for a scalar family and SpaceDim for $H(\mathrm{div})$ and $H(\mathrm{curl})$.
- `grad` is the gradient of a scalar family, with SpaceDim components, tangential on surfaces and wires.
- `div` is the divergence of $H(\mathrm{div})$, with 1 component.
- `curl` is the curl of $H(\mathrm{curl})$, with 1 component in 2D and 3 in 3D.
- `curlS` is $\nabla v \times n$ of a scalar family, with 3 components in space and 1 in the plane, integrated on cells of dimension SpaceDim - 1: a surface, or the boundary or the facets of a volume ([Integration meshes](integration-meshes.md)).
- `hessian` and `laplacian` are the second derivatives of a scalar family, with $\mathrm{SpaceDim} \times \mathrm{SpaceDim}$ components $\partial^2 v / \partial x_a \, \partial x_b \text{ in component } \mathrm{SpaceDim} \, a + b$ and 1 component, on cells of the dimension of the space.
- `normal_derivative` is $\nabla v \cdot n$ of a scalar family, and `normal_component` and `tangential_component` are $v \cdot n \text{ and } v - (v \cdot n) \, n$ of $H(\mathrm{div})$ and $H(\mathrm{curl})$, integrated on cells of dimension SpaceDim - 1: a surface, or the boundary or the facets of a volume ([Integration meshes](integration-meshes.md)). On a surface, the gradient of module 3 is tangential, so the normal derivative is zero.

On a field with $k$ copies, an operator applies to each copy and the components follow one another, copy after copy: `value` has $k$ times the components of the space, and `grad` has $k \, \mathrm{SpaceDim}$ components, with $\partial u_c / \partial x_a$ in component $\mathrm{SpaceDim} \, c + a$.

On a vector field, that is a scalar space with SpaceDim copies, five operators act on the field as a whole: `div` with 1 component, `curl` with 1 in 2D and 3 in 3D, `symmetric_gradient` with 3 components in 2D and 6 in 3D, and `normal_component` and `tangential_component` on cells of dimension SpaceDim - 1.

The symmetric gradient is the strain in Voigt notation, in the order xx, yy, xy in 2D and xx, yy, zz, yz, xz, xy in 3D, with the engineering shear strains $2 \varepsilon_{xy}$ and so on, so that the energy density is $\varepsilon^T C \varepsilon$ with $C$ the stiffness matrix in Voigt notation.

The function `add(test_field, test_op, trial_field, trial_op, mesh, k, colors)` adds a term between two fields of products, and `add(test_field, test_op, mesh, f, colors, column)` a term of a linear form on one field. The [elasticity problem](../space/products/elasticity.md) of the product spaces is one term with the Voigt stiffness, or two terms with the divergence and the strain:

```cpp
const fe::ProductSpace<double, 2> product({{&q2, 2}}, fe::Numbering::by_node);  // Q2 on 4 x 4 quadrangles
const double lambda = 2, mu = 1;

// sigma = C eps in Voigt notation (xx, yy, xy), with the engineering shear strain 2 eps_xy
fe::Matrix<double> C(3, 3);
C << lambda + 2 * mu, lambda, 0,
     lambda, lambda + 2 * mu, 0,
     0, 0, mu;
auto a = fe::bilinear_form<double>(product, product, 4);
a.add(0, fe::Operator::symmetric_gradient, 0, fe::Operator::symmetric_gradient, mesh, C);

// The same with lambda div(u) div(v) + 2 mu eps(u) : eps(v)
fe::Matrix<double> D = fe::Matrix<double>::Zero(3, 3);
D.diagonal() << 2 * mu, 2 * mu, mu;
auto b = fe::bilinear_form<double>(product, product, 4);
b.add(0, fe::Operator::div, 0, fe::Operator::div, mesh, lambda)
    .add(0, fe::Operator::symmetric_gradient, 0, fe::Operator::symmetric_gradient, mesh, D);
```

Both matrices agree with the matrix assembled by hand as in the section [Elasticity](../space/products/elasticity.md), within $1.3 \times 10^{-16}$ and $2.5 \times 10^{-16}$ relative to its largest entry. The local rows follow `ProductValues` ([Values of every field on a cell](../space/products/values.md)), so the same form serves both numberings.

The function `add` throws `std::invalid_argument` before anything is assembled if an operator does not apply to the family, the field or the dimension. The message names the operator, the field and the reason:

```cpp
auto wrong = fe::bilinear_form<double>(V, V, 4);  // V: Q2, a scalar space
wrong.add(fe::Operator::div, fe::Operator::div, mesh);
// throws "fe: BilinearForm::add: the operator div does not apply to field 0 (1 copy of a space of dimension 2 in dimension 2): it needs an H(div) space or a vector field (a scalar space without l2_piola, with SpaceDim copies)"
```
