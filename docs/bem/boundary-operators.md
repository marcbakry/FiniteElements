# 40.4 Boundary operators and their assembly

One class, `fe::BoundaryOperator<Scalar, Model>`, serves the hand-made operators and the formulations of the medium level. Its test fields are its row blocks and its trial fields its column blocks. A field (`fe::BoundaryField<T, SpaceDim>`) is a space on the mesh of an interface of the model, with a number of copies (a vector field, numbered copy after copy), an optional basis (a sparse matrix whose columns combine the functions of the space; the block of the field then has as many rows as columns of the basis), and the flag `oriented`, for the fields that change sign with the normal ([section 40.6](several-interfaces.md)). `fe::boundary_operator<Scalar>(model, fields)` makes a Galerkin operator, with the same fields for the rows and the columns, and `fe::boundary_operator<Scalar>(model, tests, trials)` a general one.

## Terms

`add(test, test_op, trial, trial_op, side, kernel, coefficient = 1, product = dot)` adds to the block (test, trial) the term

$$
c \int_{\Gamma_{\text{test}}} \int_{\Gamma_{\text{trial}}} (A_{\text{test}} \, v)(x) \cdot \big( K(x, y) \star (A_{\text{trial}} \, u)(y) \big) \, \mathrm{d}y \, \mathrm{d}x,
$$

where $x$ is on the interface of the test field and $y$ on that of the trial field, $c$ is the coefficient, and $\star$ is the product. The operators are those of module 5 that apply to functions on lines and surfaces: `value`, `grad` (tangential), `div` (surface divergence), `curl` (the scalar curl of $H(\mathrm{curl})$ fields on surfaces) and `curlS` (the surface curl of scalar fields, $\nabla u \times n$). The products are `fe::Product::dot` (a scalar kernel times the identity, or a matrix kernel of the sizes of the operators) and `fe::Product::cross` (a vector kernel $K$, with $v \cdot (K \times u)$).

## Sides and normals

The side (`fe::Side::inside`, `outside` or `both`) names the medium on that side of the interface of the test field. That medium gives the kernel (a family is called with it) and the coefficient (a callable is called with it), and the normals of the term point out of it: those of the mesh for the inside medium, the opposite ones for the outside medium.

`Side::both` adds one term per side. A term in a medium that is not on a side of the interface of the trial field adds nothing. With `Side::both`, a side whose medium has no field adds nothing, and an explicit side whose medium has no field throws.

With this rule, every medium is seen as a bounded domain with its outward normal: the double layer from the inside of a medium has the limit $-\tfrac12 I + K$, whatever the side.

```cpp
// The single layer of the water (Laplace), the identity, and the operator (1/2 I + K) of the rigid sphere, where K
// is the double layer with the normal out of the water.
auto V = fe::boundary_operator<T>(model, {{&p1}});
V.add(0, fe::Operator::value, 0, fe::Operator::value, fe::Side::outside, fe::laplace());
auto M = fe::boundary_operator<T>(model, {{&p1}});
M.add_local(0, fe::Operator::value, 0, fe::Operator::value);
auto A = fe::boundary_operator<T>(model, {{&p1}});
A.add_local(0, fe::Operator::value, 0, fe::Operator::value, 0.5)
    .add(0, fe::Operator::value, 0, fe::Operator::value, fe::Side::outside, fe::laplace(fe::KernelPart::normal_y));
fe::MatrixOptions options;
options.threads = 0;  // every hardware thread; the same bits on one
fe::Matrix<T> v, m, a;
fe::assemble(V, v, options);
fe::assemble(M, m, options);
fe::assemble(A, a, options);
// <V 1, 1> / <1, 1> = 0.999667 (1 on the unit sphere), <(1/2 I + K) 1, 1> / <1, 1> = 1 (1, Gauss)
```

The sphere is the unit sphere cut into 128 curved triangles of order 2, made by a helper of the examples program; the water is at 500 Hz, so $k = 2 \pi / 3$.

The quotients $\langle A 1, 1 \rangle / \langle 1, 1 \rangle$ are the eigenvalues of the operators on the constants, 1 for $V$ on the unit sphere, up to the error of the mesh, whose triangles approach the sphere, and $\tfrac12 + \tfrac12 = 1$ for $\tfrac12 I + K$ by Gauss's lemma, which holds exactly on any closed surface.

`add_local(test, test_op, trial, trial_op, c)` adds the single integral

$$
c \int_\Gamma (A_{\text{test}} \, v) \cdot (A_{\text{trial}} \, u)
$$

over the common mesh $\Gamma$ of the two fields. These are the identity terms of the jump relations. A complex kernel or coefficient in a real operator does not compile, so nothing becomes complex unless the operator is. The members `num_tests()` and `num_trials()` count the fields, `test(i)` and `trial(j)` return them, and `rows()`, `cols()`, `row_offset(i)`, `row_size(i)`, `col_offset(j)` and `col_size(j)` place their blocks. `model()` and `quadrature()` return the arguments of the constructor.

The hypersingular operator of Helmholtz is written in [Maue's form](../getting-started/references.md#boundary-elements), with a coefficient taken from the medium:

```cpp
// <W p, q> = integral of G curlS p . curlS q - k^2 integral of (n_x . n_y) G p q.
auto W = fe::boundary_operator<C>(model, {{&p1}});
W.add(0, fe::Operator::curlS, 0, fe::Operator::curlS, fe::Side::outside, fe::helmholtz())
    .add(0, fe::Operator::value, 0, fe::Operator::value, fe::Side::outside, fe::helmholtz(fe::KernelPart::normals),
         [](const fe::Medium<C>& water) { return -water.wavenumber() * water.wavenumber(); });
fe::DenseMatrix<C> w;  // empty: in RAM or on disk as the budget decides
fe::assemble(W, w, options);
// <W 1, 1> / <1, 1> = -1.20084 + -1.74649 i, exact -1.20015 + -1.74772 i
```

The exact value is $-i k^3 j_0'(k) h_0'(k)$, the eigenvalue of $W$ on the constants of the unit sphere. The surface curl uses the normal of the term, so it changes sign with the side; the products of two of them do not.

## Assembly

`fe::assemble(op, A, options)` assembles into an Eigen matrix or a `DenseMatrix`, with the rule of module 5: an empty storage is sized and filled, a filled one is added into and must have the size of the operator. An empty Eigen matrix that does not fit in the budget of `options.memory` throws `std::runtime_error` before it is allocated; an empty `DenseMatrix` goes to disk as the budget decides, and is then assembled by panels of columns in RAM. [Section 40.6](several-interfaces.md) describes the assembly into a `BlockMatrix`. The assembly runs on `options.threads` threads and gives the same bits for any number of them.

## Integration of the pairs of cells

The assembly loops over the pairs of cells. The integration rules of a pair never depend on the kernel: they give reference points and weights, the kernel is evaluated at them afterwards, on whole batches. `fe::BemQuadrature`, the last argument of the constructors, sets them:

- the pairs of cells more than `near` (2) times the larger diameter apart use the rules of module 0 of degree `degree` (4) on each cell, which have 6 points on a triangle; the values of the operators on each cell are computed once and reused for every pair, and a test cell meets its distant trial cells in batches of about 512 pairs of points;
- among them, the pairs of cells of a surface more than `far` (4) times the larger diameter apart use the rules of degree `far_degree` (2), which have 3 points on a triangle and make these pairs four times cheaper, on the cells where they are accurate enough (see below);
- the pairs between half a diameter and `near` diameters apart use the rules of degree `near_degree` (8) in the same way;
- the closer pairs that do not touch get a tree of sub-pairs: the pairs of parts of the two cells closer than half their size are split into the pairs of their children (4 triangles or quadrangles, 2 lines), at most `subdivisions` (6) times, and the others get the rules of degree `near_degree`, as whole cells half their diameter apart, so that the cost goes where the distance asks for it;
- the touching pairs (identical cells, a common edge, a common vertex) get relative-coordinate rules of [Sauter-Schwab](../getting-started/references.md#boundary-elements) type, built for any pair of shapes and cached per configuration, with `singular_order` (5, 5 and 4) Gauss points per direction: Gauss-Jacobi rules along the rays in 3D, for the $1 / r^2$ of the double layers, tractions and gradients between two cells that meet at an angle as well as for $1 / r$, and rules exact for $p(s) + q(s) \log s$ for the logarithm of 2D. The rules are the same for every kernel. Their points depend only on the configuration of the pair (the shapes, where the shared vertex, edge or face lies in each cell, the order), so the spaces tabulate their functions and their geometry at them once, as at the points of the rules of module 0, and a touching pair costs only the products of these tables with the nodes of its cells, the kernel and the local matrix.

## The far pairs

The rule of degree `far_degree` serves the cells on which it integrates the functions as the one of `degree` does, to $10^{-4}$. This is the case on flat cells, and on curved cells that are small for their curvature. The assembly checks each cell. On spheres of 32 cells of order 3 or 4, for example, 3 points would make an error of $2 \times 10^{-3}$, and these cells keep their 6 points.

The assembly does not compare the cells with the wavelength: the mesh is yours, and so is its size. On a sphere whose wavelength holds 10 cells, this rule makes an error of $2 \times 10^{-5}$ on the matrix, relative to its norm; with 6 cells, the error is about $10^{-4}$, and with 5 cells $2 \times 10^{-4}$. Set `far_degree` to 4 for coarser meshes.

Setting `far_degree` to `degree` removes this rule. Lines never use it, and neither do the potentials of [section 40.9](post-processing.md).

`degree_rule`, a function that returns the degree of the rules of a pair from the distance of its cells, the diameter of the test cell and that of the trial cell, replaces `degree`, `near_degree`, `near` and the rule of the far pairs for the pairs more than half a diameter apart. A kernel that decays faster than these rules can follow takes the path of [section 40.5](more-kernels.md) instead. The rules of the touching pairs, and the point rules of the potentials of [section 40.9](post-processing.md), come from singint, the library of singular integration of the author of the framework, adapted in `modules/bem/src/singular/`.

These degrees and numbers of points are those for functions of degree up to 2. The assembly raises them for each pair of spaces beyond: with $e$ the mean degree of the two spaces, rounded up, minus 2, it adds $e$ to `singular_order` and $2 e$ to `degree` and `near_degree`. The numbers of the far pairs and of the common vertices are for functions of degree up to 1, and grow in the same way from there: with functions of degree 2, the far pairs use `degree` like the others, and the common vertices 5 points. The degree of $\mathrm{RT}_k$ and of the other vector families counts as $k + 1$. With the rules left as they are, $P_4$ functions would lose the single layer to $10^{-2}$; with the raised ones, its error is $2 \times 10^{-5}$ on 32 triangles of order 4.

The accuracy of the rules of the touching pairs is the following, as the distance of the matrix from the one with 13 points per direction, relative to its norm, with $P_1$ functions: on the unit square cut into 8 flat triangles, on the cube cut into 12, whose edges are the hardest case, and on a sphere of 32 curved triangles of order 2.

| `singular_order` | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|
| single layer, square | 6e-5 | 1e-5 | 2e-6 | 3e-7 | 4e-8 |
| single layer, sphere | 8e-6 | 9e-7 | 1e-7 | 1e-8 | 2e-9 |
| double layer, cube | 6e-4 | 1e-4 | 2e-5 | 3e-6 | 5e-7 |
| double layer, sphere | 9e-6 | 1e-6 | 2e-7 | 3e-8 | 5e-9 |
| gradient, cube | 7e-4 | 1e-4 | 2e-5 | 4e-6 | 8e-7 |
| gradient, sphere | 4e-5 | 4e-6 | 3e-7 | 3e-8 | 4e-9 |

The table gives the three numbers of `singular_order` the same value. The cells that only share a vertex are the most frequent neighbours, and the easiest: 4 points for them and 5 for the others, the default, give the same accuracy as 5 points everywhere on the cube and on the square, and at most $3 \times 10^{-6}$ on the sphere. The only case of the tests where it shows is a whole sphere made of 8 triangles of order 4, with $2 \times 10^{-4}$ instead of $4 \times 10^{-5}$ for the single layer. Two lines with a common vertex are as close as two cells with a common edge, so they take the second number.

The cost of a touching pair grows like the fourth power of the order. The integral of $1 / |x - y|$ over the unit square squared is accurate to $2 \times 10^{-5}$ with triangles and $2 \times 10^{-8}$ with quadrangles at the default orders, and the integral of $-\log |x - y|$ over the unit segment squared is exact on one line and accurate to $4 \times 10^{-9}$ on ten. The gradient is strongly singular: its integral over two identical cells exists only as a principal value, which the rules give.

Gauss's lemma, $(\tfrac12 I + K) \, 1 = 0$, is exact on any closed surface and measures the rules alone. At the default rules its residual is $7 \times 10^{-5}$ on the cube of 12 triangles, $4 \times 10^{-7}$ on the same cube of 6 quadrangles, and between $3 \times 10^{-7}$ and $6 \times 10^{-5}$ on spheres of only 8 triangles or 6 quadrangles of order 1 to 4.

High orders pay on few cells: with functions of the order of the cells, the eigenvalues of $V$, $K$ and $W$ on a sphere of 32 triangles are accurate to $7 \times 10^{-2}$, $4 \times 10^{-3}$, $2 \times 10^{-3}$ and $2 \times 10^{-4}$ at orders 1 to 4, which is the error of the geometry.

Between two concentric spheres of radii 1 and 1.02 cut into 128 curved triangles each, whose cells face each other at 5 % of their size, the double layer of the outer sphere tested on the inner one (whose exact value is -1 by Gauss's lemma) is accurate to $10^{-6}$ with the tree of sub-pairs, the accuracy of the rules of degree `near_degree` at half a diameter, and to 1.7 without it (`subdivisions` = 0).

On the machine of the tests (8 cores, 16 hardware threads), the single layer of $P_1$ takes 0.2 seconds on one thread and 0.04 seconds on 8 threads for 128 flat triangles, 1.2 and 0.2 seconds for 512 curved triangles of order 2, and 5.6 and 0.9 seconds for 2048 of them. A touching pair takes about 0.14 ms at the default orders, for about 1900 pairs of points.
