# Error norms

The functions `fe::error_norm` and `fe::cell_errors` of `fe/assembly/errors.hpp`, included by `fe/fe.hpp`, measure the error of a discrete function against a function that the user knows, such as an exact solution. Given an operator $A$ of the section [Operators](operators.md), the function $u_h$ of coefficients $x$ in a space or in a field of a product, and the values of $A u$, `error_norm` returns the $L^2$ norm over the cells of a domain $D$,

$$
\left( \int_D |A u_h - A u|^2 \right)^{1/2},
$$

and `cell_errors` writes the square of that norm on each cell. On each cell, $A u_h$ is computed at the points of the rule as the forms compute their test functions, with the same Jacobians, Piola transforms, normals and engineering shears. The datum $A u$ is subtracted, and the cell gets the sum over its points of the weight times the squared modulus of the difference. The functions build no matrix and make one pass over the cells. They are the following.

- `error_norm(space, x, op, domain, exact, degree, colors, options)` returns the norm on a `FunctionSpace`.
- `error_norm(product, x, field, op, domain, exact, degree, colors, options)` returns the norm on field `field` of a `ProductSpace`, as `add(field, op, ...)` of the forms does. On a field with copies, the components of the operator follow one another copy after copy.
- `cell_errors(space, x, op, domain, exact, degree, squares, colors, options)` and `cell_errors(product, x, field, op, domain, exact, degree, squares, colors, options)` write into `squares` the square of the error of each cell of the domain, and 0 for a cell whose colour is not selected. The vector `squares` has one entry per cell of the domain, and its entries add up to the square of `error_norm` with the same arguments.

The arguments are those of a term of a linear form, with the coefficients in addition.

- The vector $x$ holds the coefficients of every DOF of the space or of the product, constrained or not. It is a `fe::Vector<T>`, or a `fe::Vector<std::complex<T>>` for complex coefficients, and it is read through a view, so a column of a matrix or a block of a vector, such as `x.head(n)`, is read without copy. The result is real in both cases.
- The operator `op` is one of the section [Operators](operators.md), with the checks of `add` of the forms. The operators `normal_derivative`, `normal_component` and `tangential_component` need a domain of dimension SpaceDim - 1.
- The domain is the mesh of the space or a mesh derived from it by `boundary` or `entities`, with the rules of the section [Integration meshes](integration-meshes.md), and the rule is that of its cells.
- The argument `exact` gives $A u$ as the datum of a linear form ([Materials](materials.md)). A number needs an operator of 1 component, a matrix has the components of the operator as rows and 1 column, and a function `f(x, values)` or `f(cell, x, values)` writes one row per component at each point. A function with the cell first receives the index of the cell of the domain, and a function must be callable as const, since several threads call it at once.
- The degree of the rule must be given, as for the forms. It should exceed twice the degree of the space, since the squared error is not a polynomial.
- The argument `colors` selects the cells of the domain by their colours, all of them when it is empty, and `options` gives the number of threads ([Threads](threads.md)). Both may be omitted.

The library does not differentiate the function of the user: for the operator `grad`, the datum is $\nabla u$, for `div`, it is $\operatorname{div} u$, and for `symmetric_gradient`, it is the strain in Voigt notation. In the examples below, $u = \cos(\pi x) \cos(\pi y)$ on the unit square, whose normal derivative vanishes on the boundary, and the functions `exact` and `gradient` write $u$ and $\nabla u$. The discrete function is the interpolant of $u$ in $P_2$, so the errors are those of the interpolation:

```cpp
fe::Mesh<double, 2> mesh = square(8, fe::Shape::triangle);
colour_sides(mesh);                                                    // 1 on y = 0, 2 on x = 1, 3 on y = 1, 4 on x = 0
const fe::FunctionSpace<double, 2> V(mesh, fe::Family::Lagrange, 2);  // 289 DOFs
const fe::Vector<double> u = fe::interpolate(V, exact);

// The L2 error, the H1 seminorm and the H1 norm
const double l2 = fe::error_norm(V, u, fe::Operator::value, mesh, exact, 8);    // 5.47e-04
const double h1 = fe::error_norm(V, u, fe::Operator::grad, mesh, gradient, 8);  // 3.36e-02
const double full = std::hypot(l2, h1);                                          // 3.36e-02
// A relative error: the norm of u is the error of the zero function
const double norm = fe::error_norm(V, fe::Vector<double>::Zero(V.num_dofs()), fe::Operator::value, mesh, exact, 8);
const double relative = l2 / norm;  // the norm is 0.5, and the relative error 1.09e-03
// The norms of u_h and of its gradient: the datum 0, or a zero matrix for an operator of 2 components
const double size = fe::error_norm(V, u, fe::Operator::value, mesh, 0.0, 8);                              // 0.499939
const double energy = fe::error_norm(V, u, fe::Operator::grad, mesh, fe::Matrix<double>::Zero(2, 1), 8);  // 2.22142
```

The $H^1$ norm is the hypot of the $L^2$ norms of the error and of its gradient, one call per operator. The norm of $u$ is the error of the function whose coefficients are all 0, so a relative error needs no other function. The datum 0 gives the norm of $A u_h$ itself. It is a number, which needs an operator of 1 component, so the norm of the gradient takes a zero matrix of 2 rows. The two norms of $u_h$ are close to those of $u$, 1/2 and $\pi / \sqrt 2 = 2.22144$.

## Complex coefficients

Complex coefficients are measured against a datum that may be complex, such as a function that writes a `fe::MatrixOut<std::complex<double>>`, or real. The squared modulus of the complex difference is integrated, so the error is the hypot of the errors of the real and the imaginary parts. Here $w = e^{i \pi x} \cos(\pi y)$, which the function `wave` writes, has the real part $u$, and the function `imaginary` writes its imaginary part $\sin(\pi x) \cos(\pi y)$:

```cpp
using Complex = std::complex<double>;
const fe::Vector<double> s = fe::interpolate(V, imaginary);
fe::Vector<Complex> w(V.num_dofs());
w.real() = u;
w.imag() = s;
const double complex_l2 = fe::error_norm(V, w, fe::Operator::value, mesh, wave, 8);  // 7.73e-04
// the hypot of l2 and of fe::error_norm(V, s, fe::Operator::value, mesh, imaginary, 8), to rounding
```

## Products

On a product, the field comes after $x$, as in the forms. The velocity $v = (\partial u / \partial y, \, -\partial u / \partial x)$, which the function `velocity` writes, has no divergence. It is interpolated into the velocity of Taylor-Hood $P_2$-$P_1$, and $u$ into its pressure:

```cpp
const fe::FunctionSpace<double, 2> p1(mesh, fe::Family::Lagrange, 1);
const fe::ProductSpace<double, 2> th({{&V, 2}, {&p1, 1}});  // 659 DOFs
fe::Vector<double> x(th.num_dofs());
fe::interpolate(th, 0, velocity, x);
fe::interpolate(th, 1, exact, x);
const double velocity_l2 = fe::error_norm(th, x, 0, fe::Operator::value, mesh, velocity, 8);  // 2 rows: 2.43e-03
const double pressure_l2 = fe::error_norm(th, x, 1, fe::Operator::value, mesh, exact, 8);     // 1.56e-02
const double divergence = fe::error_norm(th, x, 0, fe::Operator::div, mesh, 0.0, 8);          // 1.09e-01
```

The divergence of $v$ is 0, so the datum 0 gives the norm of the divergence of $v_h$, which the interpolation does not keep at 0. An $H(\mathrm{div})$ norm is the hypot of the $L^2$ norms of the error and of its divergence. Here $\nabla u$ is interpolated into $\mathrm{RT}_1$, and the function `laplacian` writes $\operatorname{div} \nabla u = -2 \pi^2 u$:

```cpp
const fe::FunctionSpace<double, 2> rt(mesh, fe::Family::RT, 1);
const fe::Vector<double> sigma = fe::interpolate(rt, gradient);
const double sigma_l2 = fe::error_norm(rt, sigma, fe::Operator::value, mesh, gradient, 8);  // 1.41e-02
const double sigma_div = fe::error_norm(rt, sigma, fe::Operator::div, mesh, laplacian, 8);  // 9.84e-02
const double hdiv = std::hypot(sigma_l2, sigma_div);                                        // 9.95e-02
```

## Derived meshes

On a derived mesh, the error is that of the trace of the space, or of a normal operator, as in the forms. The boundary mesh has the colours of the sides, which select the side $x = 1$. A space on the boundary mesh itself is measured on that mesh. The trace of $P_2$ is $P_2$ on each segment, and the interpolant of $u$ in $P_2$ on the boundary mesh is the trace of its interpolant in $V$, since they share their nodes, so both give the same error:

```cpp
const fe::DerivedMesh<double, 1, 2> gamma = fe::boundary(mesh);  // 32 segments, with the colours of the sides
const double trace = fe::error_norm(V, u, fe::Operator::value, gamma, exact, 8);           // 4.91e-04
const double side = fe::error_norm(V, u, fe::Operator::value, gamma, exact, 8, {2});       // x = 1: 2.46e-04
const double flux = fe::error_norm(V, u, fe::Operator::normal_derivative, gamma, 0.0, 8);  // 9.81e-02
// The same trace as a function of P2 on the boundary mesh
const fe::FunctionSpace<double, 1, 2> M(gamma.mesh, fe::Family::Lagrange, 2);  // 64 DOFs
const double on_gamma = fe::error_norm(M, fe::interpolate(M, exact), fe::Operator::value, gamma.mesh, exact, 8);
// on_gamma is the error of the trace, 4.91e-04
```

The four sides have the same error, by symmetry, so the side $x = 1$ has half of the norm on the whole boundary. The normal derivative of $u$ is 0, so the datum 0 gives the norm of the normal derivative of $u_h$.

## Errors of the cells

The squares of the cells serve as error indicators, for adaptive refinement ([Refinement](../mesh/refinement.md)). Here the cells whose squares exceed a tenth of the largest one are refined:

```cpp
fe::Vector<double> squares(mesh.num_cells());
fe::cell_errors(V, u, fe::Operator::grad, mesh, gradient, 8, squares);
std::vector<fe::Index> marked;
for (fe::Index c = 0; c < mesh.num_cells(); ++c)
  if (squares(c) > 0.1 * squares.maxCoeff()) marked.push_back(c);
const fe::Refinement<double, 2, 2> finer = fe::refine(mesh, marked, fe::Conformity::conforming);
// the squares add up to h1^2 within 4.4e-16; 112 of the 128 cells are marked, and finer.mesh has 492 cells
```

The error of this smooth function is spread over the square, so most cells are marked. An exact solution is rarely known where refinement is needed. The user then writes an a posteriori estimator, and `cell_errors` serves to check it on problems whose solution is known.

## Threads and accuracy

The threads share the cells, as for the assembly. Each cell has its own square, and `error_norm` sums the squares in the order of the cells, so its result is the same for any number of threads, to the bit:

```cpp
fe::AssemblyOptions parallel;
parallel.threads = 0;  // every hardware thread
const double h1_parallel = fe::error_norm(V, u, fe::Operator::grad, mesh, gradient, 8, {}, parallel);
// h1_parallel == h1
```

The functions integrate $|A u_h - A u|^2$ itself, so they measure errors down to the rounding of the integrand, as the error of $5.36 \times 10^{-15}$ of [tutorial 6](../tutorials/finite-elements/anisotropic-elasticity.md) shows. The same integral can be written with assembled forms, as

$$
x^T M x - 2 \, x^T b + c,
$$

with the mass matrix $M$ of the operator, the load $b$ of $A u$ and the integral $c$ of $|A u|^2$, but that subtraction loses the digits below about $10^{-8}$ times the norm of $A u$.

The functions do not compute a maximum norm. A maximum over the points of the rule is not the maximum of the error, and the maximum over the DOFs is `(x - fe::interpolate(space, u)).cwiseAbs().maxCoeff()`. They do not weight the error by a material, as an energy norm of elasticity would, and they do not compare two discrete functions on different meshes. Two functions of the same space are compared by passing the difference of their coefficients with the datum 0.

## Errors

The functions throw `std::invalid_argument`, before they compute anything, if $x$ does not have one entry per DOF, if the field is out of range, if the operator does not apply to the field or to the domain, with the messages of the forms, if the domain is not the mesh of the space or a mesh derived from it, if a number or a matrix does not have the components of the operator, if `squares` does not have one entry per cell of the domain, and if the degree or the number of threads is negative. The function `cell_errors` then leaves `squares` as it was. The coefficients of the product, given with the space $V$, give:

```cpp
fe::error_norm(V, x, fe::Operator::value, mesh, exact, 8);  // x of the product th
// throws "fe: error_norm: x has 659 entries, and the space has 289 DOFs"
```
