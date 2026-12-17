# 40.9 Post-processing: potentials, fields and media

Once the traces or the currents are known, the fields follow everywhere from the representation formulas. The ready-made formulations give them directly. The class `fe::Potential` lets the user write any other formula, term by term, like an operator with one integral instead of two.

## The fields of the formulations

`pressure` gives the total pressure of an acoustic formulation at any points, and `fields` the total $E$ and $H$ of an electromagnetic one. They find the medium of each point, evaluate what its interfaces radiate into it, and add the incident waves of the sources of this medium. They take the solutions with one column per source, and write one column per source too. `far_field` gives the radiated field in the far zone.

```cpp
// The rigid sphere of section 40.8 in a plane wave; x is the solution of the formulation `acoustics`.
// In front of the ball, behind it, inside it, and on its surface.
fe::PointMatrix<T, 3> points(3, 4);
points.col(0) << 0, 0, -1.5;
points.col(1) << 0, 0, 3;
points.col(2) << 0, 0, 0.5;
points.col(3) << 0, 0, -1;
fe::EvaluationOptions evaluation;
evaluation.threads = 0;
fe::Matrix<C> p(points.cols(), 1);  // one row per point, one column per source
acoustics.pressure(x, points, p, evaluation);
// |p| = 1.12493 in front, exact 1.12571; 1.11129 behind, exact 1.11137; 0 inside; 1.68395 on the surface, exact 1.68624
fe::PointMatrix<T, 3> directions(3, 2);
directions << 0, 0, 0, 0, -1, 1;
fe::Matrix<C> far(2, 1);
acoustics.far_field(x, directions, far, evaluation);
// |p_far| = 0.427973 backwards, exact 0.428816; 0.585166 forwards, exact 0.585977
```

- The fields are 0 in a medium without field, such as a rigid ball or a perfect conductor.
- On an interface, the fields are the limits from its outside medium, or from the inside one when the outside one has no field. So the pressure on a rigid ball is that of the water.
- The far field in the direction $e$ is defined by

    $$
    p(r e) = p_{\text{incident}} + \frac{e^{i k r}}{r} \, p_{\text{far}}(e)
    $$

    when $r$ tends to infinity, with $\sqrt r$ in the place of $r$ in 2D. It is that of the medium which extends to infinity, and the function throws `std::invalid_argument` when this medium has no field. The directions need not be unit vectors.

In electromagnetism, each point has three rows, its three components, in $E$ and in $H$:

```cpp
// The sphere of lossy glass of section 40.8 in a plane wave; x is the solution of the formulation `maxwell`.
const fe::PointMatrix<T, 3> centre = Eigen::Vector3d(0, 0, 0);
fe::Matrix<C> E(3, 1), H(3, 1);  // 3 rows per point, one column per source
maxwell.fields(x, centre, E, H);
// The optical theorem: the extinction from the far field in the direction of the wave.
fe::Matrix<C> far(3, 1);
maxwell.far_field(x, fe::PointMatrix<T, 3>(Eigen::Vector3d(0, 0, 1)), far);
const double extinction = 4 * pi * far(0).imag();  // times |E|^2 / k = 1
// |E| = 0.896167 at the centre, exact 0.897587; extinction 1.51508, exact 1.52206
```

The formulations work in the same way with the classical currents and with the loop-star option. With the option, the fields inside a small glass sphere are accurate to 0.4 % at $k = 10^{-3}$ and at $k = 10^{-7}$, with 128 triangles.

## Potentials of the user

`fe::potential<Scalar>(model, fields, components)` makes a potential with a number of values per point. `add(field, op, side, kernel, coefficient = 1, product = dot, row = 0)` adds the integral

$$
c \int_\Gamma K(x, y) \star (A u)(y) \, \mathrm{d}y,
$$

where $\Gamma$ is the interface, $c$ the coefficient and $\star$ the product. The medium on the given side gives the kernel and the coefficient, the normal points out of this medium, and an oriented field takes its sign, as in the operators. The result goes to the components from `row` on, so that one potential can hold $E$ and $H$. The same pressure as above, by hand, is $p = p_{\text{inc}} - K p$:

```cpp
const auto& p2 = *acoustics.op().trial(0).space;
auto scattered = fe::potential<C>(model, {{&p2}}, 1);
scattered.add(0, fe::Operator::value, fe::Side::outside, fe::helmholtz(fe::KernelPart::normal_y), C(-1));
fe::Matrix<C> values = (C(0, 1) * model.medium(0).wavenumber() * points.row(2).cast<C>()).array().exp().matrix().transpose();
fe::evaluate(scattered, points, x, values, evaluation);  // added to the incident wave
// |p| = 1.12493, 1.11129 by hand, 5e-05 inside
```

`fe::evaluate` adds the potentials to `values`: component $a$ of point $j$ is at the row $\mathtt{components} \cdot j + a$, with one column per column of the coefficients. It does not look for the medium of the points, and the formula gives its value everywhere: here the total pressure in the water, and 0 in the ball. The coefficients of the fields follow each other as the columns of an operator with the same trial fields: `size()` is their number, `offset(i)` the place of those of field $i$, and `components()`, `num_fields()`, `field(i)`, `model()` and `quadrature()` return what the potential was made with.

Every kernel is accepted, those of the user and the hypersingular ones included, such as the dyadic function of Maxwell. There is no normal at the point $x$: a kernel that reads it gets NaN.

## Accuracy near the interfaces

The cells far from a point use the rules of degree `degree`, those closer than `near` diameters the rules of degree `near_degree`, as in the operators. The cells closer than half their size get a polar rule around their closest point, which follows the peak of the kernel at any distance. On an interface, a potential has a different limit on each side.

Each term gets the limit from the side of its medium, whatever its kernel: the close cells are evaluated at three points inside the medium, at 1 to 3 times $10^{-4}$ of a cell, and extrapolated. The points closer than that to the interface are extrapolated too.

The following table gives the errors of Green's formula for a harmonic function and for its gradient, which is exact on any closed surface and so measures the evaluation alone. They are the largest ones over points in a cell, near its edge and at a vertex, from both sides, with the default rules. The distances are relative to the size of the cells.

| Distance | 0.3 | 0.05 | 1e-3 | 1e-7 | 0 |
|---|---|---|---|---|---|
| sphere of 32 triangles of order 3 | 3e-5 | 3e-5 | 2e-5 | 2e-5 | 2e-5 |
| its gradient (hypersingular kernel) | 1e-4 | 3e-4 | 2e-4 | 3e-4 | 3e-4 |
| cube of 12 triangles | 6e-6 | 9e-6 | 5e-6 | 5e-6 | 5e-6 |
| its gradient | 3e-5 | 5e-5 | 5e-5 | 1e-4 | 4e-5 |

The gradient is the hardest case: its kernel goes like $1 / r^3$, and loses its digits next to an interface in single precision. The functions $u$ and the double layers do not.

## Cost

By default, the evaluation has no matrix: every point meets every cell, in parallel over the points, with the same bits for any number of threads. The densities are computed once, and the kernels are evaluated once for up to 32 right sides. On the machine of the tests, with the Helmholtz double layer, a point costs about 15 ns per point of the rules on one thread: 0.19 ms for 2048 triangles.

A point close to the surface takes 0.5 to 2 ms, and a limit on the surface 5 to 10 ms, on one thread. Eight threads divide these times by 4 to 6. For many points and many cells, [section 40.10](ffm.md) gives a faster method.

## The medium of a point

`fe::locate_media(model, points, options)` gives the id of the medium of each point, and -1 on an interface:

```cpp
const std::vector<int> media = fe::locate_media(model, points);
// media 0 0 1 -1
```

It computes the winding number of each closed interface around the points, which is the double layer of the constant 1, so that it needs no ray and has no special case at the edges. The interfaces may be nested, have several parts, or have their normals pointing into the enclosed medium. The open interfaces do not separate media.

A model without closed interface has a single medium around them, and every point gets the medium with a field of the first interface, the outside one if both have a field. Closed interfaces that cross have no consistent answer: the function throws `std::invalid_argument` when it meets a point where they disagree.
