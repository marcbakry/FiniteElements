# Kernels

A kernel gives its values at batches of pairs of points. `fe::KernelPoints<T, SpaceDim>` holds the points $x$ (test) and $y$ (trial), the unit normals `nx` and `ny` of the term (they point out of the medium of the term, [Boundary operators and their assembly](boundary-operators.md)), and $d = x - y$. $d$ is computed without cancellation in the touching pairs, from the Jacobians of the cells along segments through their shared vertex, edge or face, and a kernel should use it for every function of $x - y$, such as $|x - y|$ or the gradient $G'(r) d / r$.

The difference $x - y$ of two close points loses about $\epsilon |x| / |x - y|$ of its relative accuracy, and the rules of the touching pairs bring points to a hundredth of the size of a cell. Measured on the double layer and on the gradient of the Laplace kernel, on a sphere of radius 1 cut into 128 triangles, the matrix computed with $x - y$ differs from the one computed with $d$ by $2 \times 10^{-13}$ (relative to its largest entry) when the sphere is centred at a distance 100 from the origin, and by $2 \times 10^{-9}$ at $10^{6}$, in double precision; in single precision, by $3 \times 10^{-5}$ at 100 and $2 \times 10^{-4}$ at 1000, more than the error of the rules.

Centred at the origin, the two agree to the precision. The coordinates of the mesh themselves carry a rounding error of $\epsilon |x|$, so that $d$ keeps the accuracy at that level and $x - y$ would lose a factor 10 to 100 more: the double layer of a tilted plane at a distance $10^{4}$ from the origin, which vanishes, is $10^{-12}$ of the single layer with $d$, below the rounding of its nodes ($4 \times 10^{-12}$), and $2 \times 10^{-11}$ with $x - y$.

A kernel may also use $x$ and $y$ on their own, for the parts that are smooth near the diagonal, such as a coefficient that varies in space or the phase $e^{i k \cdot y}$ of a periodic Green function; $x$ and $y$ are the exact images of the points of the rules, in every class of pairs. A part that is singular elsewhere than at $x$ = $y$, such as the image term of a half-space, should be written from $d$ too when its point can come close to $x$, as in the example below, where the image of a point near the plane is as close to $x$ as the point itself.

The built-in kernels are the fundamental solutions of Laplace (`fe::Laplace<T, SpaceDim>`, real) and of Helmholtz (`fe::Helmholtz<T, SpaceDim>`, complex, with a complex $k$ if the medium is lossy):

$$
\begin{aligned}
\text{Laplace:} \quad & G = -\frac{\log r}{2 \pi} \ \text{ (2D)}, & G &= \frac{1}{4 \pi r} \ \text{ (3D)}, \\
\text{Helmholtz:} \quad & G = \frac{i}{4} H_0^{(1)}(k r) \ \text{ (2D)}, & G &= \frac{e^{i k r}}{4 \pi r} \ \text{ (3D)}.
\end{aligned}
$$

Each gives a part (`fe::KernelPart`):

- `value`, $G$: the single layer;
- `normal_y`, $\partial G / \partial n_y$: the double layer;
- `normal_x`, $\partial G / \partial n_x$: the adjoint double layer;
- `gradient_x`, $\nabla_x G$, a vector: with `Product::cross`, the operator $K$ of electromagnetism;
- `normals`, $(n_x \cdot n_y) \, G$: the second term of the hypersingular operator in Maue's form.

```cpp
// One pair of points at distance 1, with normals: the parts of the Helmholtz kernel of k = 2.
const fe::KernelPoints<T, 3> p{x, y, nx, ny, d};
fe::Helmholtz<T, 3>{2.0}(p, g);
fe::Helmholtz<T, 3>{2.0, fe::KernelPart::normal_y}(p, dny);
// G = -0.0331159 + 0.0723596 i, dG/dn_y = 0.111603 + 0.138591 i
```

The Hankel functions of complex argument that the 2D Helmholtz kernel needs are the module's own, since the C++ special functions are real only and libc++ has none. Below $|z| = 4$ they come from the power series of $J$ and $Y$, up to $|z| = 20$ from an integral representation evaluated by a generalized Gauss-Laguerre rule, and beyond from the asymptotic expansion of Hankel. They agree with the tables of $J$, $Y$ and $K$ to $10^{-15}$, and across the bounds of their methods to $10^{-12}$. The Helmholtz kernel throws `std::invalid_argument` for $k = 0$ in 2D, where the kernel is the Laplace one.

`info()` returns a `fe::KernelInfo<T>`: the singularity (`weak` like $\log r$ in 2D and $1 / r$ in 3D, `strong` like the gradients and the tractions, `hyper` like $1 / r^3$ in 3D, which the boundary operators refuse), the decay rate ($\operatorname{Im} k$ for Helmholtz), which lets the assembly skip the pairs where the kernel is below $10^{-12}$ of its value at contact and resolve a fast decay ([More kernels, and kernels that decay](more-kernels.md)), and whether the kernel is symmetric, $K(x, y) = K(y, x)^T$ with the normals swapped. The last member, `difference_only`, says that the kernel reads $d$ alone: the assembly then leaves $x$, $y$ and the normals empty, and does not compute them.

The built-in kernels work on blocks of 64 pairs of points, in loops that the compilers vectorize: the Helmholtz kernel takes about 6 ns per pair in 3D on the machine of the tests, and the Laplace kernel 2 ns. In 2D, the Hankel functions take 1 to 3 microseconds.

## Kernels of the user

A kernel is any class with `using Scalar = ...` (T or `std::complex<T>`), `int rows() const` and `int cols() const` ($1 \times 1$ for a scalar, $\mathrm{SpaceDim} \times 1$ for a vector, $a \times b$ for a matrix), `fe::KernelInfo<T> info() const`, and `void operator()(const fe::KernelPoints<T, SpaceDim>& p, fe::MatrixOut<Scalar> values) const`, where `values` is $(\mathtt{rows()} \cdot \mathtt{cols()}) \times n$, the matrix of pair $j$ in column $j$, column-major. It may depend on $x$, $y$ and the normals in any way, not only on $x - y$:

```cpp
/// A kernel of the user: the Helmholtz kernel above a sound-soft plane z = 0, G(x, y) - G(x, y*) with y* the image of y.
class SoftHalfSpace {
 public:
  using Scalar = C;
  explicit SoftHalfSpace(C k) : k_(k) {}
  int rows() const { return 1; }
  int cols() const { return 1; }
  fe::KernelInfo<T> info() const { return {fe::Singularity::weak, std::max(0.0, k_.imag()), true}; }
  void operator()(const fe::KernelPoints<T, 3>& p, fe::MatrixOut<C> values) const {
    // x - y* = (x1 - y1, x2 - y2, x3 + y3): its first rows from d, its last one a sum of two heights of the same sign.
    Eigen::Matrix3Xd e = p.d;
    e.row(2) = p.x.row(2) + p.y.row(2);
    const Eigen::ArrayXd r = p.d.colwise().norm().transpose().array();  // |x - y|, without cancellation
    const Eigen::ArrayXd s = e.colwise().norm().transpose().array();     // |x - y*|, without cancellation either
    const C ik = C(0, 1) * k_;
    values.row(0) = ((ik * r.cast<C>()).exp() / (4 * pi * r) - (ik * s.cast<C>()).exp() / (4 * pi * s)).matrix().transpose();
  }
 private:
  C k_;
};
SoftHalfSpace soft(2.0);
soft(p, v);  // y lies on the plane: the kernel vanishes there
// the soft half-space kernel at a source on the plane: 0
```

The kernels are called on whole batches, never point by point, from several threads at once, so they must not modify shared state. A kernel may also have an `operator==`, which says that two kernels have the same values: the assembly then evaluates equal kernels once for all the terms between the same spaces, as it does for the built-in ones ([Several interfaces](several-interfaces.md)).

## Families

A term takes a kernel or a family: a callable that receives the medium of the term and returns its kernel. `fe::laplace(part)` and `fe::helmholtz(part)` are the families of the kernels of this section, and the section [More kernels, and kernels that decay](more-kernels.md) lists the others; `fe::helmholtz` reads the wavenumber of the medium. A family of the user is a lambda, such as `[](const fe::Medium<C>& m) { return SoftHalfSpace(m.wavenumber()); }`.
