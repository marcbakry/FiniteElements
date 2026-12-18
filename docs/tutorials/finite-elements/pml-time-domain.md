# Tutorial 10: Perfectly matched layers in the time domain

This tutorial solves the problem of [tutorial 9](pml-lens.md) in the time domain. A short pulse travels along $e_x$, meets the lens of glass, and is concentrated at the point $(0.75, 0.5)$. It then leaves the unit square, and perfectly matched layers, or PMLs, absorb it.

The tutorial has the same two parts. The first one solves the wave equation, whose operator is the Laplacian, with Lagrange elements. The second one solves Maxwell's equations, whose operator is the curl-curl operator, with the edge elements of Nédélec. An Euler scheme advances both in time. The blocks of code of this page, put one after the other, are a complete program.

The shape of the lens, the scattered field and the idea of the layers are explained in tutorial 9. This page explains what changes with the time: how the layers become differential equations, which Euler scheme suits waves, and how the mass matrices become cheap to invert.

```cpp
#include <fe/fe.hpp>

#include <Eigen/SparseCholesky>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

using Vector = fe::Vector<double>;
using Sparse = Eigen::SparseMatrix<double, Eigen::RowMajor>;  // stored by rows, for fast products with a vector
const double pi = 3.14159265358979323846;
```

## The problem

### The pulse

The speed of the waves is 1 in the air and $1 / \nu$ in the glass, with the refractive index $\nu = 1.5$. With this speed, the angular frequency $\omega$ is also the wavenumber in the air. The incident wave is a pulse $g$ that travels along $e_x$,

$$
u_{\text{inc}}(x, t) = g(t - x), \qquad
g(t) = \exp \Big( -\frac{(t - t_0)^2}{2 w^2} \Big) \cos \big( \omega \, (t - t_0) \big).
$$

It has the wavelength of tutorial 9, $\lambda = 2 \pi / \omega = 0.1$, in an envelope of width $w = 0.1$. Its middle is at $x = 0$ at the time $t_0 = 0.5$. At $t = 0$, the pulse has not reached the lens yet: its amplitude there is $10^{-8}$.

```cpp
/// The incident wave g(t - x): a few oscillations in a Gaussian envelope, which travel along x at the speed 1.
struct Pulse {
  double omega;         // the angular frequency, equal to the wavenumber since the speed is 1
  double width = 0.1;   // the width of the envelope
  double delay = 0.5;   // the time when the middle of the pulse is at x = 0

  double value(double t) const {
    const double s = t - delay, a = s / width;
    return std::exp(-a * a / 2) * std::cos(omega * s);
  }
  double second_derivative(double t) const {
    const double s = t - delay, a = s / width;
    return std::exp(-a * a / 2) * (((a * a - 1) / (width * width) - omega * omega) * std::cos(omega * s) +
                                   2 * a * omega / width * std::sin(omega * s));
  }
};
```

### The scattered field

As in tutorial 9, the unknown is the scattered field $u_s = u - u_{\text{inc}}$. The total field satisfies $\nu^2 \, \partial^2 u / \partial t^2 - \Delta u = 0$, and the incident wave satisfies the same equation with $\nu = 1$, so

$$
\nu^2 \frac{\partial^2 u_s}{\partial t^2} - \Delta u_s = -(\nu^2 - 1) \frac{\partial^2 u_{\text{inc}}}{\partial t^2}.
$$

The source is in the glass only. The field $u_s$ is zero at $t = 0$, and it only leaves the lens, so the layers have nothing else to absorb.

## The layers in the time domain

### From the frequency to the time

In tutorial 9, the layers stretch the coordinate $x$ by the complex factor $s(x) = 1 + i \sigma(x) / k$. Here $k = \omega$, and the time convention is $e^{-i \omega t}$, so a derivative in time is a multiplication by $p = -i \omega$. Since $i / \omega = 1 / p$,

$$
s_x = 1 + \frac{\sigma_x}{p} = \frac{p + \sigma_x}{p}, \qquad
s_y = \frac{p + \sigma_y}{p}, \qquad
\text{with } \sigma_x = \sigma(x) \text{ and } \sigma_y = \sigma(y).
$$

The absorption $\sigma$ does not depend on the frequency. This is why $s$ has the factor $1/k$: the same layers absorb every frequency of the pulse, with the reflection $R$ of tutorial 9.

The rule to go back to the time domain is simple. A product by $p$ is a derivative in time. A quotient by $p + \sigma$ is the solution of a differential equation: $\varphi = a / (p + \sigma)$ means

$$
\frac{\partial \varphi}{\partial t} + \sigma \varphi = a.
$$

This equation has no derivative in space, so it is solved at each point apart. It is the price of the time domain. The coefficients of the layers depend on the frequency, so the field at one time depends on its whole past, through a convolution with $e^{-\sigma t}$. The auxiliary unknown $\varphi$ holds this memory, and the past itself is not stored.

The layers have the width and the absorption of tutorial 9: one wavelength, and a parabola such that $R = 10^{-4}$.

```cpp
/// The absorption of the layers of the given width around the unit square.
struct Layers {
  double width;
  double sigma0;  // the absorption at the outer boundary

  /// sigma(x): 0 for 0 <= x <= 1, and a parabola in the layers.
  double sigma(double x) const {
    const double depth = std::max({0.0, -x, x - 1}) / width;  // from 0 to 1 across a layer
    return sigma0 * depth * depth;
  }
};
```

### The coefficients in the forms

The equations below need numbers and diagonal matrices made of $\sigma_x$ and $\sigma_y$. Exchanging the two coordinates exchanges the two entries of each matrix, so one function $f$ describes both, $\operatorname{diag}(f(\sigma_x, \sigma_y), f(\sigma_y, \sigma_x))$. The following functions make the coefficients of the forms ([Materials](../../assembly/materials.md)):

```cpp
/// A coefficient of the layers for the forms: the number f(sigma_x, sigma_y) at each point.
template <class F>
auto number(const Layers& layers, F f) {
  return [layers, f](fe::PointsIn<double, 2> x, fe::MatrixOut<double> c) {
    for (fe::Index q = 0; q < x.cols(); ++q) c(0, q) = f(layers.sigma(x(0, q)), layers.sigma(x(1, q)));
  };
}

/// The same for the matrix diag(f(sigma_x, sigma_y), f(sigma_y, sigma_x)), column by column.
template <class F>
auto matrix(const Layers& layers, F f) {
  return fe::tensor([layers, f](fe::PointsIn<double, 2> x, fe::MatrixOut<double> c) {
    for (fe::Index q = 0; q < x.cols(); ++q) {
      const double sx = layers.sigma(x(0, q)), sy = layers.sigma(x(1, q));
      c(0, q) = f(sx, sy);
      c(3, q) = f(sy, sx);
    }
  });
}
```

## Which Euler scheme

Without layers, a discrete wave is a sum of modes, and each mode is an oscillator of angular frequency $\omega$, with $u' = v$ and $v' = -\omega^2 u$. The three simplest schemes treat it very differently.

- The forward Euler scheme computes $u^{n+1}$ and $v^{n+1}$ from the old values. It multiplies the amplitude by $\sqrt{1 + (\omega \Delta t)^2}$ at each step. This factor is larger than 1 for every step $\Delta t$, so the scheme is always unstable for waves.
- The backward Euler scheme computes them from the new values. It divides the amplitude by the same factor, so it is always stable, but it damps the wave. It also needs the solution of a linear system at each step. With the step of part one, $1.73 \times 10^{-3}$, the pulse would keep only 3 % of its amplitude after one unit of time.
- The semi-implicit Euler scheme, also called symplectic, computes $v^{n+1}$ from the old $u^n$, and then $u^{n+1}$ from the new $v^{n+1}$:

$$
v^{n+1} = v^n - \Delta t \, \omega^2 u^n, \qquad
u^{n+1} = u^n + \Delta t \, v^{n+1}.
$$

This program uses the last one. It costs the same as the forward scheme, since nothing is implicit in practice. The matrix that gives $(u^{n+1}, v^{n+1})$ from $(u^n, v^n)$ has the determinant 1 and the trace $2 - (\omega \Delta t)^2$. Its two eigenvalues therefore have the modulus 1, and the amplitude is kept, as long as

$$
\omega_{\max} \, \Delta t < 2
$$

for the largest frequency of the discrete problem. Eliminating $v$ shows that the scheme is also more accurate than its name suggests:

$$
\frac{u^{n+1} - 2 u^n + u^{n-1}}{\Delta t^2} = -\omega^2 u^n.
$$

This is the centred scheme of order 2, also called leapfrog. Its relative error on the frequency is $(\omega \Delta t)^2 / 24$, that is $5 \times 10^{-4}$ for the pulse in part one.

The largest eigenvalue $\omega_{\max}^2$ depends on the mesh and on the order. The function `largest_step` finds it with power iterations, and the program takes 0.9 times the largest stable step. Small cells and high orders make it small. The step is the same everywhere, so the smallest cells of the mesh decide for all the others.

```cpp
/// The matrix of a bilinear form.
template <class Form>
Sparse assembled(const Form& form) {
  Sparse A;
  fe::assemble(form, A);
  return A;
}

/// 1 for each unknown, and 0 for those of the outer boundary, where the field is zero.
Vector free_unknowns(const fe::FunctionSpace<double, 2>& V) {
  Vector free = Vector::Ones(V.num_dofs());
  for (const fe::Index j : V.boundary_dofs()) free(j) = 0;
  return free;
}

/// The largest stable step of the scheme, 2 / omega_max, where omega_max^2 is the largest eigenvalue of the operator
/// `apply` (the inverse of the mass matrix times the stiffness matrix), found by power iterations.
template <class Operator>
double largest_step(const Operator& apply, const Vector& free) {
  Vector x = Vector::Random(free.size()).cwiseProduct(free).normalized();
  double eigenvalue = 0;
  for (int i = 0; i < 100; ++i) {
    x = apply(x);
    eigenvalue = x.norm();
    x /= eigenvalue;
  }
  return 2 / std::sqrt(eigenvalue);
}
```

## The lens and its mesh

The structure `Lens` and the function `lens_mesh` are those of [tutorial 9](pml-lens.md#the-mesh), which explains them. The only change is the argument `column` of the mesh. The line $x = 0.35$ of the grid follows the curved side of the lens, and not the line $x = 0.3$. The glass then has five columns of cells, whose largest width is 0.072 and not 0.09, and a lower order is enough.

??? note "The code of the lens and of its mesh"

    ```cpp
    /// The lens: flat on the side of the incident wave, and curved on the other side so that the rays meet at the focus.
    struct Lens {
      double index = 1.5;       // the refractive index nu
      double flat = 0.1;        // the abscissa of the flat side
      double edge = 0.2;        // the abscissa of the curved side at the two ends of the lens
      double half_height = 0.4;
      double focus = 0.75;      // the abscissa of the focus, at mid-height

      /// The abscissa of the curved side at the height y, and `edge` above and below the lens.
      double surface(double y) const {
        const double t = y - 0.5;
        if (std::abs(t) >= half_height) return edge;
        const double D = focus - edge, R = std::hypot(D, half_height), m = index * index - 1, q = index * R - D;
        return edge + (q - std::sqrt(q * q - m * (half_height * half_height - t * t))) / m;
      }
    };

    const int air = 1, glass = 2, layer = 3;  // the colours of the cells

    /// The mesh of the problem: the unit square cut into n x n cells, with `layers` rows of cells around it
    /// for the PMLs. The cells are quadrangles of the given order, and their edges follow the surface of
    /// the lens.
    ///
    ///     y = 1 + width  +-----+-----------------+-----+
    ///                    |  L  |        L        |  L  |     L: the cells of colour `layer`
    ///     y = 1          +-----+-----------------+-----+
    ///                    |     |    +--.         |     |
    ///                    |  L  |    |glass)  air |  L  |     width = layers / n
    ///                    |     |    +--'         |     |
    ///     y = 0          +-----+-----------------+-----+
    ///                    |  L  |        L        |  L  |
    ///                    +-----+-----------------+-----+
    ///                        x = 0             x = 1
    ///
    /// The function starts from a regular grid of squares of side h = 1 / n. Every line of the geometry is
    /// already a line of this grid, except the curved side of the lens. The nodes near the lens then slide
    /// along x, until the line x = `column` of the grid lies on the curved side, and on x = edge above and
    /// below the lens. The cells keep their neighbours and their numbers: only the coordinates of the nodes
    /// change. The position of this line in the grid chooses how many columns of cells the glass gets.
    fe::Mesh<double, 2> lens_mesh(const Lens& lens, int n, int layers, int order,
                                  double column = 0.3) {
      // ---- 1. The reference cell ----
      // The key names the element that gives the cells their shape: Q_order on the quadrangle. A cell of
      // order 4 has 5 x 5 = 25 nodes, and the polynomials of degree 4 through these nodes bend its edges.
      const fe::ElementKey key{fe::Family::Lagrange, fe::Shape::quadrangle, order, {}};
      const fe::ScalarElement<double, 2> element(key);
      // The points of the nodes in the reference square [0, 1]^2, one column per node: the corners (0, 0),
      // (1, 0), (1, 1) and (0, 1), then the nodes of the edges, then those inside. The nodes of every cell
      // must be given in this order.
      const fe::PointMatrix<double, 2>& xi = element.dof_points();

      // ---- 2. The grid ----
      const double h = 1.0 / n;           // the side of a square of the grid
      const int size = n + 2 * layers;    // the number of cells along a side, with the layers on both sides
      const int line = size * order + 1;  // the number of nodes along a side: `order` per cell, plus one

      // The abscissa in the mesh of the point (x, y) of the grid. The line x = `column` goes to the curved
      // side. The flat side and the focus do not move, and the points between them move in proportion, so
      // that no cell is turned over.
      const auto slide = [&](double x, double y) {
        if (x <= lens.flat || x >= lens.focus) return x;  // before the lens, and after the focus
        const double side = lens.surface(y);              // where the curved side is at this height
        if (x <= column)                                  // the glass: from [flat, column] to [flat, side]
          return lens.flat + (x - lens.flat) * (side - lens.flat) / (column - lens.flat);
        // behind the lens: from [column, focus] to [side, focus]
        return lens.focus - (lens.focus - x) * (lens.focus - side) / (lens.focus - column);
      };

      // ---- 3. The nodes and the cells ----
      fe::PointMatrix<double, 2> nodes(2, line * line);  // one column per node: its coordinates
      fe::IndexMatrix cells(xi.cols(), size * size);     // one column per cell: the numbers of its nodes
      std::vector<int> colors(static_cast<std::size_t>(size * size));  // one colour per cell

      for (int j = 0; j < size; ++j)      // the rows of cells, from the bottom
        for (int i = 0; i < size; ++i) {  // the cells of the row, from the left
          const int cell = i + size * j;

          for (Eigen::Index a = 0; a < xi.cols(); ++a) {  // the nodes of the cell, in the order of the element
            // The position of the node in the grid. The cell (i, j) starts at h (i - layers, j - layers),
            // because the first `layers` columns and rows are outside the square, at negative coordinates.
            const double x = h * (i - layers + xi(0, a));
            const double y = h * (j - layers + xi(1, a));

            // The number of the node. The nodes of the whole mesh form a lattice of line x line points,
            // numbered from left to right and then from bottom to top. The node is in the column order * i
            // + order * xi(0, a) of this lattice, rounded because xi is a floating-point number. Two
            // neighbouring cells find the same number for a node of their common edge, and this is what
            // connects them. For example, two cells of order 2:
            //
            //     10--11--12--13--14
            //      |       |       |
            //      5   6   7   8   9        line = 5: the nodes 2, 7 and 12 belong to both cells
            //      |       |       |
            //      0---1---2---3---4
            const int lattice_column = order * i + static_cast<int>(std::lround(order * xi(0, a)));
            const int lattice_row = order * j + static_cast<int>(std::lround(order * xi(1, a)));
            const int node = lattice_column + line * lattice_row;

            // A node shared by several cells is written by each of them, with the same coordinates
            nodes.col(node) << slide(x, y), y;
            cells(a, cell) = node;
          }

          // The colour of the cell, from the position of its centre in the grid, before the nodes slide:
          // there, the lens is the rectangle between the flat side and the line x = `column`
          const double x = h * (i - layers + 0.5), y = h * (j - layers + 0.5);
          int color = air;
          if (x > lens.flat && x < column && std::abs(y - 0.5) < lens.half_height) color = glass;
          if (x < 0 || x > 1 || y < 0 || y > 1) color = layer;
          colors[static_cast<std::size_t>(cell)] = color;
        }

      // ---- 4. The mesh ----
      // The mesh takes the nodes without copying them, then receives the cells and their colours. The edges
      // and their neighbours are found from the numbers of the nodes.
      fe::Mesh<double, 2> mesh(std::move(nodes));
      mesh.add_cells(key, cells, colors);
      mesh.color_names() = {{air, "air"}, {glass, "glass"}, {layer, "layer"}};  // optional: names for the files
      return mesh;
    }
    ```

## What the program observes

The class `Observer` looks at the total field during a simulation. It follows the value at the focus, and it computes its Fourier transform at the frequency $\omega$ with one term per step. Every 0.2, it measures the largest scattered field and writes the total field in a file. The value at a point is a linear form on the vertices of the mesh ([Integration meshes](../../assembly/integration-meshes.md#points)), so it is computed once and is then a product of two vectors.

```cpp
/// What the program observes during a simulation, from the scattered field: the total field at the focus, its Fourier
/// transform at the frequency of the pulse, the size of the scattered field, and files for ParaView.
class Observer {
 public:
  /// Writes the files name_0.vtu, name_1.vtu, ... if the name is not empty.
  Observer(const fe::FunctionSpace<double, 2>& V, const Lens& lens, const Pulse& pulse, const std::string& name)
      : V_(&V), pulse_(pulse), focus_(lens.focus), name_(name) {
    // The last component of the field at the focus is the product of `probe_` with the unknowns: a linear form on the
    // vertices of the mesh, where a rule has one point of weight 1, with a datum that is zero at the other vertices
    const fe::DerivedMesh<double, 0, 2> vertices = fe::entities<0>(V.mesh());
    auto form = fe::linear_form<double>(V, 0);
    form.add(fe::Operator::value, vertices, [&lens](fe::PointsIn<double, 2> x, fe::MatrixOut<double> f) {
      for (fe::Index q = 0; q < x.cols(); ++q)
        f(f.rows() - 1, q) = (x.col(q) - Eigen::Vector2d(lens.focus, 0.5)).norm() < 1e-9 ? 1 : 0;
    });
    fe::assemble(form, probe_);
  }

  /// To be called after each step: u is the scattered field at the time t.
  void observe(const Vector& u, double t, double dt) {
    const double incident = pulse_.value(t - focus_), total = probe_.col(0).dot(u) + incident;
    if (std::abs(total) > peak) {
      peak = std::abs(total);
      peak_time = t;
    }
    const std::complex<double> wave = std::polar(dt, pulse_.omega * t);  // exp(i omega t) dt
    transform_ += total * wave;
    incident_transform_ += incident * wave;

    // Every 0.2, at the closest step
    if (t < frame_interval * static_cast<double>(remaining.size()) - dt / 2) return;
    fe::Matrix<double> field = fe::node_values(*V_, u);  // one column per node
    remaining.push_back(field.colwise().norm().maxCoeff());
    if (name_.empty()) return;
    const fe::PointMatrix<double, 2>& nodes = V_->mesh().nodes();
    for (fe::Index j = 0; j < nodes.cols(); ++j) field(field.rows() - 1, j) += pulse_.value(t - nodes(0, j));
    fe::write_mesh(V_->mesh(), name_ + "_" + std::to_string(remaining.size() - 1) + ".vtu", {{"total field", field}});
  }

  /// The amplitude at the focus for the frequency of the pulse, relative to the incident wave.
  double amplitude() const { return std::abs(transform_) / std::abs(incident_transform_); }

  static constexpr double frame_interval = 0.2;  // the time between two files
  double peak = 0, peak_time = 0;                // the largest total field at the focus, and its time
  std::vector<double> remaining;                 // the largest scattered field, every 0.2

 private:
  const fe::FunctionSpace<double, 2>* V_;
  Pulse pulse_;
  double focus_;
  std::string name_;
  fe::Matrix<double> probe_;
  std::complex<double> transform_ = 0, incident_transform_ = 0;
};
```

## Part one: the wave equation

### The equations in the layers

In the frequency domain, the equation of the scattered field in the layers is

$$
-\operatorname{div}(D \, \nabla u_s) + p^2 \nu^2 s_x s_y \, u_s = -p^2 (\nu^2 - 1) \, u_{\text{inc}},
\qquad
D = \begin{pmatrix} s_y / s_x & 0 \\ 0 & s_x / s_y \end{pmatrix}.
$$

It is the equation of tutorial 9, with $-k^2 = p^2$. The two coefficients of the layers become, with the values of $s_x$ and $s_y$,

$$
p^2 s_x s_y = p^2 + (\sigma_x + \sigma_y) \, p + \sigma_x \sigma_y,
\qquad
\frac{s_y}{s_x} = \frac{p + \sigma_y}{p + \sigma_x} = 1 + \frac{\sigma_y - \sigma_x}{p + \sigma_x}.
$$

The first one is a polynomial in $p$, so it only gives derivatives in time. The second one has a quotient by $p + \sigma_x$, so it needs an auxiliary unknown. Let $\varphi$ be the vector field $(D - I) \, \nabla u_s$. With the matrices

$$
\Sigma = \begin{pmatrix} \sigma_x & 0 \\ 0 & \sigma_y \end{pmatrix}, \qquad
\Gamma = \begin{pmatrix} \sigma_y - \sigma_x & 0 \\ 0 & \sigma_x - \sigma_y \end{pmatrix},
$$

the equations in the time domain are the following, with $v = \partial u_s / \partial t$:

$$
\begin{aligned}
\nu^2 \frac{\partial v}{\partial t} + (\sigma_x + \sigma_y) \, v + \sigma_x \sigma_y \, u_s - \operatorname{div}(\nabla u_s + \varphi)
&= -(\nu^2 - 1) \frac{\partial^2 u_{\text{inc}}}{\partial t^2}, \\
\frac{\partial u_s}{\partial t} &= v, \\
\frac{\partial \varphi}{\partial t} + \Sigma \varphi &= \Gamma \, \nabla u_s.
\end{aligned}
$$

This is the form of [Grote and Sim](../../getting-started/references.md#waves). In the square, $\sigma_x = \sigma_y = 0$, so $\varphi$ stays zero and the first equation is the wave equation. The layers add a damping, a term without derivative, and one vector field.

### The weak form

The functions $u_s$ and $v$ vanish on the outer boundary of the layers. For every $w$ that vanishes there, and for every vector field $\psi$,

$$
\begin{aligned}
\int \nu^2 \frac{\partial v}{\partial t} w + \int (\sigma_x + \sigma_y) \, v \, w + \int \sigma_x \sigma_y \, u_s \, w
+ \int \nabla u_s \cdot \nabla w + \int \varphi \cdot \nabla w
&= -(\nu^2 - 1) \int_{\text{glass}} \frac{\partial^2 u_{\text{inc}}}{\partial t^2} w, \\
\int \frac{\partial \varphi}{\partial t} \cdot \psi + \int (\Sigma \varphi) \cdot \psi &= \int (\Gamma \, \nabla u_s) \cdot \psi.
\end{aligned}
$$

The field $\varphi$ has no derivative in space, so it can be discontinuous, as the gradient of a discrete function is.

### Mass matrices that are diagonal

Each step needs the inverse of the mass matrix. Two choices of points make every matrix to invert diagonal.

The unknowns of $u_s$ and $v$ are the values at the Gauss-Lobatto points of the cells. The Gauss-Lobatto rule has the same points, and at these points all the basis functions but one vanish, so the mass matrix computed with this rule is diagonal. This is the method of the spectral elements. The entry of a basis function $w_i$ is then the weight of its point times the Jacobian, and it is also the integral of $w_i$, which the rule computes exactly on these cells. A linear form therefore gives the whole diagonal. The program uses one form with three columns, for the coefficients $\nu^2$, $\sigma_x + \sigma_y$ and $\sigma_x \sigma_y$.

The unknowns of $\varphi$ are the values at the Gauss points of the cells, in the family `DG_points`. A form whose degree is twice the order plus one uses the rule with the same points, so the matrices between two functions $\varphi$ and $\psi$ are diagonal too. In other words, the equation of $\varphi$ is solved at each point of the rule.

### The scheme

Let $M$, $M_1$ and $M_2$ be the diagonal matrices of the coefficients $\nu^2$, $\sigma_x + \sigma_y$ and $\sigma_x \sigma_y$, $K$ the stiffness matrix, $G$ the matrix of $\varphi \cdot \nabla w$, $N$ that of $(\Gamma \nabla u) \cdot \psi$, and $M_\varphi$ and $S$ the diagonal matrices of $\varphi$ with the coefficients 1 and $\Sigma$. One step of the semi-implicit Euler scheme is

$$
\begin{aligned}
(M + \Delta t \, M_1) \, v^{n+1} &= M v^n + \Delta t \, \big( f^n - M_2 u^n - K u^n - G \varphi^n \big), \\
u^{n+1} &= u^n + \Delta t \, v^{n+1}, \\
(M_\varphi + \Delta t \, S) \, \varphi^{n+1} &= M_\varphi \varphi^n + \Delta t \, N u^{n+1}.
\end{aligned}
$$

Each line uses the values that the lines before it have just computed. The absorption is taken at the new time, on the left, so it does not limit the step however strong it is, and it costs nothing because the matrices are diagonal. A step is then three products with sparse matrices and a few operations on vectors.

```cpp
/// Part one: the wave equation, for the scattered field in Q_order, up to the time `duration`.
Observer solve_wave(const fe::Mesh<double, 2>& mesh, const Lens& lens, const Layers& layers, const Pulse& pulse,
                    int order, double duration, const std::string& name = "") {
  // u and v = du/dt are in V, with their unknowns at the Gauss-Lobatto points; phi is a vector field with its unknowns
  // at the Gauss points of the cells
  fe::SpaceOptions lobatto, gauss;
  lobatto.element.nodes = fe::NodeFamily::gauss_lobatto;
  gauss.element.nodes = fe::NodeFamily::gauss;
  const fe::FunctionSpace<double, 2> V(mesh, fe::Family::Lagrange, order, lobatto);
  const fe::FunctionSpace<double, 2> points(mesh, fe::Family::DG_points, order, gauss);
  const fe::ProductSpace<double, 2> U({{&V}}), Phi({{&points, 2}});

  // ---- The matrices of u that are diagonal: the integral of each basis function times a coefficient ----
  const double contrast = lens.index * lens.index - 1;  // nu^2 - 1
  auto lumped = fe::linear_form<double>(V, 2 * order + 2, 3);
  lumped.add(fe::Operator::value, mesh, 1.0)
      .add(fe::Operator::value, mesh, contrast, {glass})
      .add(fe::Operator::value, mesh, number(layers, [](double sx, double sy) { return sx + sy; }), {layer}, 1)
      .add(fe::Operator::value, mesh, number(layers, [](double sx, double sy) { return sx * sy; }), {layer}, 2);
  fe::Matrix<double> diagonals;
  fe::assemble(lumped, diagonals);
  const Vector mass = diagonals.col(0), sum = diagonals.col(1), product = diagonals.col(2);

  // ---- The other matrices ----
  // With the degree 2 order + 1, the rule of a cell is made of the Gauss points of phi, so the matrices between two
  // functions of Phi are diagonal
  const int degree = 2 * order + 1;
  auto stiffness = fe::bilinear_form<double>(V, V, degree);
  stiffness.add(fe::Operator::grad, fe::Operator::grad, mesh);
  auto coupling = fe::bilinear_form<double>(U, Phi, degree);  // phi . grad w
  coupling.add(0, fe::Operator::grad, 0, fe::Operator::value, mesh, 1.0, {layer});
  auto exchange = fe::bilinear_form<double>(Phi, U, degree);  // (Gamma grad u) . psi
  exchange.add(0, fe::Operator::value, 0, fe::Operator::grad, mesh,
               matrix(layers, [](double sx, double sy) { return sy - sx; }), {layer});
  auto phi_mass = fe::bilinear_form<double>(Phi, Phi, degree);
  phi_mass.add(0, fe::Operator::value, 0, fe::Operator::value, mesh);
  auto phi_decay = fe::bilinear_form<double>(Phi, Phi, degree);  // (Sigma phi) . psi
  phi_decay.add(0, fe::Operator::value, 0, fe::Operator::value, mesh,
                matrix(layers, [](double sx, double) { return sx; }), {layer});
  const Sparse K = assembled(stiffness), G = assembled(coupling), N = assembled(exchange);
  const Vector M_phi = assembled(phi_mass).diagonal(), S_phi = assembled(phi_decay).diagonal();

  // ---- The time step ----
  const Vector free = free_unknowns(V);
  const Vector inverse_mass = free.cwiseQuotient(mass);
  const double limit = largest_step([&](const Vector& x) { return Vector((K * x).cwiseProduct(inverse_mass)); }, free);
  const int steps = static_cast<int>(std::ceil(duration / (0.9 * limit)));
  const double dt = duration / steps;

  // ---- The source, at the time t ----
  double t = 0;
  auto source = fe::linear_form<double>(V, 2 * order + 2);
  source.add(fe::Operator::value, mesh, [&t, &pulse, contrast](fe::PointsIn<double, 2> x, fe::MatrixOut<double> f) {
    for (fe::Index q = 0; q < x.cols(); ++q) f(0, q) = -contrast * pulse.second_derivative(t - x(0, q));
  }, {glass});

  // ---- The scheme ----
  const Vector v_divisor = free.cwiseQuotient(mass + dt * sum);  // zero on the outer boundary, where v = 0
  const Vector phi_divisor = (M_phi + dt * S_phi).cwiseInverse();
  Vector u = Vector::Zero(V.num_dofs()), v = u, phi = Vector::Zero(Phi.num_dofs()), r;
  fe::Matrix<double> f;
  Observer observer(V, lens, pulse, name);
  for (int i = 0; i < steps; ++i) {
    t = i * dt;
    f.setZero();  // assemble adds to a matrix that is not empty
    fe::assemble(source, f);
    // v at the new time, from the forces at the old one
    r = f.col(0) - product.cwiseProduct(u);
    r.noalias() -= K * u;
    r.noalias() -= G * phi;
    v = (mass.cwiseProduct(v) + dt * r).cwiseProduct(v_divisor);
    // u at the new time, from the new v
    u += dt * v;
    // phi at the new time, from the new u
    r.noalias() = N * u;
    phi = (M_phi.cwiseProduct(phi) + dt * r).cwiseProduct(phi_divisor);
    observer.observe(u, t + dt, dt);
  }
  std::printf("%lld unknowns for u, %d steps of %.2e\n", static_cast<long long>(V.num_dofs()), steps, dt);
  return observer;
}
```

The source depends on the time, so it is assembled at each step, on the cells of the glass only. The lambda reads the variable `t` by reference, so the form is built once.

## Part two: Maxwell's equations

### The model

The curl-curl equation of tutorial 9 comes from Maxwell's equations, which have the first order in time. With $E = (E_x, E_y)$ the electric field in the plane, $H$ the magnetic field perpendicular to it, and units in which the speed and the impedance of the air are 1, they are

$$
\nu^2 \frac{\partial E}{\partial t} = \operatorname{curl} H, \qquad
\frac{\partial H}{\partial t} = -\operatorname{curl} E,
$$

where $\operatorname{curl} H = (\partial H / \partial y, -\partial H / \partial x)$ and $\operatorname{curl} E = \partial E_y / \partial x - \partial E_x / \partial y$. Eliminating $H$ gives the curl-curl equation in the time domain,

$$
\nu^2 \frac{\partial^2 E}{\partial t^2} + \operatorname{curl} (\operatorname{curl} E) = 0.
$$

The system of the first order is already in the form that the Euler scheme needs, with $H$ in the role that $v$ plays in part one, so the program keeps it. The incident wave is $E_{\text{inc}} = e_y \, g(t - x)$ and $H_{\text{inc}} = g(t - x)$. The scattered field satisfies the same equations, with the source $-(\nu^2 - 1) \, \partial E_{\text{inc}} / \partial t$ in the first one.

### The equations in the layers

Tutorial 9 finds the matrix $D$ in front of $E$ and the factor $1 / (s_x s_y)$ in front of its curl. In the frequency domain, this is the system

$$
p \, \nu^2 D E = \operatorname{curl} H, \qquad
p \, s_x s_y \, H = -\operatorname{curl} E.
$$

In the first equation, the component along $x$ has the coefficient

$$
p \, \frac{s_y}{s_x} = p + (\sigma_y - \sigma_x) \, \frac{p}{p + \sigma_x} = p + \frac{\sigma_y - \sigma_x}{s_x}.
$$

The auxiliary field is therefore $F = (E_x / s_x, E_y / s_y)$. It has a meaning: it is the field $\tilde E$ of tutorial 9, the electric field in the stretched coordinates, while $E$ is its covariant transform. In the time domain, $(p + \sigma_x) F_x = p \, E_x$ is a differential equation. In the second equation,

$$
p \, s_x s_y = p + (\sigma_x + \sigma_y) + \frac{\sigma_x \sigma_y}{p},
$$

and the quotient by $p$ is an integral in time, $P = \int H \, \mathrm{d}t$, which matters in the corners only. With the matrices $\Sigma$ and $\Gamma$ of part one, the system is

$$
\begin{aligned}
\nu^2 \frac{\partial E}{\partial t} + \Gamma F - \operatorname{curl} H &= -(\nu^2 - 1) \frac{\partial E_{\text{inc}}}{\partial t}, \\
\frac{\partial F}{\partial t} + \Sigma F &= \frac{\partial E}{\partial t}, \\
\frac{\partial H}{\partial t} + (\sigma_x + \sigma_y) \, H + \sigma_x \sigma_y \, P &= -\operatorname{curl} E, \\
\frac{\partial P}{\partial t} &= H.
\end{aligned}
$$

### The weak form

The tangential component of $E$ vanishes on the outer boundary. An integration by parts moves the curl of $H$ to the test function, so $H$ needs no continuity. For every $V$ whose tangential component vanishes on the outer boundary, and for every $Q$,

$$
\begin{aligned}
\int \nu^2 \frac{\partial E}{\partial t} \cdot V + \int (\Gamma F) \cdot V - \int H \operatorname{curl} V
&= -(\nu^2 - 1) \int_{\text{glass}} \frac{\partial E_{\text{inc}}}{\partial t} \cdot V, \\
\int \frac{\partial H}{\partial t} Q + \int (\sigma_x + \sigma_y) \, H \, Q + \int \sigma_x \sigma_y \, P \, Q &= -\int \operatorname{curl} E \; Q.
\end{aligned}
$$

The field $E$ is in the space `N1`, for the reasons that tutorial 9 gives. The fields $H$ and $P$ are in a discontinuous space with the map `l2_piola`, which contains the curls of the functions of `N1` ([Creating a space](../../space/creating.md)). Eliminating $H$ then gives exactly the discrete curl-curl operator. Their unknowns and those of $F$ are at Gauss points, so their matrices are diagonal.

The mass matrix of $E$ is different. The functions of `N1` are vectors in directions that change with the cell, so no simple rule makes their matrix diagonal. The program computes its Cholesky decomposition once, and solves two triangular systems at each step. This is half of the time of part two.

### The scheme

With $M$ the mass matrix of $E$, $R$ the matrix of $\operatorname{curl} E \; Q$, $G$ that of $(\Gamma F) \cdot V$, and the diagonal matrices written as their coefficients, one step is

$$
\begin{aligned}
M \, (E^{n+1} - E^n) &= \Delta t \, \big( f^n + R^T H^n - G F^n \big), \\
(1 + \Delta t \, \Sigma) \, F^{n+1} &= F^n + E^{n+1} - E^n, \\
(1 + \Delta t \, (\sigma_x + \sigma_y)) \, H^{n+1} &= H^n - \Delta t \, \big( \operatorname{curl} E^{n+1} + \sigma_x \sigma_y P^n \big), \\
P^{n+1} &= P^n + \Delta t \, H^{n+1}.
\end{aligned}
$$

The second line holds at the Gauss points. In this scheme, $E^{n+1}$ comes from the old $H$ and $H^{n+1}$ from the new $E$, as $v$ and $u$ do in part one. It is the scheme of order 2 in which $H$ is known half a step after $E$, so the source must also be taken in the middle of the step. The source is a derivative in time, so its mean over the step is known exactly:

$$
f = -(\nu^2 - 1) \, \frac{E_{\text{inc}}(t + \Delta t) - E_{\text{inc}}(t)}{\Delta t}.
$$

The value at the beginning of the step would shift the scattered field by half a step with respect to the incident wave. This small shift is visible: it changes the amplitude at the focus by 1 %.

```cpp
/// Part two: Maxwell's equations, for the scattered electric field in N1 of the given order, up to the time `duration`.
Observer solve_maxwell(const fe::Mesh<double, 2>& mesh, const Lens& lens, const Layers& layers, const Pulse& pulse,
                       int order, double duration, const std::string& name = "") {
  // E is in V, H in Q, and the auxiliary field F of the layers has its unknowns at Gauss points. With the map l2_piola,
  // Q contains the curls of V.
  fe::SpaceOptions gauss, piola;
  gauss.element.nodes = fe::NodeFamily::gauss;
  piola.element.nodes = fe::NodeFamily::gauss;
  piola.l2_piola = true;
  const fe::FunctionSpace<double, 2> V(mesh, fe::Family::N1, order);
  const fe::FunctionSpace<double, 2> Q(mesh, fe::Family::DG_points, order, piola);
  const fe::FunctionSpace<double, 2> points(mesh, fe::Family::DG_points, order + 1, gauss);
  const fe::ProductSpace<double, 2> E_space({{&V}}), F_space({{&points, 2}});

  // ---- The mass matrix of E, which is not diagonal: its decomposition serves at every step ----
  const double contrast = lens.index * lens.index - 1;  // nu^2 - 1
  auto mass = fe::bilinear_form<double>(V, V, 2 * order + 4);
  mass.add(fe::Operator::value, fe::Operator::value, mesh)
      .add(fe::Operator::value, fe::Operator::value, mesh, contrast, {glass});
  fe::AffineConstraints<double> conductor(V.num_dofs());  // E x n = 0 on the outer boundary
  fe::constrain_trace(conductor, V);
  conductor.close();
  Eigen::SparseMatrix<double> M;
  fe::assemble(mass, conductor, fe::ConstraintMethod::elimination, M);
  const Eigen::SimplicialLLT<Eigen::SparseMatrix<double>> llt(M);

  // ---- The matrices of H: diagonal, except that of the curl ----
  auto curl = fe::bilinear_form<double>(Q, V, 2 * order + 1);
  curl.add(fe::Operator::value, fe::Operator::curl, mesh);
  auto h_mass = fe::bilinear_form<double>(Q, Q, 2 * order + 1);
  h_mass.add(fe::Operator::value, fe::Operator::value, mesh);
  auto h_sum = fe::bilinear_form<double>(Q, Q, 2 * order + 1);
  h_sum.add(fe::Operator::value, fe::Operator::value, mesh,
            number(layers, [](double sx, double sy) { return sx + sy; }), {layer});
  auto h_product = fe::bilinear_form<double>(Q, Q, 2 * order + 1);
  h_product.add(fe::Operator::value, fe::Operator::value, mesh,
                number(layers, [](double sx, double sy) { return sx * sy; }), {layer});
  const Sparse R = assembled(curl), R_transpose = R.transpose();
  const Vector M_h = assembled(h_mass).diagonal(), sum = assembled(h_sum).diagonal();
  const Vector product = assembled(h_product).diagonal();

  // ---- The matrices of F ----
  const int degree = 2 * order + 3;
  auto coupling = fe::bilinear_form<double>(E_space, F_space, degree);  // (Gamma F) . V
  coupling.add(0, fe::Operator::value, 0, fe::Operator::value, mesh,
               matrix(layers, [](double sx, double sy) { return sy - sx; }), {layer});
  auto values = fe::bilinear_form<double>(F_space, E_space, degree);  // E . W
  values.add(0, fe::Operator::value, 0, fe::Operator::value, mesh, 1.0, {layer});
  auto f_mass = fe::bilinear_form<double>(F_space, F_space, degree);
  f_mass.add(0, fe::Operator::value, 0, fe::Operator::value, mesh);
  auto f_decay = fe::bilinear_form<double>(F_space, F_space, degree);  // (Sigma F) . W
  f_decay.add(0, fe::Operator::value, 0, fe::Operator::value, mesh,
              matrix(layers, [](double sx, double) { return sx; }), {layer});
  const Sparse G = assembled(coupling), N = assembled(values);
  const Vector M_f = assembled(f_mass).diagonal(), S_f = assembled(f_decay).diagonal();

  // ---- The time step ----
  const Vector free = free_unknowns(V);
  const auto curl_curl = [&](const Vector& x) {
    const Vector h = (R * x).cwiseQuotient(M_h);
    return Vector(llt.solve((R_transpose * h).cwiseProduct(free)));
  };
  const int steps = static_cast<int>(std::ceil(duration / (0.9 * largest_step(curl_curl, free))));
  const double dt = duration / steps;

  // ---- The source: its mean between the times t and t + dt ----
  double t = 0;
  auto source = fe::linear_form<double>(V, 2 * order + 4);
  source.add(fe::Operator::value, mesh, [&t, &pulse, contrast, dt](fe::PointsIn<double, 2> x, fe::MatrixOut<double> f) {
    for (fe::Index q = 0; q < x.cols(); ++q)
      f(1, q) = -contrast * (pulse.value(t + dt - x(0, q)) - pulse.value(t - x(0, q))) / dt;  // along e_y
  }, {glass});

  // ---- The scheme ----
  const Vector h_divisor = (M_h + dt * sum).cwiseInverse(), f_divisor = (M_f + dt * S_f).cwiseInverse();
  Vector E = Vector::Zero(V.num_dofs()), H = Vector::Zero(Q.num_dofs()), P = H, F = Vector::Zero(F_space.num_dofs());
  Vector r, change;
  fe::Matrix<double> f;
  Observer observer(V, lens, pulse, name);
  for (int i = 0; i < steps; ++i) {
    t = i * dt;
    f.setZero();  // assemble adds to a matrix that is not empty
    fe::assemble(source, f);
    // E at the new time, from the old H and F
    r = f.col(0);
    r.noalias() += R_transpose * H;
    r.noalias() -= G * F;
    change = dt * llt.solve(r.cwiseProduct(free));
    E += change;
    // F at the new time, from the change of E
    r.noalias() = N * change;
    F = (M_f.cwiseProduct(F) + r).cwiseProduct(f_divisor);
    // H at the new time, from the new E, and P, the integral of H in time
    r.noalias() = R * E;
    r += product.cwiseProduct(P);
    H = (M_h.cwiseProduct(H) - dt * r).cwiseProduct(h_divisor);
    P += dt * H;
    observer.observe(E, t + dt, dt);
  }
  std::printf("%lld unknowns for E, %d steps of %.2e\n", static_cast<long long>(V.num_dofs()), steps, dt);
  return observer;
}
```

## The program

The program solves part one with the layers of tutorial 9, then with layers twice as wide, and then without absorption. It solves part two with the layers of tutorial 9. The orders 5 for the Lagrange elements and 4 for `N1` both give functions of degree 5.

```cpp
void print(const Observer& result) {
  std::printf("  at the focus: amplitude %.3f at the frequency of the pulse, peak %.3f at t = %.2f\n",
              result.amplitude(), result.peak, result.peak_time);
  std::printf("  largest scattered field at t = 1, 2, 3 and 4: %.1e, %.1e, %.1e, %.1e\n", result.remaining[5],
              result.remaining[10], result.remaining[15], result.remaining[20]);
}

int main() {
  const double wavelength = 0.1, duration = 4;
  const Pulse pulse{2 * pi / wavelength};
  const Lens lens;
  const int n = 20;  // 20 x 20 cells in the square

  // `rows` rows of cells in the layers, with the absorption that gives the reflection R at normal incidence
  const auto make_layers = [&](int rows, double R) {
    const double width = double(rows) / n;
    return Layers{width, -3 * std::log(R) / (2 * width)};
  };
  const fe::Mesh<double, 2> mesh = lens_mesh(lens, n, 2, 4, 0.35);  // layers of one wavelength, cells of order 4

  std::printf("Wave equation, order 5\n");
  const Observer wave = solve_wave(mesh, lens, make_layers(2, 1e-4), pulse, 5, duration, "guide_pulse_wave");
  print(wave);
  std::printf("The same with layers of 4 rows of cells\n");
  const fe::Mesh<double, 2> wide = lens_mesh(lens, n, 4, 4, 0.35);
  const Observer wide_layers = solve_wave(wide, lens, make_layers(4, 1e-4), pulse, 5, duration);
  print(wide_layers);
  std::printf("The same without absorption\n");
  const Observer mirror = solve_wave(mesh, lens, make_layers(2, 1), pulse, 5, duration);
  print(mirror);
  std::printf("Maxwell's equations, order 4\n");
  const Observer maxwell = solve_maxwell(mesh, lens, make_layers(2, 1e-4), pulse, 4, duration, "guide_pulse_maxwell");
  print(maxwell);
  return 0;
}
```

The program prints the following lines, in about 35 seconds in Release:

```text
Wave equation, order 5
14641 unknowns for u, 2318 steps of 1.73e-03
  at the focus: amplitude 2.860 at the frequency of the pulse, peak 2.708 at t = 1.42
  largest scattered field at t = 1, 2, 3 and 4: 1.7e+00, 1.2e+00, 2.4e-01, 2.5e-02
The same with layers of 4 rows of cells
19881 unknowns for u, 2316 steps of 1.73e-03
  at the focus: amplitude 2.859 at the frequency of the pulse, peak 2.708 at t = 1.42
  largest scattered field at t = 1, 2, 3 and 4: 1.7e+00, 1.2e+00, 2.4e-01, 2.5e-02
The same without absorption
14641 unknowns for u, 2317 steps of 1.73e-03
  at the focus: amplitude 3.135 at the frequency of the pulse, peak 2.707 at t = 1.42
  largest scattered field at t = 1, 2, 3 and 4: 1.7e+00, 1.2e+00, 4.1e+00, 2.0e+00
Maxwell's equations, order 4
29040 unknowns for E, 3162 steps of 1.27e-03
  at the focus: amplitude 2.690 at the frequency of the pulse, peak 2.718 at t = 1.42
  largest scattered field at t = 1, 2, 3 and 4: 1.9e+00, 8.6e-01, 1.1e-01, 8.4e-03
```

## The results

<figure markdown="span">
  ![The pulse at four times, in the two parts of the tutorial](images/pml-time-domain-fields.png){ width="100%" }
  <figcaption markdown="span">The total field at four times, for part one (top) and part two (bottom). The pulse crosses the lens, is concentrated at the focus, and leaves the square. The solid line is the lens, the dashed line is the square, with the layers outside, and the cross is the point $(0.75, 0.5)$.</figcaption>
</figure>

### The pulse and the focus

The optical path from $x = 0$ to the focus, through the middle of the lens, is $0.1 + 0.36 \, \nu + 0.29 = 0.93$. The middle of the pulse should then reach the focus at $t = 0.5 + 0.93 = 1.43$, and the largest value is observed at $t = 1.42$. It is 2.7 times the amplitude of the incident pulse.

The figure shows the paths of the waves better than a solution at one frequency does. Beside the lens, the pulse travels in the air and arrives first. In part one, a part of the pulse is reflected by the curved side and stays in the glass, where it is still visible at $t = 1.8$. In part two, this reflection is very weak. This is the Brewster effect, which tutorial 9 sees as a pattern of interferences.

### The same amplitudes as in the frequency domain

The Fourier transform of the total field, $\hat u(x, \omega) = \int u(x, t) \, e^{i \omega t} \, \mathrm{d}t$, satisfies the equation of tutorial 9 with the incident wave $\hat g(\omega) \, e^{i \omega x}$. The ratio of $\hat u$ to the transform of the incident pulse must therefore be the amplitude of tutorial 9, with the same layers. The two programs have different unknowns, different equations in the layers and different solvers, so this is a severe test.

The amplitude is 2.860 for the wave equation, against 2.839 in tutorial 9, and 2.690 for Maxwell's equations, against 2.694. The differences, 0.7 % and 0.2 %, come from the order of the elements, from the time step, and from the end of the simulation at $t = 4$, when a small part of the wave is still in the lens. One simulation in the time domain gives every frequency of the pulse in this way, while a simulation in the frequency domain gives one.

### The effect of the layers

Once the pulse has left, the scattered field must tend to zero. With the layers, the largest value falls to 0.025 at $t = 4$ in part one, and to 0.008 in part two. This rest does not come from the layers: it is the same when they are twice as wide. It is the wave trapped in the glass, which leaves it little by little, and less of it is trapped in part two.

Without absorption, the outer boundary sends everything back. The scattered field is still 2.0 at $t = 4$, and the reflected waves change the amplitude at the focus to 3.135. The peak at the focus does not change, because it occurs before the first reflections come back. This is a particularity of the time domain: the layers matter only after the waves have reached them.

### Looking at the fields

The files `guide_pulse_wave_0.vtu` to `guide_pulse_wave_20.vtu`, and `guide_pulse_maxwell_0.vtu` to `guide_pulse_maxwell_20.vtu`, hold the total field every 0.2. ParaView opens each series as one animation. The constant `frame_interval` of the class `Observer` gives a smoother animation when it is smaller. A threshold on the array `color`, from 1 to 2, hides the layers.
