# 37.3 Materials

A bilinear term and a linear term are the integrals

$$
\int (A_{\text{test}} \, v)^T \, K \, (A_{\text{trial}} \, u)
\qquad \text{and} \qquad
\int (A_{\text{test}} \, v)^T f,
$$

with $a$ components for the test operator and $b$ for the trial operator, so $K$ is $a \times b$ and $f$ is $a \times 1$ at each point. The material $K$ or the datum $f$ is given in one of the following ways.

- A number is the number times the identity, which needs $a = b$ for $K$ and $a = 1$ for $f$.
- A matrix (`fe::Matrix<Scalar>`, or any Eigen expression) is $a \times b$ for $K$ and $a \times 1$ for $f$. Its size is checked.
- A function `f(x, values)` receives the points $x$ as a `PointsIn<T, SpaceDim>` of $m$ columns and writes `values`, a `MatrixOut<Scalar>` of $m$ columns. For $K$, it writes 1 row when $a = b$, a coefficient times the identity, and $a$ times $b$ rows otherwise, each column holding the $a \times b$ matrix of one point in column-major order. For $f$, it writes $a$ rows.
- A function wrapped in `fe::tensor(f)` writes $a$ times $a$ rows, a full $a \times a$ matrix at each point in column-major order, for $K$ when $a = b$.
- A function `f(cell, x, values)`, with the index of the cell first, is the same with data per cell.

The rows are set to zero before each call. A function is called at the quadrature points of each cell, and it must be callable as const: with several threads ([section 37.6](threads.md)), it is called by all of them at once. Here are the four kinds of function, on $Q_2$ over $4 \times 4$ quadrangles:

```cpp
// A coefficient: 1 row when both operators have the same components (here 2)
auto heat = fe::bilinear_form<double>(V, V, 4);
heat.add(fe::Operator::grad, fe::Operator::grad, mesh, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> k) {
  k.row(0) = 1 + x.row(0).array();
});
// A convection velocity b = (y, -x) between value (1 component) and grad (2): 1 x 2 = 2 rows
auto convection = fe::bilinear_form<double>(V, V, 4);
convection.add(fe::Operator::value, fe::Operator::grad, mesh, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> b) {
  b.row(0) = x.row(1);
  b.row(1) = -x.row(0);
});
// A full tensor: 2 x 2 = 4 rows, column-major, K = [2 0.5; 1 3]
auto anisotropic = fe::bilinear_form<double>(V, V, 4);
anisotropic.add(fe::Operator::grad, fe::Operator::grad, mesh,
                fe::tensor([](fe::PointsIn<double, 2>, fe::MatrixOut<double> k) {
                  k.row(0).setConstant(2);    // K_xx
                  k.row(1).setConstant(1);    // K_yx
                  k.row(2).setConstant(0.5);  // K_xy
                  k.row(3).setConstant(3);    // K_yy
                }));
// A coefficient per cell
const fe::Vector<double> kappa = fe::Vector<double>::LinSpaced(mesh.num_cells(), 1, 16);  // kappa(c) = 1 + c
auto per_cell = fe::bilinear_form<double>(V, V, 4);
per_cell.add(fe::Operator::value, fe::Operator::value, mesh,
             [&kappa](fe::Index cell, fe::PointsIn<double, 2>, fe::MatrixOut<double> k) {
               k.setConstant(kappa(cell));
             });
```

Let $X$, $Y$ and $R$ be the interpolations of $x$, $y$ and $x^2 + y^2$, and $\mathbf{1}$ the vector of ones. The matrices $H$ (heat), $C$ (convection), $T$ (tensor) and $P$ (per cell) give the following values.

- The coefficient gives $X^T H X = 1.5$, the integral of $1 + x$.
- The convection gives $C R = 0$ to $2.8 \times 10^{-17}$, since $b \cdot \nabla(x^2 + y^2) = 0$, and $\mathbf{1}^T C X = 0.5$, the integral of $y$.
- The tensor gives $Y^T T X = 1 = K_{yx}$ and $X^T T Y = 0.5 = K_{xy}$, so the test operator is on the left of $K$. It agrees with the constant matrix $\begin{pmatrix} 2 & 0.5 \\ 1 & 3 \end{pmatrix}$ given directly.
- The coefficient per cell gives $\mathbf{1}^T P \, \mathbf{1} = 8.5$, the sum of $\kappa$ times the areas.

A number with operators of different components throws, since the identity is not defined:

```cpp
wrong.add(fe::Operator::value, fe::Operator::grad, mesh, 2.0);
// throws "fe: BilinearForm::add: a number needs two operators of the same components, and the operators have 1 and 2 components; give a matrix or a function"
```
