# 40.6 Several interfaces, and the formulations of the medium level

An operator may have several fields, on the meshes of several interfaces. Each pair of a test field and a trial field is a block, and each term goes to one block. The medium level of the module is this: the terms of a formulation are written once for a pair of fields, with the side of the interface, the family of the kernel and a callable for the coefficient, and the media of the model give the rest.

## The media that two interfaces share

A term of the block (test, trial) is evaluated in a medium on a side of the interface of the test field, and adds nothing when this medium is not on a side of the interface of the trial field. With `Side::both`, a block is therefore the sum of the operators of the media that its two interfaces share: both media on the same interface, the medium between two interfaces, or none, in which case the block stays zero. The same terms in a double loop over the interfaces give the whole operator, whether the interfaces are nested, side by side, or meet.

## Oriented fields

Some unknowns are defined with the normal of their mesh, such as the currents $n \times H$ and $E \times n$ of electromagnetism or a normal derivative, while the equations of a medium are written with the normal that points out of it. Such a field has its flag `oriented` set. It then enters a term with the sign

$$
s = \begin{cases} +1 & \text{when the medium of the term is inside its interface, behind the normals}, \\ -1 & \text{when it is outside}, \end{cases}
$$

so a block between two oriented fields $i$ and $j$ is multiplied by $s_i s_j$. On a single interface, $s_i s_j = 1$ in both media.

Between two nested interfaces it is -1 in the medium that separates them, which is inside the outer interface and outside the inner one.

A right side follows the same rule: a source in a medium $m$ enters the equation of an oriented test field with the sign $s_i$ of $m$.

## An example: the PMCHWT formulation

A core of radius 0.6 in a lossy shell of radius 1 is lit by a plane wave in vacuum. Each interface has two unknown currents, in the same space of Raviart-Thomas functions:

```cpp
// A core of radius 0.6 in a lossy shell of radius 1, in vacuum, where the wavenumber is 1.
const fe::Mesh<T, 2, 3> outer = unit_sphere(2), inner = unit_sphere(2, 0.6);
const T frequency = 299792458 / (2 * pi);
const fe::BemModel<T, 3> optics({fe::Medium<C>::electromagnetic(0, frequency, 1),
                                 fe::Medium<C>::electromagnetic(1, frequency, C(2, 0.1)),
                                 fe::Medium<C>::electromagnetic(2, frequency, 4)},
                                {{&outer, 1, 0}, {&inner, 2, 1}});
// On each interface, J = n x H and M = E x n in the same RT_0 space. They change sign with the normal: oriented.
const fe::FunctionSpace<T, 2, 3> rt_outer(outer, fe::Family::RT, 0), rt_inner(inner, fe::Family::RT, 0);
std::vector<fe::BoundaryField<T, 3>> currents;
for (const auto* rt : {&rt_outer, &rt_inner}) {
  currents.push_back({rt, 1, nullptr, true});  // J
  currents.push_back({rt, 1, nullptr, true});  // M
}
auto pmchwt = fe::boundary_operator<C>(optics, currents);
```

In a medium $m$, the tangential traces of the fields are those of the incident wave, if its source is in $m$, plus those of the currents:

$$
\begin{aligned}
E &= E_{\text{inc}} - \eta \, T \Big( \sum_j s_j J_j \Big) + K \Big( \sum_j s_j M_j \Big), \\
H &= H_{\text{inc}} - \frac{1}{\eta} \, T \Big( \sum_j s_j M_j \Big) - K \Big( \sum_j s_j J_j \Big).
\end{aligned}
$$

The operators $T$ and $K$ are defined by

$$
\begin{aligned}
\langle T u, v \rangle &= i k \iint G(x, y) \, u(y) \cdot v(x) + \frac{1}{i k} \iint G(x, y) \operatorname{div} u(y) \operatorname{div} v(x), \\
\langle K u, v \rangle &= \iint v(x) \cdot \big( \nabla_x G(x, y) \times u(y) \big).
\end{aligned}
$$

Multiplying by $s_i$ and adding the two media of interface $i$ cancels the traces, which are the same on both sides. What remains is the system

$$
\begin{pmatrix} \eta \, T & -K \\ K & T / \eta \end{pmatrix}
$$

summed over the media, for a right side $s_i E_{\text{inc}}$, $s_i H_{\text{inc}}$:

```cpp
constexpr auto val = fe::Operator::value, div = fe::Operator::div;
const auto ik = [](const fe::Medium<C>& m) { return C(0, 1) * m.wavenumber(); };
const auto eta = [](const fe::Medium<C>& m) { return m.impedance(); };
const auto grad = fe::helmholtz(fe::KernelPart::gradient_x);
// The blocks [eta T, -K; K, T / eta] of every pair of interfaces, summed over the media that they share.
for (int i = 0; i < 2; ++i)
  for (int j = 0; j < 2; ++j) {
    const int J = 2 * i, M = 2 * i + 1, Jt = 2 * j, Mt = 2 * j + 1;  // test fields J, M; trial fields Jt, Mt
    pmchwt.add(J, val, Jt, val, fe::Side::both, fe::helmholtz(), [&](const auto& m) { return eta(m) * ik(m); })
        .add(J, div, Jt, div, fe::Side::both, fe::helmholtz(), [&](const auto& m) { return eta(m) / ik(m); })
        .add(M, val, Mt, val, fe::Side::both, fe::helmholtz(), [&](const auto& m) { return ik(m) / eta(m); })
        .add(M, div, Mt, div, fe::Side::both, fe::helmholtz(), [&](const auto& m) { return C(1) / (ik(m) * eta(m)); })
        .add(J, val, Mt, val, fe::Side::both, grad, C(-1), fe::Product::cross)
        .add(M, val, Jt, val, fe::Side::both, grad, C(1), fe::Product::cross);
  }
```

`fe::assemble(op, A, formats, options)` assembles into a `BlockMatrix` of module `linalg` ([section 39.5](../linalg/block-matrices.md)), with one block per pair of fields:

```cpp
fe::BlockMatrix<C> Z;  // 4 x 4 blocks
fe::assemble(pmchwt, Z, {fe::Format::dense}, options);
// 4 x 4 blocks, 768 unknowns
```

The right sides are linear forms of module 5 on the spaces of the fields, placed at `row_offset`. The wave is in the vacuum, outside the outer sphere, hence the sign -1. The decomposition is the block LU of [section 39.5](../linalg/block-matrices.md), which takes the blocks by move:

```cpp
// The incident wave E = e_x exp(i z), H = e_y exp(i z) / eta_0: the linear forms <E, v> and <H, v> of module 5.
const T eta0 = optics.medium(0).impedance().real();
const auto wave = [](int axis, T amplitude) {
  return [=](const fe::PointsIn<T, 3>& x, fe::MatrixOut<C> values) {
    values.setZero();
    values.row(axis) = (C(0, 1) * x.row(2).cast<C>()).array().exp().matrix() * amplitude;
  };
};
auto traces = fe::linear_form<C>(rt_outer, 8, 2);
traces.add(val, outer, wave(0, 1), {}, 0).add(val, outer, wave(1, 1 / eta0), {}, 1);
fe::Matrix<C> incident;
fe::assemble(traces, incident);
// The wave is in medium 0, outside the outer sphere: the sign -1 of its oriented test fields. No source elsewhere.
fe::Matrix<C> x = fe::Matrix<C>::Zero(pmchwt.rows(), 1);
x.middleRows(pmchwt.row_offset(0), pmchwt.row_size(0)) = -incident.col(0);
x.middleRows(pmchwt.row_offset(1), pmchwt.row_size(1)) = -incident.col(1);
const fe::Decomposition<C> lu(std::move(Z), fe::Factorization::lu, options);
lu.solve(x, options.threads);
```

The incident forms also give the extinction cross-section, from the currents:

```cpp
// The extinction cross-section: eta_0 Re of the integral of E . conj(J) + conj(H) . M on the outer sphere.
const auto J = x.col(0).segment(pmchwt.row_offset(0), pmchwt.row_size(0));
const auto M = x.col(0).segment(pmchwt.row_offset(1), pmchwt.row_size(1));
const double extinction = eta0 * (J.dot(incident.col(0)) + incident.col(1).dot(M)).real();
// extinction 1.11787, exact 1.12489
```

The exact value is the Mie series of a coated sphere, for 128 curved triangles on each sphere. The tests compare the extinction with the series for a lossy magnetic sphere, a coated sphere, and a sphere next to an invisible one: the error falls from about 5 % with 32 cells per sphere to 0.5 % with 128. On a coated sphere, 32 triangles of order 4 with $\mathrm{RT}_2$ currents bring it to 0.08 %.

## Formats and storage

`formats` holds the format of each block, `formats[test * num_trials() + trial]`, or a single one for every block. The format of a block with terms is dense or hierarchical ([section 40.11](h-matrices.md)). A block without term is zero and stores nothing. The new dense blocks are in RAM or on disk as the budget of `options.memory` decides for all of them together, and those on disk are assembled by panels of columns. A filled block matrix must have the blocks of the operator.

Its blocks are added into in their own format, and its zero blocks are created where the operator has terms.

The function throws `std::invalid_argument`, before it writes anything, for another number of formats, for blocks of other sizes, for a block with terms whose format is neither dense nor hierarchical, and for a sparse block or a block of the user where the operator has terms.

## What the blocks share

The blocks whose fields have the same spaces and numbers of copies are assembled together, for every storage. They visit the pairs of cells once, with the same points and the same values of the functions. Equal kernels with the same normals are evaluated once, equal integrals are computed once, and each block is a combination of these integrals. On one interface, the PMCHWT operator has 12 terms, counting each medium, for 4 distinct kernels, $G$ and $\nabla G$ in each medium.

On the machine of the tests, it takes 1.9 seconds on one thread for 128 curved triangles and 0.35 seconds on 8 threads, and 8.6 and 1.5 seconds for 512 triangles, about 3 times less than with each block assembled on its own. Fields that differ only by their bases share in the same way.

## Open interfaces and bases

An interface may be open, such as a screen, with the same medium on both sides or two different ones. A jump across it, such as that of a potential, vanishes on its edge. The basis of a field removes the functions that do not: its columns are the combinations of the functions of the space that the field keeps, and the block is $B_{\text{test}}^T A B_{\text{trial}}$, computed without storing $A$ when it does not fit in the memory. Here is a rigid screen in a flow of unit speed, the segment $[-1, 1]$ of the plane cut into 64 lines:

```cpp
const fe::BemModel<T, 2, fe::Medium<T>> plane({fe::Medium<T>::other(0)}, {{&segment, 0, 0}});
// The jump p of the potential vanishes at the ends: P1 in the basis of the functions that are not on the edge.
const fe::FunctionSpace<T, 1, 2> p1(segment, fe::Family::Lagrange, 1);
const std::vector<fe::Index> edge = p1.boundary_dofs();  // sorted
std::vector<Eigen::Triplet<T>> entries;
for (fe::Index dof = 0; dof < p1.num_dofs(); ++dof)
  if (!std::binary_search(edge.begin(), edge.end(), dof)) entries.emplace_back(int(dof), int(entries.size()), 1);
Eigen::SparseMatrix<T> inside(p1.num_dofs(), static_cast<fe::Index>(entries.size()));
inside.setFromTriplets(entries.begin(), entries.end());

auto W = fe::boundary_operator<T>(plane, {{&p1, 1, &inside}});  // 63 x 63
W.add(0, fe::Operator::curlS, 0, fe::Operator::curlS, fe::Side::inside, fe::laplace());
fe::Matrix<T> w, load;
fe::assemble(W, w);
auto l = fe::linear_form<T>(p1, 1);
l.add(fe::Operator::value, segment, 1.0);
fe::assemble(l, load);
const fe::Vector<T> g = inside.transpose() * load.col(0);  // the right side in the basis
const fe::Vector<T> p = w.ldlt().solve(g);                 // inside * p: the values at the nodes
// 63 unknowns, integral of the jump 3.11885, exact 3.14159
```

The jump is $2 \sqrt{1 - x^2}$, so its integral is $\pi$. $P_1$ functions approach its square root at the ends slowly, and the error, 0.7 %, is halved with the size of the lines. With the same medium on both sides of an interface, `Side::inside` gives the term once, while `Side::both` would add it twice, with opposite normals.

## Interfaces that meet

Two interfaces may share an edge or a vertex, or even coincide. Their cells touch when their vertices are the same points, up to $\sqrt{\epsilon}$ times the size of the cells, where $\epsilon$ is the precision of `T`, and such pairs get the same rules as the touching cells of one mesh. The meshes must match along the common line: the assembly does not detect cells that cross, or an edge that lies along a longer one.

Cut into two meshes along its equator, a sphere gives the same single and double layers as in one mesh, to $10^{-15}$ in double precision and $10^{-6}$ in single precision.
