# Loop-star decompositions, for low frequencies

The operator $T$ of electromagnetism has two parts,

$$
i k \iint G(x, y) \, J(y) \cdot v(x) \qquad \text{and} \qquad \frac{1}{i k} \iint G(x, y) \operatorname{div} J(y) \operatorname{div} v(x).
$$

When $k$ tends to zero, the second part dominates by a factor $1 / k^2$, but it does not see the currents without divergence. In the $\mathrm{RT}_0$ functions, which mix both kinds of currents, the condition number therefore grows like $1 / k^2$, and the part of the solution that has no divergence is lost in the rounding errors: this is the low-frequency breakdown.

The remedy is a basis that keeps the two kinds of currents apart. `fe::loop_star` builds it.

```cpp
const fe::FunctionSpace<T, 2, 3> rt(sphere, fe::Family::RT, 0);
const fe::LoopStar<T> ls = fe::loop_star(rt);
// 192 functions: 65 loops, 127 stars, 0 global loops
```

The result holds three sparse matrices, `loops`, `stars` and `globals`. Their columns write the new functions in the $\mathrm{RT}_0$ functions, with the coefficients +1 and -1.

- A loop is a current that turns around a vertex inside the surface. It is the surface curl of the hat function of the vertex, so it has no divergence. The loops of a closed part add up to zero, and one of them is left out.
- A star is a current that leaves a cell through its edges. The stars of a part add up to zero, and one of them is left out.
- A global loop is a current along a closed chain of cells that goes around a handle or a hole of the surface. It has no divergence either, and no combination of loops replaces it: the global loops complete the loops with the harmonic currents of the surface.

There are $2 g$ of them on a part of genus $g$, plus $b - 1$ on a part with $b$ boundary curves. A sphere and a disk have none, a torus has two, and a plate with three holes has three.

```cpp
// ring: a torus, as a closed grid of 12 x 6 quadrangles
const fe::FunctionSpace<T, 2, 3> rt_ring(ring, fe::Family::RT, 0);
const fe::LoopStar<T> on_ring = fe::loop_star(rt_ring);
// 144 functions: 71 loops, 71 stars, 2 global loops
```

Together, the three families are a basis of the space, so the solution is the same as in the $\mathrm{RT}_0$ functions as long as these can give it. On an open part, they are a basis of the functions without flux through the boundary edges, which is the condition on the current of an open conductor, and no other basis is needed there. Where parts of a surface touch at a vertex only, each of them has its own loop around this vertex.

## In an operator

Each family is the basis of a field ([Several interfaces](several-interfaces.md)). The current becomes two fields on the same space, or three when there are global loops, and the fields share their integrals, since they differ only by their bases. Here is the electric field integral equation (EFIE) of a perfectly conducting sphere of radius 1 m at 1 MHz:

```cpp
// A perfectly conducting sphere of radius 1 m at 1 MHz: k = 0.021.
const fe::BemModel<T, 3> radio({fe::Medium<C>::electromagnetic(0, 1e6, 1), fe::Medium<C>::perfect_conductor(1)},
                               {{&sphere, 1, 0}});
auto efie = fe::boundary_operator<C>(radio, {{&rt, 1, &ls.loops, true}, {&rt, 1, &ls.stars, true}});
const T k = radio.medium(0).wavenumber().real(), eta = radio.medium(0).impedance().real();
const T scale[2] = {1 / std::sqrt(k), std::sqrt(k)};  // of the loops, of the stars
constexpr auto val = fe::Operator::value, div = fe::Operator::div;
for (const int a : {0, 1})
  for (const int b : {0, 1})
    efie.add(a, val, b, val, fe::Side::outside, fe::helmholtz(), C(0, 1) * k * eta * scale[a] * scale[b]);
// The loops have no divergence: only the block of the stars has this term.
efie.add(1, div, 1, div, fe::Side::outside, fe::helmholtz(), eta / (C(0, 1) * k) * scale[1] * scale[1]);
fe::BlockMatrix<C> Z;
fe::assemble(efie, Z, {fe::Format::dense}, options);
```

Two points matter here. First, the term of the divergence is added to the block of the stars only. It is zero in the other blocks, and adding it there would bring back the rounding errors that the decomposition avoids. Second, the loops are divided by $\sqrt k$ and the stars multiplied by $\sqrt k$.

The diagonal blocks then have limits when $k$ tends to zero, the blocks between them vanish, and the condition number stays bounded. On a surface with global loops, a third field `{&rt, 1, &ls.globals, true}` gets the same terms and the same scale as the loops.

The right side and the solution go through the same bases and scales. `incident` holds the integrals of $E_{\text{inc}} \cdot v$ for the $\mathrm{RT}_0$ functions $v$, a linear form of module 5 like the one of the section [Several interfaces](several-interfaces.md):

```cpp
fe::Matrix<C> x(efie.rows(), 1);
x.middleRows(efie.row_offset(0), efie.row_size(0)) = -scale[0] * (ls.loops.transpose() * incident);
x.middleRows(efie.row_offset(1), efie.row_size(1)) = -scale[1] * (ls.stars.transpose() * incident);
const fe::Decomposition<C> lu(std::move(Z), fe::Factorization::lu, options);
lu.solve(x, options.threads);
// The current J = n x H, back in the RT_0 functions.
const fe::Matrix<C> J = scale[0] * (ls.loops * x.middleRows(efie.row_offset(0), efie.row_size(0))) +
                        scale[1] * (ls.stars * x.middleRows(efie.row_offset(1), efie.row_size(1)));
// k = 0.0209585, magnetic dipole -6.26882, static -6.28319
```

The magnetic dipole is half the integral of $x \times J$, along $y$ and for an incident field $H$ of unit amplitude. A small sphere has the static dipole $-2 \pi$, up to a relative error of the order of $k^2$.

This right side is accurate at any frequency for a plane wave, whose static part is uniform and integrated exactly. For a source whose static $E$ field is not, such as an electric dipole, the integration error of $L^T b$ grows like $1 / k^2$ compared with its value, and the rows of the loops must come from $H$ instead, by the theorem of Stokes: the [ready-made formulation](formulations.md) does this.

The tests also go down to $k = 10^{-9}$. With 128 triangles, both the electric and the magnetic dipole keep their errors of 0.3 % and 0.2 %, while the magnetic dipole computed in the $\mathrm{RT}_0$ functions is wrong by 97 %.

On a sphere, a torus and a plate with a hole, the condition numbers are 220, 850 and 64 at $k = 10^{-2}$ and at $k = 10^{-5}$. In the $\mathrm{RT}_0$ functions, they are about $2 \times 10^{5}$ at $k = 10^{-2}$ and $2 \times 10^{11}$ at $k = 10^{-5}$.

## Limits

The decomposition exists for the family RT of order 0, on triangles, quadrangles and meshes of both, with cells of any order. Another family or order, a broken space and a mesh with hanging edges throw `std::invalid_argument`. Junctions, where three cells or more share an edge, and surfaces with one side only are refused before that, by the constructor of the space. `fe::loop_star` only looks at how the cells are joined, and takes about 15 ms for 25 000 cells.

The decomposition removes the effect of the frequency, not that of the mesh: the condition number of the scaled matrix is 22, 230 and 2500 on spheres of 8, 32 and 128 triangles. This is harmless for an LU decomposition, but an iterative solver needs a preconditioner.
