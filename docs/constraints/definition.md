# What a constraint is

A constraint fixes one unknown $x_i$ as a combination of other unknowns plus a value:

$$
x_i = \sum_k c_{ik} \, x_k + g_i.
$$

The unknowns $x_k$ on the right are the masters of $x_i$. A Dirichlet condition is a constraint without masters $x_i = g_i$. A periodic condition ties an unknown to its partner on the other side $x_i = x_k$. Any linear relation between unknowns, such as $x_i = (x_j + x_k) / 2$, also takes this form.

Once the constraints are complete, every master is a free unknown, that is an unknown without constraint. Writing $x_r$ for the free unknowns in increasing order, the constraints read

$$
x = C \, x_r + g.
$$

The matrix $C$ is the identity on the rows of the free unknowns and holds the coefficients $c_{ik}$ on the rows of the constrained ones, and $g$ is zero on the free rows. Both methods, the [reduction](reduction.md) and the [elimination](elimination.md), are built on this relation, so they give the same solution.

Hanging nodes need no constraint here: the spaces of module 3 are already conforming on meshes with hanging facets ([Non-conforming meshes](../space/non-conforming/index.md)). Neumann and Robin conditions are not constraints either, but terms of the right side and of the matrix ([tutorial 1](../tutorials/finite-elements/first-program.md)).
