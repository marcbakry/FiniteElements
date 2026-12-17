# Product spaces

A product space numbers several fields on one mesh as one system of unknowns. Each field is a space of module 3 with a number of copies. A vector Lagrange field is a scalar space with one copy per component, Taylor-Hood is a $P_2$ velocity with 2 copies and a $P_1$ pressure, and a mixed formulation such as $\mathrm{RT} \times \mathrm{DG}$ has one copy of each space, the functions of an $H(\mathrm{div})$ or $H(\mathrm{curl})$ space being vectors already.

The class `fe::ProductSpace`, declared in `fe/space/product_space.hpp`, numbers the fields, and `fe::ProductValues` gives the values of every field on a cell. The [interpolation](../operations/interpolation.md) and the [visualisation](../operations/visualisation.md) apply to one field at a time.

The examples of this section assemble their matrices by hand, as [tutorial 1](../../tutorials/finite-elements/first-program.md) does for one space, and they solve with the [affine constraints](../../constraints/index.md). Their meshes come from `square(k, shape)`, a helper of the examples program that cuts the unit square into $k \times k$ squares, kept as quadrangles or each cut into two triangles along a diagonal, and `scatter(K, dofs, entries)` adds a cell matrix $K$ to a list of triplets at the rows and columns `dofs`.
