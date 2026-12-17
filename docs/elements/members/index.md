# Members common to all elements

These members are defined in `fe::FiniteElement<T, Dim>`, the base of the three classes.

## Identification

The following members identify an element:

- `key()` returns the normalised `ElementKey`.
- `family()`, `shape()` and `orders()` return the parts of the key.
- `map_type()` says how the functions are mapped to a physical cell (`fe::MapType`, [Mapping to a physical cell](../vector-elements/mapping.md)). It is `identity` for Lagrange, Serendipity and DG, `contravariant_piola` for RT and BDM, and `covariant_piola` for N1 and N2.
- `size()` returns the number of basis functions, which is equal to the number of DOFs.
- `value_size()` returns 1 for scalar elements, and `Dim` for vector elements.
