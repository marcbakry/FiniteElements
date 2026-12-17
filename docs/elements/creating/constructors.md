# 8.3 Constructors and keys

```cpp
ScalarElement(Family family, Shape shape, Orders degrees, ElementOptions options = {});
explicit ScalarElement(const ElementKey& key);   // same for HdivElement and HcurlElement
```

`fe::ElementKey{family, shape, orders, options}` describes an element completely. It can be compared with `==` and hashed (`std::hash<fe::ElementKey>`), so it can be used as a key of an `std::unordered_map`. `fe::normalize(key)` returns the normalised key, which is what `element.key()` reports: `standard` nodes are replaced by the explicit default, and the space is fixed. `normalize` throws for invalid keys.

```cpp
const fe::ScalarElement<double, 2> p3(fe::Family::Lagrange, fe::Shape::triangle, 3);     // 10 functions
const fe::HdivElement<double, 2> rt(fe::Family::RT, fe::Shape::triangle, 1);              // 8 functions
const fe::HcurlElement<double, 3> n1(fe::Family::N1_points, fe::Shape::hexahedron, {1, 2, 2},
                                     {fe::NodeFamily::gauss});                            // 104 functions
const fe::ScalarElement<double, 2> dg(fe::Family::DG, fe::Shape::quadrangle, 2,
                                      {fe::NodeFamily::standard, fe::PolynomialSpace::total_degree});  // P_2: 6

const fe::ElementKey key = p3.key();
key.options.nodes;   // fe::NodeFamily::equispaced: "standard" was made explicit
key.options.space;   // fe::PolynomialSpace::total_degree
fe::normalize({fe::Family::DG_points, fe::Shape::triangle, 2, {}}).options.nodes;  // equispaced_open

// Same element from its key, and copies: all share the same tables.
const fe::ScalarElement<double, 2> again(key);
const fe::ScalarElement<double, 2> copy = p3;
&copy.dof_points() == &p3.dof_points();   // true
&again.dof_points() == &p3.dof_points();  // true

// Invalid descriptions throw.
try {
  const fe::HdivElement<double, 2> wrong(fe::Family::Lagrange, fe::Shape::triangle, 1);
} catch (const std::invalid_argument& e) {
  // e.what(): "fe: HdivElement: Lagrange is not an H(div) family"
}
// fe::ScalarElement<double, 2>(fe::Family::Lagrange, fe::Shape::triangle, 2, {fe::NodeFamily::gauss}) throws:
// "fe: Lagrange on the triangle: the node family gauss is not available"
```
