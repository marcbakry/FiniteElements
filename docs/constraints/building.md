# 35.2 Building the constraints

The class `fe::AffineConstraints<T>`, declared in `fe/constraints/affine_constraints.hpp`, holds the constraints of a system with a given number of unknowns. You add constraints with `constrain`, in any order, and then you call `close` before using them.

```cpp
fe::AffineConstraints<double> constraints(6);  // a system of 6 unknowns, x_0 to x_5, all free
constraints.constrain(5, 2.0);                 // x_5 = 2
constraints.constrain(1, {{3, 1.0}}, 0.5);     // x_1 = x_3 + 0.5
constraints.constrain(3, {{4, 2.0}});          // x_3 = 2 x_4, so x_1 depends on x_4 through x_3
constraints.constrain(5, -1.0);                // replaces x_5 = 2: the last constraint on an unknown wins
constraints.close();                           // x_1 = 2 x_4 + 0.5; the free unknowns are numbered

constraints.num_dofs();         // 6
constraints.num_constrained();  // 3: x_1, x_3 and x_5
constraints.is_constrained(3);  // true
constraints.free_dofs();        // {0, 2, 4}: unknown r of a reduced system is free_dofs()[r]

// Every unknown from the free ones, x = C x_r + g, here with x_r = (1, 1, 1)
const fe::Vector<double> x = fe::expand(constraints, fe::Vector<double>::Ones(3));  // 1, 2.5, 1, 2, 1, -1
// The other way, a full vector restricted to the free unknowns with Eigen's indexing
const fe::Vector<double> xr = x(constraints.free_dofs());                           // 1, 1, 1
```

The first version of `constrain(dof, value)` sets $x_{\text{dof}} = \text{value}$, the value being 0 by default. The second version, `constrain(dof, terms, value)`, sets

$$
x_{\text{dof}} = \sum_{(k, c)} c \, x_k + \text{value},
$$

where the sum runs over the terms $(k, c)$. A master may appear several times in the terms, in which case its coefficients are summed, and it may itself be constrained.

When the same unknown is constrained twice, the last constraint replaces the first. This is how you decide which condition applies at a corner shared by two sides with different conditions: the condition you add last wins. Use `is_constrained` to find out whether an earlier call has already reached an unknown.

The function `close` makes the constraints usable. It replaces each master that is itself constrained by its own constraint, recursively: above, $x_1 = x_3 + 0.5$ becomes $x_1 = 2 x_4 + 0.5$. It also merges the repeated masters, drops the coefficients that become zero, and numbers the free unknowns, which `free_dofs` then returns in increasing order.

Its cost grows with the number of unknowns and with the number of terms of the resolved constraints, which is close to the number of terms you gave unless long chains of constraints with several masters each multiply them. The functions that apply constraints to a system throw if the constraints are not closed.

Adding a constraint after `close` reopens the object, and `close` must be called again. The constraints are kept as you gave them, so a later change of one of them reaches every constraint that depends on it:

```cpp
constraints.constrain(3, 4.0);  // x_3 = 4 now
constraints.closed();           // false
constraints.close();            // x_1 = x_3 + 0.5 = 4.5
```

Constraints that depend on each other in a cycle cannot be resolved, so `close` throws and leaves the object open:

```cpp
fe::AffineConstraints<double> cycle(3);
cycle.constrain(0, {{1, 1.0}});
cycle.constrain(1, {{0, 1.0}});
cycle.close();
// throws "fe: AffineConstraints::close: the constraints of the unknowns 0 -> 1 -> 0 depend on each other in a cycle"
```

The class throws `std::invalid_argument` for a negative number of unknowns, for an unknown or a master out of range, and for an unknown that is one of its own masters. It knows nothing about meshes or spaces: a constraint is a relation between numbered unknowns. An `AffineConstraints` object can be moved but not copied, and once it is closed its const functions can be called from several threads at once.
