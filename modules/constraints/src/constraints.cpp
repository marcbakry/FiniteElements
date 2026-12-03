// Non-template code of module 4: the order in which the lines of a set of constraints are resolved.

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "fe/constraints/affine_constraints.hpp"

namespace fe::detail {

std::vector<Index> resolution_order(const std::vector<Index>& offsets, const std::vector<Index>& dependencies,
                                    const std::vector<Index>& dofs) {
  const std::size_t m = dofs.size();
  FE_ASSERT(offsets.size() == m + 1);
  // Depth-first search with an explicit stack (chains may be long): a line is written to the order once all the lines
  // it depends on are; meeting a line that is still on the stack closes a cycle.
  enum : signed char { unvisited = 0, on_stack = 1, done = 2 };
  std::vector<signed char> state(m, unvisited);
  std::vector<Index> order;
  order.reserve(m);
  std::vector<std::pair<Index, Index>> stack;  // (line, position of its next dependency)
  for (std::size_t root = 0; root < m; ++root) {
    if (state[root] != unvisited) continue;
    state[root] = on_stack;
    stack.emplace_back(static_cast<Index>(root), offsets[root]);
    while (!stack.empty()) {
      const Index line = stack.back().first;
      const Index next = stack.back().second;
      if (next == offsets[static_cast<std::size_t>(line) + 1]) {
        state[static_cast<std::size_t>(line)] = done;
        order.push_back(line);
        stack.pop_back();
        continue;
      }
      ++stack.back().second;
      const Index dependency = dependencies[static_cast<std::size_t>(next)];
      const std::size_t d = static_cast<std::size_t>(dependency);
      if (state[d] == unvisited) {
        state[d] = on_stack;
        stack.emplace_back(dependency, offsets[d]);
      } else if (state[d] == on_stack) {
        std::size_t first = stack.size() - 1;
        while (stack[first].first != dependency) --first;
        std::string cycle;
        for (std::size_t s = first; s < stack.size(); ++s)
          cycle += std::to_string(dofs[static_cast<std::size_t>(stack[s].first)]) + " -> ";
        cycle += std::to_string(dofs[d]);
        invalid_argument("AffineConstraints::close: the constraints of the unknowns " + cycle +
                         " depend on each other in a cycle");
      }
    }
  }
  return order;
}

}  // namespace fe::detail
