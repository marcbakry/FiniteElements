#pragma once
/// \file
/// The threads of module linalg: independent tasks run on the framework's own pool, or on oneTBB when the module is
/// built with FE_USE_TBB. The results never depend on the number of threads, since each task writes its own data and
/// the work is cut into pieces whose size does not depend on it either.

#include <memory>
#include <string>
#include <type_traits>

#include "fe/reference/config.hpp"
#include "fe/reference/types.hpp"

namespace fe::detail {

/// The number of threads of an option: 0 for every hardware thread. Throws std::invalid_argument for a negative number,
/// naming `where`.
int worker_count(int threads, const char* where);

/// Runs task(context, i) for i in [0, n) on up to `threads` threads (a count from worker_count), the calling thread
/// included. Called from inside a task, or while another call uses the pool, it runs the tasks on the calling thread.
/// The first exception of a task is rethrown once the running tasks have stopped; the tasks not yet started are skipped.
void run_parallel(Index n, int threads, void (*task)(void*, Index), void* context);

/// Runs f(i) for i in [0, n), as run_parallel does.
template <class F>
void parallel_for(Index n, int threads, F&& f) {
  if (n <= 0) return;
  if (threads <= 1 || n == 1) {
    for (Index i = 0; i < n; ++i) f(i);
    return;
  }
  using Callable = std::remove_reference_t<F>;
  void* context = const_cast<void*>(static_cast<const void*>(std::addressof(f)));
  run_parallel(n, threads, [](void* c, Index i) { (*static_cast<Callable*>(c))(i); }, context);
}

/// The rows of the pieces of the products and solves: a fixed size, so that the results do not depend on the number of
/// threads.
constexpr Index row_piece = 256;

/// The number of pieces of `size` in n entries.
constexpr Index piece_count(Index n, Index size) { return n <= 0 || size <= 0 ? 0 : (n + size - 1) / size; }

}  // namespace fe::detail
