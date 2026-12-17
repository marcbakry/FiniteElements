#pragma once
/// \file
/// Tasks that wait for others, for the decompositions of the H-matrices: each task writes its own data once, after the
/// tasks whose data it reads. So the results do not depend on the number of threads.

#include <condition_variable>
#include <cstddef>
#include <exception>
#include <functional>
#include <mutex>
#include <queue>
#include <utility>
#include <vector>

#include "fe/linalg/detail/threads.hpp"

namespace fe::detail {

class TaskGraph {
 public:
  /// A new task: its number. The tasks that are ready start in the order of their numbers, which should be that of a
  /// sequential run.
  int add() {
    waiting_.push_back(0);
    return static_cast<int>(waiting_.size()) - 1;
  }
  /// The task `after` starts when `before` is done.
  void precede(int before, int after) {
    edges_.emplace_back(before, after);
    ++waiting_[static_cast<std::size_t>(after)];
  }
  std::size_t size() const noexcept { return waiting_.size(); }

  /// Runs task(k) for every task k, once, on `threads` threads (a count from worker_count). The first exception stops
  /// the others from starting, and is rethrown.
  template <class Task>
  void run(int threads, Task&& task) {
    sort_edges();
    for (std::size_t k = 0; k < waiting_.size(); ++k)
      if (waiting_[k] == 0) ready_.push(static_cast<int>(k));
    parallel_for(threads, threads, [&](Index) { work(task); });
    if (failure_) std::rethrow_exception(failure_);
    FE_ASSERT(done_ == waiting_.size());
  }

 private:
  /// The edges by their first task: those of task k are next_[first_[k]], ..., next_[first_[k + 1] - 1].
  void sort_edges() {
    first_.assign(waiting_.size() + 1, 0);
    for (const auto& edge : edges_) ++first_[static_cast<std::size_t>(edge.first) + 1];
    for (std::size_t k = 0; k < waiting_.size(); ++k) first_[k + 1] += first_[k];
    next_.resize(edges_.size());
    std::vector<std::size_t> at(first_.begin(), first_.end() - 1);
    for (const auto& edge : edges_) next_[at[static_cast<std::size_t>(edge.first)]++] = edge.second;
    edges_ = {};
  }

  template <class Task>
  void work(Task& task) {
    std::unique_lock<std::mutex> lock(mutex_);
    for (;;) {
      wake_.wait(lock, [this] { return failure_ || !ready_.empty() || done_ == waiting_.size(); });
      if (failure_ || ready_.empty()) return;
      const std::size_t k = static_cast<std::size_t>(ready_.top());
      ready_.pop();
      lock.unlock();
      std::exception_ptr failure;
      try {
        task(static_cast<int>(k));
      } catch (...) {
        failure = std::current_exception();
      }
      lock.lock();
      if (failure && !failure_) failure_ = failure;
      ++done_;
      std::size_t started = 0;
      for (std::size_t e = first_[k]; e < first_[k + 1]; ++e)
        if (--waiting_[static_cast<std::size_t>(next_[e])] == 0) ready_.push(next_[e]), ++started;
      if (failure_ || done_ == waiting_.size())
        wake_.notify_all();
      else
        for (std::size_t s = 1; s < started; ++s) wake_.notify_one();  // this thread takes one of them
    }
  }

  std::vector<int> waiting_;                ///< the number of tasks that each one still waits for
  std::vector<std::pair<int, int>> edges_;  ///< before run()
  std::vector<std::size_t> first_;
  std::vector<int> next_;
  std::priority_queue<int, std::vector<int>, std::greater<int>> ready_;
  std::mutex mutex_;
  std::condition_variable wake_;
  std::exception_ptr failure_;
  std::size_t done_ = 0;
};

}  // namespace fe::detail
