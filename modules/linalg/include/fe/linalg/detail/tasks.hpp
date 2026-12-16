#pragma once
/// \file
/// Tasks that start other tasks, for the recursive algorithms of the H-matrices: the task of a block starts those of
/// its sons, which are independent. Each task writes its own data in an order of its own, so the results do not depend
/// on the number of threads.

#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <utility>
#include <vector>

#include "fe/linalg/detail/threads.hpp"

namespace fe::detail {

class TaskQueue {
 public:
  /// Adds a task: before run(), or from a task.
  void spawn(std::function<void()> task) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      tasks_.push_back(std::move(task));
    }
    ready_.notify_one();
  }
  /// Runs the tasks and those they start, on `threads` threads (a count from worker_count), the last one added first,
  /// so that the tree of the tasks is visited in depth and few of them wait. The first exception stops the others from
  /// starting, and is rethrown.
  void run(int threads) {
    parallel_for(threads, threads, [this](Index) { work(); });
    if (failure_) std::rethrow_exception(failure_);
  }

 private:
  void work() {
    std::unique_lock<std::mutex> lock(mutex_);
    for (;;) {
      ready_.wait(lock, [this] { return failure_ || !tasks_.empty() || running_ == 0; });
      if (failure_ || tasks_.empty()) return;
      std::function<void()> task = std::move(tasks_.back());
      tasks_.pop_back();
      ++running_;
      lock.unlock();
      std::exception_ptr failure;
      try {
        task();
      } catch (...) {
        failure = std::current_exception();
      }
      task = nullptr;  // releases its data before waiting
      lock.lock();
      if (failure && !failure_) failure_ = failure;
      if (--running_ == 0 || failure_) ready_.notify_all();
    }
  }

  std::mutex mutex_;
  std::condition_variable ready_;
  std::vector<std::function<void()>> tasks_;
  std::exception_ptr failure_;
  Index running_ = 0;
};

}  // namespace fe::detail
