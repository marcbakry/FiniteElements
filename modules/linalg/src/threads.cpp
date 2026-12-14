// The threads of module linalg: the framework's own pool, or oneTBB when FE_USE_TBB is defined for this file.

#include "fe/linalg/detail/threads.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

#if FE_USE_TBB
#include <tbb/parallel_for.h>
#include <tbb/task_arena.h>
#endif

namespace fe::detail {

int worker_count(int threads, const char* where) {
  if (threads < 0)
    invalid_argument(std::string(where) + ": the number of threads is negative (" + std::to_string(threads) + ")");
  if (threads == 0) return std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
  return threads;
}

namespace {

/// True on the threads that run tasks, so that a nested call runs on the calling thread.
thread_local bool inside_task = false;

/// Runs the tasks [0, n) on the calling thread.
void run_here(Index n, void (*task)(void*, Index), void* context) {
  const bool was_inside = inside_task;
  inside_task = true;
  try {
    for (Index i = 0; i < n; ++i) task(context, i);
  } catch (...) {
    inside_task = was_inside;
    throw;
  }
  inside_task = was_inside;
}

#if !FE_USE_TBB

/// A pool of hardware_concurrency() - 1 workers, created at the first parallel call. One call uses it at a time; the
/// calling thread takes part in the work. The workers take the next task index from an atomic counter.
class Pool {
 public:
  static Pool& instance() {
    static Pool pool;
    return pool;
  }

  Pool(const Pool&) = delete;
  Pool& operator=(const Pool&) = delete;

  ~Pool() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
    }
    wake_.notify_all();
    for (std::thread& worker : workers_) worker.join();
  }

  /// Runs the tasks with up to `threads` threads; returns false, without running anything, if another call uses the
  /// pool.
  bool run(Index n, int threads, void (*task)(void*, Index), void* context) {
    std::unique_lock<std::mutex> busy(busy_, std::try_to_lock);
    if (!busy.owns_lock()) return false;
    const int helpers = std::min<int>(threads - 1, static_cast<int>(workers_.size()));
    {
      std::lock_guard<std::mutex> lock(mutex_);
      task_ = task;
      context_ = context;
      n_ = n;
      next_.store(0);
      failure_ = nullptr;
      helpers_ = helpers;
      running_ = helpers;
      ++generation_;
    }
    wake_.notify_all();
    work();  // the calling thread takes part
    std::unique_lock<std::mutex> lock(mutex_);
    done_.wait(lock, [this] { return running_ == 0; });
    task_ = nullptr;
    if (failure_) std::rethrow_exception(failure_);
    return true;
  }

 private:
  Pool() {
    const int count = static_cast<int>(std::thread::hardware_concurrency()) - 1;
    for (int k = 0; k < count; ++k) workers_.emplace_back([this, k] { loop(k); });
  }

  /// Takes tasks until there is none left; the first exception stops the others from starting.
  void work() {
    const bool was_inside = inside_task;
    inside_task = true;
    for (Index i = next_.fetch_add(1); i < n_; i = next_.fetch_add(1)) {
      try {
        task_(context_, i);
      } catch (...) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!failure_) failure_ = std::current_exception();
        next_.store(n_);
      }
    }
    inside_task = was_inside;
  }

  void loop(int index) {
    unsigned long long seen = 0;
    for (;;) {
      {
        std::unique_lock<std::mutex> lock(mutex_);
        wake_.wait(lock, [&] { return stop_ || (generation_ != seen && index < helpers_); });
        if (stop_) return;
        seen = generation_;
      }
      work();
      {
        std::lock_guard<std::mutex> lock(mutex_);
        --running_;
      }
      done_.notify_one();
    }
  }

  std::vector<std::thread> workers_;
  std::mutex busy_;   ///< held by the call that uses the pool
  std::mutex mutex_;  ///< protects the fields below
  std::condition_variable wake_, done_;
  void (*task_)(void*, Index) = nullptr;
  void* context_ = nullptr;
  Index n_ = 0;
  std::atomic<Index> next_{0};
  std::exception_ptr failure_;
  int helpers_ = 0;  ///< workers that take part in the current call: those of index < helpers_
  int running_ = 0;  ///< workers of the current call that have not finished
  unsigned long long generation_ = 0;
  bool stop_ = false;
};

#endif

}  // namespace

void run_parallel(Index n, int threads, void (*task)(void*, Index), void* context) {
  if (n <= 0) return;
  if (threads <= 1 || n == 1 || inside_task) {
    run_here(n, task, context);
    return;
  }
#if FE_USE_TBB
  tbb::task_arena arena(threads);
  arena.execute([&] {
    tbb::parallel_for(Index(0), n, [&](Index i) {
      const bool was_inside = inside_task;
      inside_task = true;
      try {
        task(context, i);
      } catch (...) {
        inside_task = was_inside;
        throw;
      }
      inside_task = was_inside;
    });
  });
#else
  if (!Pool::instance().run(n, threads, task, context)) run_here(n, task, context);
#endif
}

}  // namespace fe::detail
