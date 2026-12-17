// Tests of the threads of module linalg: every task runs once for any number of threads, nested calls run on the
// calling thread, the first exception reaches the caller, and the number of threads is checked; the tasks that wait for
// others run after them.

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

#include "fe/linalg/detail/task_graph.hpp"
#include "fe/linalg/detail/threads.hpp"

namespace fe {
namespace {

TEST(LinalgThreads, EveryTaskRunsOnce) {
  for (const int threads : {1, 2, 3, 8, 64}) {
    for (const Index n : {0, 1, 2, 7, 1000}) {
      std::vector<std::atomic<int>> runs(static_cast<std::size_t>(n));
      detail::parallel_for(n, threads, [&](Index i) { runs[static_cast<std::size_t>(i)].fetch_add(1); });
      for (const auto& count : runs) EXPECT_EQ(count.load(), 1) << threads << " threads, " << n << " tasks";
    }
  }
}

TEST(LinalgThreads, SeveralThreadsTakePart) {
  if (std::thread::hardware_concurrency() < 2) GTEST_SKIP() << "one hardware thread";
  std::vector<std::thread::id> ids(64);
  detail::parallel_for(64, 4, [&](Index i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    ids[static_cast<std::size_t>(i)] = std::this_thread::get_id();
  });
  std::sort(ids.begin(), ids.end());
  EXPECT_GT(std::unique(ids.begin(), ids.end()) - ids.begin(), 1);
}

TEST(LinalgThreads, NestedCallsRunOnTheCallingThread) {
  std::vector<std::atomic<int>> runs(16 * 16);
  detail::parallel_for(16, 4, [&](Index i) {
    const std::thread::id outer = std::this_thread::get_id();
    detail::parallel_for(16, 4, [&](Index j) {
      EXPECT_EQ(std::this_thread::get_id(), outer);
      runs[static_cast<std::size_t>(16 * i + j)].fetch_add(1);
    });
  });
  for (const auto& count : runs) EXPECT_EQ(count.load(), 1);
}

TEST(LinalgThreads, ExceptionsReachTheCaller) {
  std::atomic<int> started{0};
  EXPECT_THROW(detail::parallel_for(1000, 4,
                                    [&](Index i) {
                                      started.fetch_add(1);
                                      if (i == 3) throw std::runtime_error("task 3");
                                    }),
               std::runtime_error);
  // The pool is usable again after a failure.
  std::atomic<int> runs{0};
  detail::parallel_for(100, 4, [&](Index) { runs.fetch_add(1); });
  EXPECT_EQ(runs.load(), 100);
}

TEST(LinalgThreads, ConcurrentCallersDoNotBlock) {
  // Two threads of the user call parallel_for at once: one of them uses the pool, the other runs its own tasks.
  std::atomic<int> runs{0};
  auto caller = [&] { detail::parallel_for(200, detail::worker_count(0, "test"), [&](Index) { runs.fetch_add(1); }); };
  std::thread a(caller), b(caller);
  a.join();
  b.join();
  EXPECT_EQ(runs.load(), 400);
}

TEST(LinalgThreads, WorkerCount) {
  EXPECT_EQ(detail::worker_count(3, "test"), 3);
  EXPECT_GE(detail::worker_count(0, "test"), 1);
  EXPECT_THROW(detail::worker_count(-1, "test"), std::invalid_argument);
}

TEST(LinalgThreads, TasksThatWaitForOthers) {
  // Each task runs once, after those that it waits for: a random graph, for several numbers of threads.
  const int n = 400;
  std::mt19937 random(3);
  std::vector<std::vector<int>> before(n);
  for (int k = 1; k < n; ++k)
    for (int e = 0; e < 4; ++e) before[std::size_t(k)].push_back(int(random() % unsigned(k)));
  for (const int threads : {1, 3, 8}) {
    detail::TaskGraph graph;
    for (int k = 0; k < n; ++k) {
      EXPECT_EQ(graph.add(), k);
      for (const int b : before[std::size_t(k)]) graph.precede(b, k);  // some of them twice
    }
    std::vector<std::atomic<int>> runs(n);
    std::atomic<int> early{0};
    graph.run(threads, [&](int k) {
      for (const int b : before[std::size_t(k)]) early += runs[std::size_t(b)].load() == 0;
      ++runs[std::size_t(k)];
    });
    EXPECT_EQ(early.load(), 0);
    for (const auto& r : runs) EXPECT_EQ(r.load(), 1);
  }
  // On one thread, the tasks that are ready run in the order of their numbers.
  detail::TaskGraph graph;
  std::vector<int> order;
  for (int k = 0; k < 5; ++k) graph.add();
  graph.precede(4, 1);
  graph.precede(2, 0);  // the task 0 waits for both 2 and 3
  graph.precede(3, 0);
  graph.run(1, [&](int k) { order.push_back(k); });
  EXPECT_EQ(order, (std::vector<int>{2, 3, 0, 4, 1}));
  detail::TaskGraph().run(4, [](int) { FAIL(); });  // nothing to do
}

TEST(LinalgThreads, AnExceptionStopsTheTasksThatWait) {
  for (const int threads : {1, 8}) {
    detail::TaskGraph graph;
    for (int k = 0; k < 100; ++k) {
      graph.add();
      if (k > 0) graph.precede(k - 1, k);
    }
    std::atomic<int> runs{0};
    EXPECT_THROW(graph.run(threads,
                           [&](int k) {
                             ++runs;
                             if (k == 10) throw std::runtime_error("task 10");
                           }),
                 std::runtime_error);
    EXPECT_EQ(runs.load(), 11);
  }
}

}  // namespace
}  // namespace fe
