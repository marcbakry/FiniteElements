// Tests of the memory rule of the builds: the status of the RAM, the residence that a build decides from its budget,
// the folder and the removal of the out-of-core files, and the errors.

#include <gtest/gtest.h>

#include <stdexcept>

#include "fe/linalg/detail/budget.hpp"
#include "linalg_test_helpers.hpp"

namespace fe {
namespace {

TEST(LinalgMemory, Status) {
  const MemoryStatus status = memory_status();
  EXPECT_GT(status.total, 0u);
  EXPECT_GT(status.available, 0u);
  EXPECT_LE(status.available, status.total);
}

TEST(LinalgMemory, BudgetIsReadFromTheOptions) {
  MemoryOptions memory;
  memory.budget = 12345;
  EXPECT_EQ(detail::read_budget(memory, "test"), 12345u);
  memory.budget = 0;
  memory.keep_free = 0;
  const std::uint64_t all = detail::read_budget(memory, "test");
  memory.keep_free = 0.5;
  const std::uint64_t half = detail::read_budget(memory, "test");
  EXPECT_GT(all, 0u);
  EXPECT_LE(half, all);  // read at two moments: the available RAM may change, but keep_free only lowers it
  memory.keep_free = 1;
  EXPECT_THROW(detail::read_budget(memory, "test"), std::invalid_argument);
  memory.keep_free = -0.1;
  EXPECT_THROW(detail::read_budget(memory, "test"), std::invalid_argument);
}

TEST(LinalgMemory, ResidenceOfABuild) {
  test::ScratchFolder folder("residence");
  MemoryOptions memory;
  memory.folder = folder.path();
  memory.budget = 10 * 10 * sizeof(double);  // exactly a 10 x 10 matrix
  // Automatic: in RAM up to the budget, on disk above it.
  EXPECT_TRUE(DenseMatrix<double>(10, 10, memory).in_core());
  {
    const DenseMatrix<double> big(10, 11, memory);
    EXPECT_FALSE(big.in_core());
    EXPECT_EQ(folder.files(), 1);
  }
  EXPECT_EQ(folder.files(), 0);  // the file goes with its matrix
  // In core: refused above the budget, before anything is allocated.
  memory.residence = Residence::in_core;
  EXPECT_TRUE(DenseMatrix<double>(10, 10, memory).in_core());
  EXPECT_THROW(DenseMatrix<double>(10, 11, memory), std::runtime_error);
  // Out of core: always on disk, whatever the budget.
  memory.residence = Residence::out_of_core;
  memory.budget = 0;
  EXPECT_FALSE(DenseMatrix<double>(2, 2, memory).in_core());
  // Empty matrices stay in RAM.
  EXPECT_TRUE(DenseMatrix<double>(0, 5, memory).in_core());
}

TEST(LinalgMemory, FilesOfTheBuildsGoToTheFolder) {
  test::ScratchFolder folder("folder");
  const MemoryOptions memory = test::on_disk(folder.path());
  {
    DenseMatrix<float> a(30, 20, memory);
    const DenseMatrix<float> b = a.copy(memory);
    EXPECT_EQ(folder.files(), 2);
    for (const auto& entry : std::filesystem::directory_iterator(folder.path()))
      EXPECT_EQ(entry.path().filename().string().rfind("fe-scratch-", 0), 0u);
  }
  EXPECT_EQ(folder.files(), 0);
}

TEST(LinalgMemory, Errors) {
  MemoryOptions memory;
  memory.residence = Residence::out_of_core;
  memory.folder = std::filesystem::temp_directory_path() / "fe_linalg_tests_no_such_folder";
  std::filesystem::remove_all(memory.folder);
  EXPECT_THROW(DenseMatrix<double>(3, 3, memory), std::runtime_error);
  EXPECT_THROW(DenseMatrix<double>(-1, 3), std::invalid_argument);
  EXPECT_THROW(DenseMatrix<double>(Index(1) << 32, Index(1) << 32), std::invalid_argument);  // 2^64 entries
  // A disk cannot hold 2^62 bytes.
  memory.folder.clear();
  EXPECT_THROW(DenseMatrix<double>(Index(1) << 31, Index(1) << 28, memory), std::runtime_error);
}

TEST(LinalgMemory, BytesText) {
  EXPECT_EQ(detail::bytes_text(512), "512 B");
  EXPECT_EQ(detail::bytes_text(1500000), "1.5 MB");
  EXPECT_EQ(detail::storage_bytes(3, 4, 8), 96u);
}

}  // namespace
}  // namespace fe
