#include <gtest/gtest.h>

#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

#include "fe/reference/warning.hpp"

namespace {

/// Captures std::cerr while alive.
class CerrCapture {
 public:
  CerrCapture() : old_(std::cerr.rdbuf(captured_.rdbuf())) {}
  ~CerrCapture() { std::cerr.rdbuf(old_); }
  std::string str() const { return captured_.str(); }

 private:
  std::ostringstream captured_;
  std::streambuf* old_;
};

class WarningTest : public ::testing::Test {
 protected:
  // Puts back a handler that prints to std::cerr, like the default one.
  void TearDown() override {
    fe::set_warning_handler([](std::string_view message) { std::cerr << "fe warning: " << message << '\n'; });
  }
};

}  // namespace

TEST_F(WarningTest, DefaultHandlerPrintsToCerr) {
  CerrCapture capture;
  fe::warn("open surface mesh");
  EXPECT_NE(capture.str().find("open surface mesh"), std::string::npos);
}

TEST_F(WarningTest, CustomHandlerReceivesTheMessage) {
  std::string received;
  fe::set_warning_handler([&received](std::string_view message) { received = std::string(message); });
  fe::warn("cracks are valid");
  EXPECT_EQ(received, "cracks are valid");
}

TEST_F(WarningTest, EmptyHandlerSilences) {
  fe::set_warning_handler({});
  CerrCapture capture;
  fe::warn("silenced");
  EXPECT_TRUE(capture.str().empty());
}

TEST_F(WarningTest, ThrowingHandlerDoesNotStopTheProgram) {
  fe::set_warning_handler([](std::string_view) { throw std::runtime_error("handler failure"); });
  EXPECT_NO_THROW(fe::warn("ignored"));
}

TEST_F(WarningTest, HandlerMayWarnAgain) {
  int depth = 0;
  fe::set_warning_handler([&depth](std::string_view) {
    if (++depth < 3) fe::warn("again");
  });
  fe::warn("first");
  EXPECT_EQ(depth, 3);
}
