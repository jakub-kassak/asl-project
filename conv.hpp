/// A common header file for the interfaces that convert the input for and output of our
/// implementations to a unified format.

#include <chrono>
#include <cstdint>
#include <vector>

/// Unified representation of an implicant.
struct uni_implicant {
  uint64_t vars;
  uint64_t dashes;

  // Invariant: If bit `i` of `dashes` is 1, the bit `i` of `vars` is 0.
  // Invariant: When representing implicants over `n` variables, only
  //            the lowest `n` bits of `vars` and `dashes` can be non-zero.
};

struct run_result {
  /// Implicants returned from the implementation under test
  std::vector<uni_implicant> implicants;

  /// Time that the implementation under test took to run
  /// (does not include time spent converting to/from the data format used by the implemntation under test)
  std::chrono::nanoseconds time_taken;
};

/// A unified endpoint for calling the (optimized) implementation that the current binary
/// has been linked with
run_result run_solve(size_t n, const std::vector<bool>& f);
