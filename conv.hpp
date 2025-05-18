/// A common header file for the interfaces that convert the input for and
/// output of our implementations to a unified format.

// #include "tsc_x86.h"
#include <chrono>
#include <cstdint>
#include <vector>

#define myInt64 unsigned long long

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
  /// (does not include time spent converting to/from the data format used by
  /// the implemntation under test)
  std::chrono::nanoseconds time_taken;

  /// Num cycles that the implementation took (via tsc timing)
  /// NOTE: works only with x86 CPUs
  myInt64 cycles_taken;
};

/// Minimum value of n for which the solver works
extern const size_t min_n;

/// Maximum value of n for which the solver works
extern const size_t max_n;

/// A unified endpoint for calling the (optimized) implementation that the
/// current binary has been linked with
/// @param just_time  Only care about the timing result data; the returned prime implicants
///                   are permitted to be anything
run_result run_solve(size_t n, const std::vector<bool> &f, bool verbose, bool just_time);
