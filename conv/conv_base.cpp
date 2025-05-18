#include "../conv.hpp"
#include "../header/solver_base.hpp"
#include "../tsc_x86.h"
#include <cassert>
#include <chrono>

const size_t min_n = 0;
const size_t max_n = 64;

/// Taken from
/// https://github.com/hellman/Quine-McCluskey/blob/5705f579471d5a117c9cf1698f2d2cdcd58bb23c/dense.cpp#L49-L62
std::pair<uint64_t, uint64_t> unrho(uint64_t x, int n) {
  uint64_t a = 0, u = 0;
  for (int i = 0; i < n; i++) {
    uint64_t digit = x % 3;
    x /= 3;
    if (digit == 1) {
      a ^= 1 << i;
    } else if (digit == 2) {
      u ^= 1 << i;
    }
  }
  return {a, u};
}

run_result run_solve(const size_t n, const std::vector<bool> &f,
                     const bool verbose, const bool just_time) {
  assert(n <= 8 * sizeof(uint64_t));

  const size_t c = 1 << n;
  assert(f.size() == c);

  QuineMcCluskey D(n);
  // Give the algorithm the data:
  for (uint64_t x = 0; x < (1ull << n); x++) {
    if (f[x]) {
      D.set(x);
    }
  }

  myInt64 start, end;
  const auto time_start = std::chrono::high_resolution_clock::now();

  start = start_tsc();
  D.run();
  end = stop_tsc(start);

  const auto time_end = std::chrono::high_resolution_clock::now();

  std::vector<uni_implicant> implicants;

  if (!just_time) {
    D.iter_sorted([&](HS_WORD xter) {
      auto [a, u] = unrho(xter, n);
      implicants.push_back({.vars = a, .dashes = u});
    });
  }

  return {.implicants = implicants,
          .time_taken = time_end - time_start,
          .cycles_taken = end};
}
