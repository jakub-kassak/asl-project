#include "../conv.hpp"
#include "../tsc_x86.h"
#include <cassert>
#include <chrono>
#include "../utils/utils.h"
#include <cstring>

extern "C" {
#include "../header/solver_base_like_bool.h"
}

const size_t min_n = 0;
const size_t max_n = 64;

size_t idx(const size_t n, const uint64_t vars, const uint64_t dashes) {
  size_t res = 0;
  size_t p = 1;
  for (size_t i = 0; i < n; i++) {
    const size_t d = ((vars >> i) & 1) + 2 * ((dashes >> i) & 1);
    res += p * d;
    p *= 3;
  }
  return res;
}

run_result run_solve(const size_t n, const std::vector<bool> &f,
                     const bool verbose, const bool just_time) {
  assert(n <= 8 * sizeof(uint64_t));

  const size_t c = 1 << n;
  assert(f.size() == c);

  bool *data = new bool[pow3(n)];
  memset(data, 0, pow3(n));

  for (size_t v = 0; v < c; v++) {
    if (f[v]) {
      const size_t ix = idx(n, v, 0);
      data[ix] = true;
    }
  }

  myInt64 start, end;
  const auto time_start = std::chrono::high_resolution_clock::now();

  start = start_tsc();
  solve(n, &data[0], verbose);
  end = stop_tsc(start);

  const auto time_end = std::chrono::high_resolution_clock::now();

  std::vector<uni_implicant> implicants;

  if (!just_time) {
    for (size_t i = 0; i < pow3(n); i++) {
      if (data[i]) {
        uint64_t vars = 0;
        uint64_t dashes = 0;
        size_t r = i;
        for (size_t j = 0; j < n; j++) {
          const size_t d = r % 3;
          r /= 3;
          vars |= (uint64_t)(d == 1) << j;
          dashes |= (uint64_t)(d / 2) << j;
        }
        implicants.push_back({ .vars = vars, .dashes = dashes });
      }
    }
  }

  delete[] data;

  return {.implicants = implicants,
          .time_taken = time_end - time_start,
          .cycles_taken = end};
}
