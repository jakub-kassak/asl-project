#include "../conv.hpp"
#include <cassert>
#include <chrono>

extern "C" {
#include "../header/solver_u32.h"
}

const size_t min_n = 0;
const size_t max_n = 32;

run_result run_solve(const size_t n, const std::vector<bool> &f,
                     const bool verbose, const bool just_time) {
  assert(n <= 8 * sizeof(uint32_t));

  const size_t c = 1 << n;
  assert(f.size() == c);

  bool *f_conv = new bool[c];
  std::copy(f.begin(), f.end(), f_conv);

  const auto time_start = std::chrono::high_resolution_clock::now();

  const result_t result = solve(n, f_conv, verbose);

  const auto time_end = std::chrono::high_resolution_clock::now();

  delete[] f_conv;

  std::vector<uni_implicant> implicants(result.count);

  if (!just_time) {
    for (size_t i = 0; i < result.count; i++) {
      const implicant_t implicant = result.implicants[i];
      implicants[i] = {.vars = implicant.vars, .dashes = implicant.dashes};
    }
  }

  free(result.implicants);

  return {.implicants = implicants, .time_taken = time_end - time_start};
}
