#include "../conv.hpp"
#include "../tsc_x86.h"
#include "../utils/utils.h"
#include <cassert>
#include <chrono>

extern "C" {
#include "../header/solver_u32_lattice_bits.h"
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

  // calloc before timing
  const size_t arr_sz = pow3(n);
  // VF: Each of these `calloc` calls allocate approximately `arr_sz` bytes.
  //     Don't we want to allocate that many *bits* instead?
  uint64_t *not_implicant = (uint64_t *)calloc((arr_sz + 63) / 64, 64);
  uint64_t *not_maximal = (uint64_t *)calloc((arr_sz + 63) / 64, 64);

  myInt64 start, end;
  const auto time_start = std::chrono::high_resolution_clock::now();

  start = start_tsc();
  const result_t result = solve(n, f_conv, not_implicant, not_maximal);
  end = stop_tsc(start);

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
  free(not_implicant);
  free(not_maximal);

  return {.implicants = implicants,
          .time_taken = time_end - time_start,
          .cycles_taken = end};
}
