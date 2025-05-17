#include "../conv.hpp"
#include "../tsc_x86.h"
#include <cassert>
#include <chrono>
#include "../utils/utils.h"

extern "C" {
#include "../header/solver_base_like_u64.h"
}

const size_t min_n = trits_in_block;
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
                     const bool verbose) {
  assert(n <= 8 * sizeof(uint64_t));
  assert(n >= trits_in_block);

  const size_t c = 1 << n;
  assert(f.size() == c);

  std::vector<uint64_t> data(pow3(n - trits_in_block) * 4, 0);
  for (size_t v = 0; v < c; v++) {
    if (f[v]) {
      const size_t ix = idx(n, v, 0);
      const size_t words_ix = ix / pow3(5);
      const size_t bits_ix = ix % pow3(5);
      data[4 * words_ix + bits_ix / 64] |= (1ULL << (bits_ix % 64));
    }
  }

  myInt64 start, end;
  const auto time_start = std::chrono::high_resolution_clock::now();

  start = start_tsc();
  solve(n, &data[0], verbose);
  end = stop_tsc(start);

  const auto time_end = std::chrono::high_resolution_clock::now();

  std::vector<uni_implicant> implicants;

  for (size_t i = 0; i < pow3(n); i++) {
    const size_t words_idx = i / pow3(5);
    const size_t bits_idx = i % pow3(5);
    if ((data[4 * words_idx + bits_idx / 64] >> (bits_idx % 64)) & 1) {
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

  return {.implicants = implicants,
          .time_taken = time_end - time_start,
          .cycles_taken = end};
}
