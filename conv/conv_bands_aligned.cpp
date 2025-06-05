#include "../conv.hpp"
#include "../tsc_x86.h"
#include "../utils/utils.h"
#include <cassert>
#include <chrono>
#include <cmath>

extern "C" {
#include "../header/solver_bands_aligned.h"
}

const size_t min_n = 0;
const size_t max_n = 64;

static uint64_t inv_block_idx(int n, int k, size_t index) {
  if (k == 0)
    return 0;
  if (k == n)
    return (1 << n) - 1;

  if (binom[n - 1][k] <= index) {
    return (1ULL << (n - 1)) +
           inv_block_idx(n - 1, k - 1, index - binom[n - 1][k]);
  } else {
    return inv_block_idx(n - 1, k, index);
  }
}

static uni_implicant inv_idx(int n, int k, size_t index) {
  size_t body_size = 1 << (n - k);
  uint64_t dashes = inv_block_idx(n, k, index / body_size);
  uint64_t body = index % body_size;

  for (int i = 0; i < n; i++) {
    if (dashes >> i & 1) {
      size_t mask = (1 << i) - 1;

      body = (body & mask) | ((body & ~mask) << 1);
    }
  }

  return {.vars = body, .dashes = dashes};
}

run_result run_solve(const size_t n, const std::vector<bool> &f,
                     const bool verbose, const bool just_time) {
  assert(n <= 8 * sizeof(uint64_t));

  const size_t c = 1 << n;
  assert(f.size() == c);

  const size_t byte_count = (std::pow(3, n) + 8 - 1) / 8;

  // Allocate aligned
  std::vector<uint8_t> input(byte_count + 32, 0);
  size_t input_offset = 32 - ((size_t) &input[0] % 32);
  //input += 32 - ((size_t) input % 32);

  for (size_t v = 0; v < c; v++) {
    if (f[v]) {
      input[input_offset + v / 8] |= 1 << (v % 8);
    }
  }

  // Allocate aligned
  uint8_t *output = (uint8_t *)calloc(byte_count + 32, sizeof(uint8_t));
  output += 32 - ((size_t) output % 32);

  myInt64 start, end;
  const auto time_start = std::chrono::high_resolution_clock::now();

  start = start_tsc();
  solve(n, &input[input_offset], output, verbose);
  end = stop_tsc(start);

  const auto time_end = std::chrono::high_resolution_clock::now();

  init_precomp_arrays(n);

  std::vector<uni_implicant> implicants;

  if (!just_time) {
    for (size_t dash_count = 0; dash_count <= n; dash_count++) {
      const size_t start_impl_idx = band_start[dash_count];
      const size_t end_impl_idx = band_start[dash_count + 1];
      for (size_t impl_idx = start_impl_idx; impl_idx < end_impl_idx;
           impl_idx++) {
        if (output[impl_idx / 8] & (1 << (impl_idx % 8))) {
          implicants.push_back(
              inv_idx(n, dash_count, impl_idx - start_impl_idx));
        }
      }
    }
  }

  return {.implicants = implicants,
          .time_taken = time_end - time_start,
          .cycles_taken = end};
}
