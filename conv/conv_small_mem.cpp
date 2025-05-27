#include "../conv.hpp"
#include "../tsc_x86.h"
#include "../utils/utils.h"
#include <cassert>
#include <chrono>
#include <cmath>

extern "C" {
#include "../header/solver_small_mem.h"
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

  std::vector<uint8_t> input(byte_count, 0);
  for (size_t v = 0; v < c; v++) {
    if (f[v]) {
      input[v / 8] |= 1 << (v % 8);
    }
  }

  FILE *file = fopen("data.bin", "wb+"); // Changed "rwb" to "wb+"

  if (file == NULL) { // It's good practice to check if fopen succeeded
    perror("Failed to open data.bin");
    // Handle error appropriately, e.g., return or throw
    // For now, let's assume it won't fail for this example,
    // but in production code, this is crucial.
  }

  uint8_t *output = (uint8_t *)calloc(byte_count, sizeof(uint8_t));
  myInt64 start, end;
  const auto time_start = std::chrono::high_resolution_clock::now();

  start = start_tsc();
  solve(n, &input[0], output, verbose, file);
  end = stop_tsc(start);

  const auto time_end = std::chrono::high_resolution_clock::now();

  init_precomp_arrays(n);

  std::vector<uni_implicant> implicants;

  if (!just_time) {

    // read the result from a file
    rewind(file); // Set file position to the beginning for reading
    size_t total = 0;
    while (total < byte_count) {
      size_t n = fread(output + total, sizeof(uint8_t), byte_count - total, file);
      if (n == 0) {
        if (feof(file))
          break;
        if (ferror(file)) {
          perror("fread failed");
          break;
        }
      }
      total += n;
    }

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

  fclose(file);
  return {.implicants = implicants,
          .time_taken = time_end - time_start,
          .cycles_taken = end};
}
