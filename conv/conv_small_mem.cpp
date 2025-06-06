#include "../conv.hpp"
#include "../tsc_x86.h"
#include "../utils/utils.h"
#include <cassert>
#include <chrono>
#include <cmath>
#include <filesystem>

extern "C" {
#include "../header/solver_small_mem.h"
}

const size_t min_n = 0;
const size_t max_n = 64;

static inline bool get(uint8_t *arr, size_t i) {
  size_t id = i / 8;
  size_t offset = i % 8;
  return 1 & (arr[id] >> offset);
}

void read_rec(std::vector<uni_implicant> &implicants, const size_t n,
              uint8_t *maximal, const uint64_t prev_dash_pat, const int idx,
              const size_t body_size, const uint64_t dashes, FILE *file) {
  size_t byte_count = (body_size + 7) / 8;
  size_t total_written = 0;
  while (total_written < byte_count) {
    size_t read =
        fread(maximal + total_written, 1, byte_count - total_written, file);
    if (read == 0) {
      perror("fwrite failed");
      break;
    }
    total_written += read;
  }

  for (int i = 0; i < body_size; i++) {
    if (get(maximal, i)) {
      uint64_t body = i;
      for (int j = 0; j < n; j++) {
        if (prev_dash_pat >> j & 1) {
          size_t mask = (1 << j) - 1;

          body = (body & mask) | ((body & ~mask) << 1);
        }
      }
      implicants.push_back({.vars = body, .dashes = prev_dash_pat});
    }
  }

  if (idx < 0)
    return;
  for (int i = idx; i >= 0; i--) {
    uint64_t dash_pat = prev_dash_pat | (1ULL << i);
    read_rec(implicants, n, maximal, dash_pat, i - 1, body_size / 2, dashes + 1,
             file);
  }
}

run_result run_solve(const size_t n, const std::vector<bool> &f,
                     const bool verbose, const bool just_time) {
  assert(n <= 8 * sizeof(uint64_t));

  const size_t c = 1 << n;
  assert(f.size() == c);

  const size_t byte_count = std::max(1ULL, 3 * (1ULL << (n)) / 8);

  std::vector<uint8_t> input(byte_count, 0);
  for (size_t v = 0; v < c; v++) {
    if (f[v]) {
      input[v / 8] |= 1 << (v % 8);
    }
  }

  FILE *file = fopen("/tmp/data.bin", "wb+"); 
  FILE *file2 = fopen("/tmp/header.bin", "wb+"); 
  if (file == NULL) { 
    perror("Failed to open data.bin");
    exit(1);
  }

  uint8_t *output = (uint8_t *)calloc(byte_count, sizeof(uint8_t));
  myInt64 start, end;
  const auto time_start = std::chrono::high_resolution_clock::now();

  start = start_tsc();
  solve(n, &input[0], output, verbose, file);
  end = stop_tsc(start);

  const auto time_end = std::chrono::high_resolution_clock::now();

  std::vector<uni_implicant> implicants;

  if (!just_time) {
    // read the result from the file
    rewind(file);
    uint64_t curr_dash_pat = 0;
    int idx = n - 1;
    size_t body_size = 1ULL << n;
    uint64_t dashes = 0;
    read_rec(implicants, n, output, curr_dash_pat, idx, body_size, dashes,
             file);
  }

  free(output);
  fclose(file);
  // std::filesystem::remove("data.bin");

  return {.implicants = implicants,
          .time_taken = time_end - time_start,
          .cycles_taken = end};
}
