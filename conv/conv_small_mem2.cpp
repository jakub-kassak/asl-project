#include "../conv.hpp"
#include "../tsc_x86.h"
#include "../utils/utils.h"
#include <cassert>
#include <chrono>
#include <cmath>
#include <filesystem>

extern "C" {
#include "../header/solver_small_mem2.h"
#include <string.h>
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
      perror("fread failed");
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

/// Read the next header (two uint64_t’s) from f_header.
///   *dash_pat  – out: the dash_pattern word
///   *body_size – out: the body_bits word
///
/// Returns:
///   1 if a header was successfully read,
///   0 if EOF was reached (no more headers),
///   exits(EXIT_FAILURE) on any fread error.
int read_header(FILE *f_header, uint64_t *dash_pat, uint64_t *body_size) {
  uint64_t buffer[2];
  size_t got = fread(buffer, sizeof buffer[0], 2, f_header);

  if (got == 0) {
    // clean EOF
    if (feof(f_header))
      return 0;
    // unexpected error
    perror("read_header: fread failed");
    exit(EXIT_FAILURE);
  }

  if (got < 2) {
    // partial read—also treat as error
    fprintf(stderr, "read_header: expected 2 words, got %zu\n", got);
    exit(EXIT_FAILURE);
  }

  *dash_pat = buffer[0];
  *body_size = buffer[1];
  return 1;
}

run_result run_solve(const size_t n, const std::vector<bool> &f,
                     const bool verbose, const bool just_time) {
  assert(n <= 8 * sizeof(uint64_t));

  const size_t c = 1ULL << n;
  assert(f.size() == c);

  const size_t byte_count = std::max(1ULL, 3 * (1ULL << (n)) / 8);

  uint8_t *input = nullptr;
  int ret = posix_memalign((void **)&input, 32, byte_count);
  assert(ret == 0);
  memset(input, 0, byte_count);

  for (size_t v = 0; v < c; v++) {
    if (f[v]) {
      input[v / 8] |= 1 << (v % 8);
    }
  }

  FILE *f_data = fopen("/tmp/data.bin", "wb+");
  FILE *f_header = fopen("/tmp/header.bin", "wb+");
  if (f_data == NULL) {
    perror("Failed to open data.bin");
    exit(1);
  }

  uint8_t *output = nullptr;
  ret = posix_memalign((void **)&output, 32, byte_count);
  assert(ret == 0);
  myInt64 start, end;
  const auto time_start = std::chrono::high_resolution_clock::now();

  start = start_tsc();
  solve(n, &input[0], output, verbose, f_data, f_header);
  end = stop_tsc(start);

  const auto time_end = std::chrono::high_resolution_clock::now();

  std::vector<uni_implicant> implicants;

  if (!just_time) {
    // read the result from the file
    rewind(f_data);
    rewind(f_header);

    uint64_t dash_pat, body_size;
    while (read_header(f_header, &dash_pat, &body_size)) {
      size_t byte_count = (body_size + 7) / 8;
      size_t total_read = 0;
      while (total_read < byte_count) {
        size_t read = fread(output + total_read, 1, byte_count - total_read, f_data);
        if (read == 0) {
          perror("read_bits: fread data failed");
          exit(2);
        }
        total_read += read;
      }
      for (int i = 0; i < body_size; i++) {
        if (get(output, i)) {
          uint64_t body = i;
          for (int j = 0; j < n; j++) {
            if (dash_pat >> j & 1) {
              size_t mask = (1 << j) - 1;

              body = (body & mask) | ((body & ~mask) << 1);
            }
          }
          implicants.push_back({.vars = body, .dashes = dash_pat});
        }
      }
    }
  }

  free(output);
  fclose(f_data);
  fclose(f_header);
  std::filesystem::remove("/tmp/data.bin");
  std::filesystem::remove("/tmp/data.bin");

  return {.implicants = implicants,
          .time_taken = time_end - time_start,
          .cycles_taken = end};
}
