#include "../cost.h"
#include "../header/solver_u64.h"
#include "../memory.h"
#include "../timing.h"
#include "../tsc_x86.h"
#include "../utils/utils.h"
#include <immintrin.h>

typedef result_t term_set_t;

/**
 * Based on `solver_u64_bands.c`
 *
 * Optimization: Replace operations on bools with operations on bits.
 */

// From Jakubs'`u32_lattice_bits` with slight modifications.
static inline void set(uint8_t *arr, size_t i, bool val) {
  ALGO_OP(7);
  size_t id = i / 8;
  size_t offset = i % 8;
  arr[id] &= ~(1 << offset);
  arr[id] |= val << offset;
}

// From Jakubs'`u32_lattice_bits` with slight modifications.
static inline bool get(uint8_t *arr, size_t i) {
  ALGO_OP(4);
  size_t id = i / 8;
  size_t offset = i % 8;
  return 1 & (arr[id] >> offset);
}

// get(arr, 20)
// id = 2
// offset = 4
// arr[2] = (23, 22, 21, 20, 19, 18, 17, 16)
// arr[2] >> 4 = (0, ... , 0, 23, 22, 21, 20) & (0, ... 0, 1) = (0, ..., 0, 1)

uint64_t inv_block_idx(int n, int k, size_t index);

static size_t **binom;
static size_t *band_start;

static void init(size_t n) {
  binom = malloc((n + 1) * sizeof(size_t *));

  binom[0] = malloc(sizeof(size_t));
  binom[0][0] = 1;

  for (size_t i = 1; i < n + 1; i++) {
    binom[i] = malloc((i + 1) * sizeof(size_t));
    binom[i][0] = 1;
    for (size_t j = 1; j < i; j++) {
      binom[i][j] = binom[i - 1][j - 1] + binom[i - 1][j];
    }
    binom[i][i] = 1;
  }

  band_start = malloc((n + 2) * sizeof(size_t *));
  band_start[0] = 0;
  for (size_t i = 1; i < n + 1; i++) {
    band_start[i] = binom[n][i - 1] * (1 << (n - (i - 1))) + band_start[i - 1];
  }
  band_start[n + 1] = band_start[n] + 1;
}

size_t count(const size_t n, size_t dashes) {
  size_t c = 0;
  for (size_t i = 0; i < n; i++) c += (dashes >> i & 1);
  return c;
}

size_t idx(const size_t n, const uint64_t vars, const uint64_t dashes) {
  if (dashes == 0) {
    // Short cut for inserting.
    return vars;
  }

  size_t k = count(n, dashes);
  size_t remaining = k;
  size_t block_index = 0;
  uint64_t body = vars;

  for (int i = n - 1; i >= 0; i--) {
    if (remaining == i + 1) {
      body = body >> remaining;
      break;
    }

    if ((dashes >> i) & 1) {
      size_t mask = (1 << i) - 1;
      body = (body >> 1) & ~mask | body & mask;
      block_index += binom[i][remaining];
      remaining -= 1;
    }
  }

  size_t p = 1 << (n - k);
  return block_index * p + ((p - 1) & body);
}

implicant_t inv_idx(int n, int k, size_t index) {
  size_t body_size = 1 << (n - k);
  uint64_t dashes = inv_block_idx(n, k, index / body_size);
  uint64_t body = index % body_size;

  for (int i = 0; i < n; i++) {
    if (dashes >> i & 1) {
      size_t mask = (1 << i) - 1;

      body = (body & mask) | ((body & ~mask) << 1);
    }
  }

  return (implicant_t){.dashes = dashes, .vars = body};
}

size_t block_idx(int n, uint64_t dashes) {
  size_t index = 0;
  size_t k = count(n, dashes);

  for (int i = n - 1; i >= 0; i--) {
    if (k == i + 1) {
      break;
    }

    SUPPORT_OP(1);
    if ((dashes >> i) & 1) {
      SUPPORT_OP(1);
      index += binom[i][k];
      k -= 1;
    }
  }

  return index;
}

uint64_t inv_block_idx(int n, int k, size_t index) {
  if (k == 0)
    return 0;
  if (k == n)
    return (1 << n) - 1;

  if (binom[n - 1][k] <= index) {
    SUPPORT_OP(2);
    return (1ULL << (n - 1)) +
           inv_block_idx(n - 1, k - 1, index - binom[n - 1][k]);
  } else {
    SUPPORT_OP(1);
    return inv_block_idx(n - 1, k, index);
  }
}

// Returns the index of the next smallest dash from the given index:
// (0--00-0, 0b10)  => 0b10
// (0--00-0, 0b100) => 0b1000
int next_dash(uint64_t dashes, int index) {
  while (index < 32 && !(dashes & (1 << index))) index += 1;
  return index;
}

size_t block_count(int total, int dashes) {
  if (dashes > total)
    return 0;
  return binom[total][dashes];
}

void print_implicant(implicant_t imp, int n) {
  for (int i = n - 1; i >= 0; --i) {
    uint64_t mask = 1ULL << i;
    if (imp.dashes & mask) {
      printf("-");
    } else if (imp.vars & mask) {
      printf("1");
    } else {
      printf("0");
    }
  }
}

// xxx 0 (inner_block)
// OR
// xxx 1 (inner_block---at least )
static inline void merge_bit_high(uint8_t *not_implicant, uint64_t dashes,
                                  uint64_t body_size, uint64_t i, uint64_t bi,
                                  uint64_t block) {
  uint64_t offset = 1 << (i - dashes);
  for (uint64_t j = 0; j < (i - dashes + 1) - 8; j += 1) {
    // Calculating indices
    uint64_t zero_index = band_start[dashes] + bi * body_size * 2 + j * 256;
    uint64_t one_index = zero_index + offset;
    uint64_t dashed_index = band_start[dashes + 1] + block * body_size;

    // Getting dashed term
    __m256i zero =
        _mm256_loadu_si256((__m256i *)(not_implicant + zero_index / 8));
    __m256i one =
        _mm256_loadu_si256((__m256i *)(not_implicant + one_index / 8));
    __m256i dashed = _mm256_or_si256(zero, one);

    // Storing to not_implicant
    _mm256_storeu_si256((__m256i *)(not_implicant + dashed_index / 8), dashed);
  }
}

result_t solve(const uint64_t n, const bool *f, const bool verbose) {
  init(n);

  const uint64_t c = pow3(n);
  const uint64_t bytes = (c + 7) / 8;

  TIMING_TRACK("start");
  MEMORY_START("not_implicant", c);
  uint8_t *not_implicant = (uint8_t *)calloc(bytes, sizeof(uint8_t));
  TIMING_TRACK("calloc");

  // Set unpresent minterms to be *not* implicant
  for (uint64_t v = 0; v < (1 << n); v++) {
    ALGO_OP(1);
    if (!f[v]) {
      set(not_implicant, idx(n, v, 0), true);
    }
  }

  // Iterating through (curr) number of dashes
  for (uint64_t dashes = 0; dashes < n; dashes++) {
    TIMING_TRACK("not_implicant");
    MEMORY_MARKER("dashes");
    uint64_t body_size = 1 << (n - 1 - dashes);

    // Iterating through positions to insert
    for (int i = dashes; i < n; i++) {
      MEMORY_MARKER("i");
      // Iterate all combinations with the new dash at i position
      uint64_t inner_block_count = block_count(i, dashes);
      uint64_t bit_pow = (i - dashes);
      uint64_t bit = 1ULL << bit_pow;
      uint64_t mask = bit - 1;
      for (uint64_t bi = 0; bi < inner_block_count; bi++) {
        MEMORY_MARKER("bi");
        uint64_t block = block_count(i, dashes + 1) + bi;
        if (bit_pow >= 8) {
          merge_bit_high(not_implicant, dashes, body_size, i, bi, block);
          continue;
        }

        for (uint64_t internal = 0; internal < body_size; internal++) {
          uint64_t split_internal =
              (internal & mask) | ((internal & ~mask) << 1);

          // split_internal = offset of internal
          uint64_t dashed =
              band_start[dashes + 1] + block * body_size + internal; // 01[-]0-
          uint64_t zero = band_start[dashes] + bi * body_size * 2 +
                          split_internal; // 01[0]0-
          uint64_t one = band_start[dashes] + bi * body_size * 2 +
                         split_internal + bit; // 01[1]0-
          MEMORY_MARKER("internal");
          MEMORY_ACCESS(one);
          MEMORY_ACCESS(zero);
          MEMORY_ACCESS(dashed);
          ALGO_OP(1);

          set(not_implicant, dashed,
              get(not_implicant, one) || get(not_implicant, zero));
        }
      }
    }
  }
  MEMORY_DONE("not_implicant");

  uint8_t *not_maximal = (uint8_t *)calloc(bytes, sizeof(uint8_t));

  MEMORY_START("not_maximal", c);
  for (int dashes = 1; dashes < n + 1; dashes++) {
    TIMING_TRACK("not_maximal");
    MEMORY_MARKER("dashes");
    size_t blocks = binom[n][dashes];

    for (size_t bi = 0; bi < blocks; bi++) {
      MEMORY_MARKER("bi");
      uint64_t dash_pattern = inv_block_idx(n, dashes, bi);

      int removed_dash_index = next_dash(dash_pattern, 0);

      // consider all options to remove the dash
      for (int i = 0; i < dashes; i++) {
        size_t sub_block =
            block_idx(n, dash_pattern ^ (1 << removed_dash_index));

        size_t body_size = 1 << (n - dashes);

        for (uint64_t internal = 0; internal < body_size; internal++) {
          uint64_t bit = 1ULL << (removed_dash_index - i);
          uint64_t mask = bit - 1;
          size_t split_internal = (internal & mask) | ((internal & ~mask) << 1);

          size_t dashed =
              band_start[dashes] + bi * body_size + internal; // 01-0-
          size_t zero = band_start[dashes - 1] + sub_block * body_size * 2 +
                        split_internal; // 0100-
          size_t one = band_start[dashes - 1] + sub_block * body_size * 2 +
                       split_internal + bit; // 0110-

          MEMORY_MARKER("internal");
          MEMORY_ACCESS(one);
          MEMORY_ACCESS(zero);
          MEMORY_ACCESS(dashed);
          ALGO_OP(1);
          if (!get(not_implicant, dashed)) {
            set(not_maximal, zero, true);
            set(not_maximal, one, true);
          }
        }

        removed_dash_index = next_dash(dash_pattern, removed_dash_index + 1);
      }
    }
  }

  MEMORY_DONE("not_maximal");

  TIMING_TRACK("not_maximal done");

  term_set_t primes;
  primes.count = 0;
  size_t primes_allocated = 16;
  primes.implicants =
      (implicant_t *)malloc(sizeof(implicant_t) * primes_allocated);

  for (int dashes = 0; dashes < n + 1; dashes++) {
    size_t start = band_start[dashes];
    size_t end = band_start[dashes + 1];
    for (size_t i = start; i < end; i++) {
      if (!get(not_implicant, i) && !get(not_maximal, i)) {
        if (primes_allocated == primes.count) {
          primes_allocated *= 2;
          primes.implicants = (implicant_t *)realloc(
              primes.implicants, sizeof(implicant_t) * primes_allocated);
        }
        primes.implicants[primes.count++] = inv_idx(n, dashes, i - start);
      }
    }
  }

  TIMING_TRACK("final done");

  return primes;
}
