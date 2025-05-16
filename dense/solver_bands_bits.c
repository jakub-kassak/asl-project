#include "../cost.h"
#include "../header/solver_u64.h"
#include "../memory.h"
#include "../timing.h"
#include "../tsc_x86.h"
#include "../utils/utils.h"
#include <immintrin.h>

typedef result_t term_set_t;
typedef uint8_t u8;
typedef uint64_t u64;
typedef uint32_t u32;

#define get8(arr, i) (((uint64_t *)((size_t)(arr) + ((i) / 8))))
#define acc8(arr, i) *get8(arr, i)
#define pext(a, mask)                                                          \
  = ((uint64_t)_pext_u64((unsigned long long)(a), (unsigned long long)(mask)))

const u64 b_msk[] = {
    0b0101010101010101010101010101010101010101010101010101010101010101ULL,
    0b0011001100110011001100110011001100110011001100110011001100110011ULL,
    0b0000111100001111000011110000111100001111000011110000111100001111ULL,
    0b0000000011111111000000001111111100000000111111110000000011111111ULL,
    0b0000000000000000111111111111111100000000000000001111111111111111ULL,
};

static inline uint64_t min(uint64_t a, uint64_t b) { return (a < b) ? a : b; }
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
static inline bool get(const uint8_t *arr, size_t i) {
  ALGO_OP(4);
  size_t id = i / 8;
  size_t offset = i % 8;
  return 1 & (arr[id] >> offset);
}

uint64_t inv_block_idx(int n, int k, size_t index);

/**
 * After initializing for input size `n`:
 * Array of `n + 1` arrays.
 * For 0 <= i <= n, `binom[i]` is an array of `i + 1` integers, where
 * `binom[i][j]` is equal to the binomial coefficient `i` over `j`.
 */
static size_t **binom;
/**
 * After initializing for input size `n`:
 * Array of `n + 2` integers. `band_start[i]` is the total number of
 * implicants with fewer than `i` dashes. For i <= n, it is the index of
 * the first implicant with `i` dashes. For i = n + 1, it is the index one
 * past the last implicant.
 */
static size_t *band_start;

/// Initializes `binom` and `band_start` (see their documentation)
static void init(size_t n) {
  binom = malloc((n + 1) * sizeof(size_t *));

  for (size_t i = 0; i < n + 1; i++) {
    binom[i] = malloc((i + 1) * sizeof(size_t));
    binom[i][0] = 1;
    for (size_t j = 1; j < i; j++) {
      binom[i][j] = binom[i - 1][j - 1] + binom[i - 1][j];
    }
    binom[i][i] = 1;
  }

  band_start = malloc((n + 2) * sizeof(size_t *));
  band_start[0] = 0;
  for (size_t i = 1; i <= n + 1; i++) {
    band_start[i] = binom[n][i - 1] * (1 << (n - (i - 1))) + band_start[i - 1];
  }
}

/// Returns number of bits set to 1 in `dashes`. Assumes only the first `n`
/// bits of `dashes` are set.
size_t count(const size_t n, size_t dashes) {
  size_t c = 0;
  for (size_t i = 0; i < n; i++)
    c += (dashes >> i & 1);
  return c;
}

/// Returns the index of the implicant represented by `vars` and `dashes`.
/// Assumes the implicant is over `n` variables.
size_t idx(const size_t n, const uint64_t vars, const uint64_t dashes) {
  size_t dash_count = count(n, dashes);
  size_t dashes_remaining = dash_count;
  size_t block_index = 0;
  uint64_t body = vars;

  for (int i = n - 1; i >= 0; i--) {
    // this if-block is just an optimization (?)
    if (dashes_remaining == i + 1) {
      body = body >> dashes_remaining;
      break;
    }

    if ((dashes >> i) & 1) {
      size_t mask = (1 << i) - 1;

      // update body by leaving out its bit index `i`
      body = ((body >> 1) & ~mask) | (body & mask);

      block_index += binom[i][dashes_remaining];
      dashes_remaining--;
    }
  }

  size_t p = 1 << (n - dash_count);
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

// Returns the next smallest dash:
// 0--00-0, 0b10  => 0b10
// 0--00-0, 0b100 => 0b1000
int next_dash(uint64_t dashes, int index) {
  while (index < 32 && !(dashes & (1 << index)))
    index += 1;
  return index;
}

// Returns number of blocks with `dashes` dashes
// when there are `total` posible positions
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

static inline void merge_bit1(u64 dash_n, u64 bi, u64 body_sz, u64 block,
                              u8 *not_imp, size_t bit_pow) {
  for (u64 internal = 0; internal < body_sz; internal += 32) {
    // load
    size_t mask_sz = min(32, body_sz - internal);
    size_t prev_id =
        band_start[dash_n] + bi * body_sz * 2 + 2 * internal; // 0100-
    u64 vals = acc8(not_imp, prev_id);

    // compute
    u64 dashed_holed =
        (vals & b_msk[bit_pow]) | ((vals & ~b_msk[bit_pow]) >> (1l << bit_pow));
    u64 mask = (1l << mask_sz) - 1;
    u64 dashed = _pext_u64(dashed_holed, b_msk[bit_pow]);
    dashed &= mask;

    // store
    size_t curr_id =
        band_start[dash_n + 1] + block * body_sz + internal; // 01-0-
    acc8(not_imp, curr_id) &= ~(mask << curr_id % 8);
    acc8(not_imp, curr_id) |= dashed << curr_id % 8;
  }
}

static inline void reduce_bit1(u64 dash_n, u64 bi, uint64_t body_sz, u64 block,
                               u8 *not_imp, u8 *not_max, size_t bit_pow) {
  for (u64 internal = 0; internal < body_sz; internal += 32) {
    // load
    u64 mask_sz = min(32, body_sz - internal);
    u64 curr_id = band_start[dash_n] + bi * body_sz + internal; // 01-0-
    u64 dashes = acc8(not_imp, curr_id) >> (curr_id % 8);
    u64 dashes_masked = dashes & ((1l << mask_sz) - 1);

    // compute
    u64 dep = _pdep_u64(dashes, b_msk[bit_pow]);
    u64 dep2 = dep | (dep << (1l << bit_pow));
    u64 mask = mask_sz < 32 ? (1UL << (mask_sz * 2)) - 1 : UINT64_MAX;
    u64 dep3 = ~dep2 & mask;

    // store
    size_t prev_id =
        band_start[dash_n - 1] + block * body_sz * 2 + 2 * internal; // 0100-
    acc8(not_max, prev_id) |= dep3 << prev_id % 8;
  }
}

result_t solve(const size_t n, const bool *f, const bool verbose) {
  init(n);

  const size_t c = pow3(n);
  const size_t bytes = (c + 8 - 1) / 8;

  TIMING_TRACK("start");
  MEMORY_START("not_implicant", c);
  uint8_t *not_implicant = (uint8_t *)calloc(bytes, sizeof(uint8_t));
  TIMING_TRACK("calloc");

  for (size_t v = 0; v < (1 << n); v++) {
    ALGO_OP(1);
    if (!f[v]) {
      // the index of an implicant with no dashes is equal to the vars
      // representation of the implicant
      set(not_implicant, v, true);
    }
  }

  for (int dash_count = 0; dash_count < n; dash_count++) {
    // compute the `not_implicant` array for band with `dash_count + 1` dashes...

    TIMING_TRACK("not_implicant");
    MEMORY_MARKER("dashes");

    // Front index of dash added.
    for (int new_dash_idx = dash_count; new_dash_idx < n; new_dash_idx++) {
      // in the current band, compute the blocks with highest-index dash at `new_dash_idx`

      MEMORY_MARKER("i");
      // Iterate all structure with this dash position
      size_t inner_block_count = block_count(new_dash_idx, dash_count);
      for (int bi = 0; bi < inner_block_count; bi++) {
        MEMORY_MARKER("bi");
        size_t bit_pow = new_dash_idx - dash_count;
        size_t bit = 1 << bit_pow;
        size_t block = block_count(new_dash_idx, dash_count + 1) + bi;
        size_t body_size = 1 << (n - 1 - dash_count);
        if (bit_pow <= 4) {
          merge_bit1(dash_count, bi, body_size, block, not_implicant, bit_pow);
          continue;
        }

        for (uint64_t internal = 0; internal < body_size; internal++) {
          uint64_t mask = bit - 1;
          size_t split_internal = (internal & mask) | ((internal & ~mask) << 1);

          size_t dashed =
              band_start[dash_count + 1] + block * body_size + internal; // 01-0-
          size_t zero =
              band_start[dash_count] + bi * body_size * 2 + split_internal; // 0100-
          size_t one = band_start[dash_count] + bi * body_size * 2 +
                       split_internal + bit; // 0110-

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
  for (int dash_count = 1; dash_count < n + 1; dash_count++) {
    TIMING_TRACK("not_maximal");
    MEMORY_MARKER("dashes");
    size_t blocks = binom[n][dash_count];
    size_t body_size = 1 << (n - dash_count);

    for (size_t bi = 0; bi < blocks; bi++) {
      MEMORY_MARKER("bi");
      uint64_t dash_pattern = inv_block_idx(n, dash_count, bi);

      int removed_dash_index = next_dash(dash_pattern, 0);

      // consider all options to remove the dash
      for (int i = 0; i < dash_count; i++) {
        size_t sub_block =
            block_idx(n, dash_pattern ^ (1 << removed_dash_index));
        size_t bit_pow = removed_dash_index - i;
        size_t bit = 1l << bit_pow;

        if (bit_pow <= 4) {
          reduce_bit1(dash_count, bi, body_size, sub_block, not_implicant, not_maximal,
                      bit_pow);
        } else {
          for (uint64_t internal = 0; internal < body_size; internal++) {
            uint64_t mask = bit - 1;
            size_t split_internal =
                (internal & mask) | ((internal & ~mask) << 1);

            size_t dashed =
                band_start[dash_count] + bi * body_size + internal; // 01-0-
            size_t zero = band_start[dash_count - 1] + sub_block * body_size * 2 +
                          split_internal; // 0100-
            size_t one = band_start[dash_count - 1] + sub_block * body_size * 2 +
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

  for (int dash_count = 0; dash_count < n + 1; dash_count++) {
    size_t start = band_start[dash_count];
    size_t end = band_start[dash_count + 1];
    for (size_t i = start; i < end; i++) {
      if (!get(not_implicant, i) && !get(not_maximal, i)) {
        if (primes_allocated == primes.count) {
          primes_allocated *= 2;
          primes.implicants = (implicant_t *)realloc(
              primes.implicants, sizeof(implicant_t) * primes_allocated);
        }
        primes.implicants[primes.count++] = inv_idx(n, dash_count, i - start);
      }
    }
  }

  TIMING_TRACK("final done");

  return primes;
}
