#include "../cost.h"
#include "../header/solver_u32_lattice_bits.h"
#include "../memory.h"
#include "../utils/utils.h"
#include <immintrin.h>

static inline uint64_t min(uint64_t a, uint64_t b) { return (a < b) ? a : b; }

#define acc8(arr, i) *(((uint64_t *)((size_t)(arr) + ((i) / 8))))
#define pext(a, mask)                                                          \
  = ((uint64_t)_pext_u64((unsigned long long)(a), (unsigned long long)(mask)))

typedef result_t term_set_t;

/**
 * Based on `solver_u64_bands.c`
 *
 * Optimization: Using bit ops to parallelise the term merging for low indices
 * of leading dash.
 *
 * Each band is of the size binom(n, k) (for each dash alignment) times 2^(n-k)
 * (for each block of a dash alignment).
 */

size_t inv_block_idx(int n, int k, size_t index);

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

static inline void set(uint64_t *arr, size_t i, uint64_t val) {
  ALGO_OP(7);
  size_t id = i / 64;
  size_t offset = i % 64;
  arr[id] &= ~(1ULL << offset);
  arr[id] |= val << offset;
}

static inline void set1(uint64_t *arr, size_t i) {
  ALGO_OP(4);
  arr[i / 64] |= 1ULL << i % 64;
}

static inline uint64_t get(uint64_t *arr, size_t i) {
  ALGO_OP(4);
  size_t id = i / 64;
  size_t offset = i % 64;
  return 1 & (arr[id] >> offset);
}

size_t count(const size_t n, size_t dashes) {
  size_t c = 0;
  for (size_t i = 0; i < n; i++)
    c += (dashes >> i & 1);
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
  size_t dashes = inv_block_idx(n, k, index / body_size);
  size_t body = index % body_size;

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

size_t inv_block_idx(int n, int k, size_t index) {
  if (k == 0)
    return 0;
  if (k == n)
    return (1 << n) - 1;

  if (binom[n - 1][k] <= index) {
    SUPPORT_OP(2);
    return (1 << (n - 1)) +
           inv_block_idx(n - 1, k - 1, index - binom[n - 1][k]);
  } else {
    SUPPORT_OP(1);
    return inv_block_idx(n - 1, k, index);
  }
}

// Returns the next smallest dash:
// 0--00-0, 0b10  => 0b10
// 0--00-0, 0b100 => 0b1000
size_t next_dash(size_t dashes, int index) {
  while (index < 32 && !(dashes & (1 << index)))
    index += 1;
  return index;
}

static inline size_t block_count(int total, int dashes) {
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

void print_bin(uint64_t val) {
  for (int i = 63; i >= 0; i--) {
    printf("%d", (int)((val >> i) & 1));
  }
  printf("\n");
}

void merge_bit1(uint64_t dash_n, uint64_t bi, uint64_t body_sz, uint64_t block,
                uint64_t *not_imp) {
  for (uint64_t internal = 0; internal < body_sz; internal += 32) {
    // load
    size_t mask_sz = min(32, body_sz - internal);
    size_t prev_id =
        band_start[dash_n] + bi * body_sz * 2 + 2 * internal; // 0100-
    int64_t rest = prev_id % 8 + 2 * mask_sz - 64;

    uint64_t vals = acc8(not_imp, prev_id) >> prev_id % 8;
    if (rest > 0) { // value was not byte aligned
      uint64_t x = acc8(not_imp, prev_id + 1) << 64 - rest;
      vals &= ~0 << 64 - rest;
      vals |= x;
    }

    // compute
    uint64_t dashed_holed = (vals & b_msk) | ((vals & ~b_msk) >> 1);
    uint64_t mask = (1l << mask_sz) - 1;
    uint64_t dashed = _pext_u64(dashed_holed, b_msk);
    dashed &= mask;

    // for (int i2 = 0; i2 < mask_sz; i2++) {
    //   uint64_t zero_val = (vals >> 2 * i2) & 1;
    //   uint64_t one_val = (vals >> 2 * i2 + 1) & 1;
    //   uint64_t dash_val = (dashed >> i2) & 1;
    //   printf("\t\t\t\t%d | %d = %d\n", zero_val, one_val, dash_val);
    // }
    // store
    size_t curr_id =
        band_start[dash_n + 1] + block * body_sz + internal; // 01-0-
    uint64_t x = acc8(not_imp, curr_id);
    acc8(not_imp, curr_id) &= ~(mask << curr_id % 8);
    acc8(not_imp, curr_id) |= dashed << curr_id % 8;
    // if (x != acc8(not_imp, curr_id)) {
    //   print_bin(x);
    //   print_bin(acc8(not_imp, curr_id));
    //   continue;
    // }
  }
  // printf("\n");
}

result_t solve(const size_t n, const bool *f, uint64_t *not_i,
               uint64_t *not_maximal) {
  init(n);

  const size_t c = pow3(n);

  for (size_t v = 0; v < (1 << n); v++) {
    ALGO_OP(1);
    if (!f[v]) {
      set1(not_i, idx(n, v, 0));
    }
  }

  for (uint64_t dashes = 0; dashes < n; dashes++) {
    MEMORY_MARKER("dashes");
    uint64_t body_sz = 1 << (n - 1 - dashes);
    // printf("dashes: %d,\tbody_sz: %ld\n", dashes, body_sz);

    // Front index of dash added.
    for (int i = dashes; i < n; i++) {
      // Iterate all structure with this dash position
      size_t inner_block_count = block_count(i, dashes);
      size_t bit = 1 << (i - dashes);
      size_t mask = bit - 1;
      // printf("\ti: %d,\tinner_block_count: %d,\tbit: %d\t\n", i, inner_block_count, bit);
// 
      for (uint64_t bi = 0; bi < inner_block_count; bi++) {
        uint64_t block = block_count(i, dashes + 1) + bi;
        // printf("\t\tbi: %d,\tblock: %d\n", bi, block);
        if (bit == 1) {
          merge_bit1(dashes, bi, body_sz, block, not_i);
          continue;
        }

        for (int internal = 0; internal < body_sz; internal++) {
          size_t split_internal = (internal & mask) | ((internal & ~mask) << 1);

          size_t dashed =
              band_start[dashes + 1] + block * body_sz + internal; // 01-0-
          size_t zero =
              band_start[dashes] + bi * body_sz * 2 + split_internal; // 0100-
          size_t one = band_start[dashes] + bi * body_sz * 2 + split_internal +
                       bit; // 0110-

          uint64_t one_val = get(not_i, one);
          uint64_t zero_val = get(not_i, zero);
          uint64_t dash_val = one_val | zero_val;
          if (dash_val)
            set1(not_i, dashed);
        }
      }
    }
  }

  for (int dashes = 1; dashes < n + 1; dashes++) {
    size_t blocks = binom[n][dashes];
    size_t body_size = 1 << (n - dashes);

    for (size_t bi = 0; bi < blocks; bi++) {
      size_t dash_pattern = inv_block_idx(n, dashes, bi);
      int removed_dash_index = next_dash(dash_pattern, 0);

      // consider all options to remove the dash
      for (int i = 0; i < dashes; i++) {
        size_t sub_block =
            block_idx(n, dash_pattern ^ (1 << removed_dash_index));

        for (int internal = 0; internal < body_size; internal++) {
          size_t bit = 1 << (removed_dash_index - i);
          size_t mask = bit - 1;
          size_t split_internal = (internal & mask) | ((internal & ~mask) << 1);

          size_t dashed =
              band_start[dashes] + bi * body_size + internal; // 01-0-
          size_t zero = band_start[dashes - 1] + sub_block * body_size * 2 +
                        split_internal; // 0100-
          size_t one = band_start[dashes - 1] + sub_block * body_size * 2 +
                       split_internal + bit; // 0110-

          if (!get(not_i, dashed)) {
            set1(not_maximal, zero);
            set1(not_maximal, one);
          }
        }

        removed_dash_index = next_dash(dash_pattern, removed_dash_index + 1);
      }
    }
  }

  MEMORY_DONE("not_maximal");

  term_set_t primes;
  primes.count = 0;
  size_t primes_allocated = 16;
  primes.implicants =
      (implicant_t *)malloc(sizeof(implicant_t) * primes_allocated);

  for (int dashes = 0; dashes < n + 1; dashes++) {
    size_t start = band_start[dashes];
    size_t end = band_start[dashes + 1];
    for (size_t i = start; i < end; i++) {
      // if (!not_implicant[i] && !not_maximal[i]) {
      if (!get(not_i, i) && !get(not_maximal, i)) {
        if (primes_allocated == primes.count) {
          primes_allocated *= 2;
          primes.implicants = (implicant_t *)realloc(
              primes.implicants, sizeof(implicant_t) * primes_allocated);
        }
        primes.implicants[primes.count++] = inv_idx(n, dashes, i - start);
      }
    }
  }

  return primes;
}
