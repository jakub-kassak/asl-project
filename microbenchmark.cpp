#include "generator.hpp"
#include <cassert>
#include <chrono>
#include <cmath>
#include <immintrin.h>
#include <iostream>
#include <unistd.h>

using std::cout, std::endl;

// typedef result_t term_set_t;
typedef uint8_t u8;
typedef uint64_t u64;
typedef uint32_t u32;
typedef __m256i vec;
typedef union {
  __m256i vec;
  u64 arr[4];
} vec_union_u64;

#define addr(arr, i) (((uint64_t *)((size_t)(arr) + ((i) / 8))))
#define acc8(arr, i) *addr(arr, i)
#define pext(a, mask)                                                          \
  = ((uint64_t)_pext_u64((unsigned long long)(a), (unsigned long long)(mask)))

const vec_union_u64 ones = {.arr = {-1ULL, -1ULL, -1ULL, -1ULL}};

const u64 b_msk[] = {
    0b0101010101010101010101010101010101010101010101010101010101010101ULL,
    0b0011001100110011001100110011001100110011001100110011001100110011ULL,
    0b0000111100001111000011110000111100001111000011110000111100001111ULL,
    0b0000000011111111000000001111111100000000111111110000000011111111ULL,
    0b0000000000000000111111111111111100000000000000001111111111111111ULL,
};

static size_t **binom;
static size_t *band_start;
static u8 *not_impl_base;
static u8 *not_impl_opt;
static u8 *not_max_base;
static u8 *not_max_opt;
static __m256i shuffle_masks[4];

// ========================== Auxiliary Functions ========================== //

static inline u64 min(u64 a, u64 b) { return (a < b) ? a : b; }

static inline bool get(u8 *arr, size_t i) {
  size_t id = i / 8;
  size_t offset = i % 8;
  return 1 & (arr[id] >> offset);
}

static inline void set(u8 *arr, size_t i, bool val) {
  size_t id = i / 8;
  size_t offset = i % 8;
  arr[id] &= ~(1 << offset);
  arr[id] |= val << offset;
}

// ========================= Band Helper Functions ========================= //

size_t count(const size_t n, const u64 dashes) {
  size_t c = 0;
  for (size_t i = 0; i < n; i++) c += (dashes >> i & 1);
  return c;
}

size_t block_count(const size_t lead_d, const size_t num_d) {
  if (num_d > lead_d)
    return 0;
  return binom[num_d][lead_d];
}

size_t idx(const size_t n, const u64 vars, const u64 dashes) {
  if (dashes == 0) {
    // Short cut for inserting.
    return vars;
  }

  size_t k = count(n, dashes);
  size_t remaining = k;
  size_t block_index = 0;
  u64 body = vars;

  for (size_t i = n - 1; i >= 0; i--) {
    if (remaining == i + 1) {
      body = body >> remaining;
      break;
    }

    if ((dashes >> i) & 1) {
      size_t mask = (1 << i) - 1;
      body = ((body >> 1) & ~mask) | (body & mask);
      block_index += binom[i][remaining];
      remaining -= 1;
    }
  }

  size_t p = 1 << (n - k);
  return block_index * p + ((p - 1) & body);
}

size_t block_idx(const int n, const u64 dashes) {
  size_t index = 0;
  size_t k = count(n, dashes);

  for (size_t i = n - 1; i >= 0; i--) {
    if (k == i + 1) {
      break;
    }

    if ((dashes >> i) & 1) {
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
    return (1ULL << (n - 1)) +
           inv_block_idx(n - 1, k - 1, index - binom[n - 1][k]);
  } else {
    return inv_block_idx(n - 1, k, index);
  }
}

bool is_dash(u64 dashes, size_t index) { return (dashes & (1UL << index)); }

size_t next_dash(u64 dashes, size_t index) {
  while (index < 32 && !is_dash(dashes, index)) index += 1;
  return index;
}

static void init_precomp_arrays(size_t n) {
  binom = (size_t **)malloc((n + 1) * sizeof(size_t *));

  for (size_t i = 0; i < n + 1; i++) {
    binom[i] = (size_t *)malloc((i + 1) * sizeof(size_t));
    binom[i][0] = 1;
    for (size_t j = 1; j < i; j++) {
      binom[i][j] = binom[i - 1][j - 1] + binom[i - 1][j];
    }
    binom[i][i] = 1;
  }

  band_start = (size_t *)malloc(2 * sizeof(size_t));
  band_start[0] = 0;
  band_start[1] = 1<<n;
}

static void init_shuffle_mask() {
  shuffle_masks[0] = _mm256_setr_epi8(1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13,
                                      12, 15, 14, 17, 16, 19, 18, 21, 20, 23,
                                      22, 25, 24, 27, 26, 29, 28, 31, 30);
  shuffle_masks[1] = _mm256_setr_epi8(
      0x02, 0x03, 0x00, 0x01, 0x06, 0x07, 0x04, 0x05, 0x0a, 0x0b, 0x08, 0x09,
      0x0e, 0x0f, 0x0c, 0x0d, 0x12, 0x13, 0x10, 0x11, 0x16, 0x17, 0x14, 0x15,
      0x1a, 0x1b, 0x18, 0x19, 0x1e, 0x1f, 0x1c, 0x1d);
  shuffle_masks[2] = _mm256_setr_epi8(
      0x04, 0x05, 0x06, 0x07, 0x00, 0x01, 0x02, 0x03, 0x0c, 0x0d, 0x0e, 0x0f,
      0x08, 0x09, 0x0a, 0x0b, 0x14, 0x15, 0x16, 0x17, 0x10, 0x11, 0x12, 0x13,
      0x1c, 0x1d, 0x1e, 0x1f, 0x18, 0x19, 0x1a, 0x1b);
  shuffle_masks[3] = _mm256_setr_epi8(
      0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f, 0x00, 0x01, 0x02, 0x03,
      0x04, 0x05, 0x06, 0x07, 0x18, 0x19, 0x1a, 0x1b, 0x1c, 0x1d, 0x1e, 0x1f,
      0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17);
}

// ======================== Not Implicant Functions ======================== //

static inline void merge_bit_low1(u64 dash_n, u64 bi, u64 body_sz, u64 block,
                                  u8 *not_imp, size_t bit_pow) {
  u64 bit = 1L << bit_pow;
  if (body_sz < 32) {
    // load
    size_t prev_id = band_start[dash_n] + bi * body_sz * 2; // 0100-
    u64 vals = acc8(not_imp, prev_id);

    // compute
    u64 dashed_holed =
        (vals & b_msk[bit_pow]) | ((vals & ~b_msk[bit_pow]) >> bit);
    u64 mask = (1l << body_sz) - 1;
    u64 dashed = _pext_u64(dashed_holed, b_msk[bit_pow]);
    dashed &= mask;

    // store
    size_t curr_id = band_start[dash_n + 1] + block * body_sz; // 01-0-
    acc8(not_imp, curr_id) &= ~(mask << curr_id % 8);
    acc8(not_imp, curr_id) |= dashed << curr_id % 8;
    return;
  }
  for (u64 internal = 0; internal < body_sz; internal += 32) {
    // load
    size_t prev_id =
        band_start[dash_n] + bi * body_sz * 2 + 2 * internal; // 0100-
    u64 vals = acc8(not_imp, prev_id);

    // compute
    u64 dashed_holed =
        (vals & b_msk[bit_pow]) | ((vals & ~b_msk[bit_pow]) >> bit);
    u64 dashed = _pext_u64(dashed_holed, b_msk[bit_pow]);

    // store
    size_t curr_id =
        band_start[dash_n + 1] + block * body_sz + internal; // 01-0-
    u64 x = acc8(not_imp, curr_id);
    acc8(not_imp, curr_id) |= dashed;
    u64 y = acc8(not_imp, curr_id);
  }
}

static inline vec mask256(u64 i) {
  const u64 A[3][4] __attribute__((aligned(32))) = {
      {UINT64_MAX, 0, 0, 0},
      {UINT64_MAX, UINT64_MAX, 0, 0},
      {UINT64_MAX, UINT64_MAX, UINT64_MAX, UINT64_MAX},
  };
  if (i == 128) {
    return _mm256_loadu_si256((const __m256i *)&A[1][0]);
  } else if (i == 256) {
    return _mm256_loadu_si256((const __m256i *)&A[2][0]);
  }
  u64 bit = (64 - i) % 64;

  vec a = _mm256_loadu_si256((const __m256i *)&A[0][0]);
  vec c = _mm256_srli_epi64(a, bit);
  return c;
}

static inline void merge_bit_low3(u64 dash_n, u64 bi, u64 body_sz, u64 block,
                                  u8 *not_imp, size_t bit_pow) {
  static const u8 mask_bytes[4][32] __attribute__((aligned(32))) = {
      // bit_pow == 3
      {0x00, 0xFF, 0x00, 0xFF, 0x00, 0xFF, 0x00, 0xFF, 0x00, 0xFF, 0x00,
       0xFF, 0x00, 0xFF, 0x00, 0xFF, 0x00, 0xFF, 0x00, 0xFF, 0x00, 0xFF,
       0x00, 0xFF, 0x00, 0xFF, 0x00, 0xFF, 0x00, 0xFF, 0x00, 0xFF},
      // bit_pow == 4
      {0x00, 0x00, 0xFF, 0xFF, 0x00, 0x00, 0xFF, 0xFF, 0x00, 0x00, 0xFF,
       0xFF, 0x00, 0x00, 0xFF, 0xFF, 0x00, 0x00, 0xFF, 0xFF, 0x00, 0x00,
       0xFF, 0xFF, 0x00, 0x00, 0xFF, 0xFF, 0x00, 0x00, 0xFF, 0xFF},
      // bit_pow == 5
      {0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00,
       0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF,
       0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF},
      // bit_pow == 6
      {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF,
       0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
       0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF}};
  static const u8 control_bytes[4][32] __attribute__((aligned(32))) = {
      // bit_pow == 3
      {0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
       0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15},
      // bit_pow == 4
      {0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15,
       0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15},
      // bit_pow == 5
      {0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 12, 13, 14, 15,
       0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 12, 13, 14, 15},
      // bit_pow == 6 (identity, no shuffle)
      {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
       0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}};
  static const u8 shift_right[4][32] __attribute__((aligned(32))) = {
      // bit_pow == 3 (shift = 1)
      {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0,
       1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0},
      // bit_pow == 4 (shift = 2)
      {2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1,
       2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1},
      // bit_pow == 5 (shift = 4)
      {4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3,
       4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3},
      // bit_pow == 6 (shift = 8)
      {8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7,
       8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7},
  };
  static const u8 shift_left[4][32] __attribute__((aligned(32))) = {
      // bit_pow == 3 (shift = 1)
      {15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14,
       15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14},
      // bit_pow == 4 (shift = 2)
      {14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13,
       14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13},
      // bit_pow == 5 (shift = 4)
      {12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
       12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11},
      // bit_pow == 6 (shift = 8)
      {8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7,
       8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7},
  };
  vec rshift = _mm256_loadu_si256((vec *)&shift_right[bit_pow - 3][0]);
  vec lshift = _mm256_loadu_si256((vec *)&shift_left[bit_pow - 3][0]);
  vec mask = _mm256_loadu_si256((vec *)&mask_bytes[bit_pow - 3][0]);
  vec control = _mm256_loadu_si256((vec *)&control_bytes[bit_pow - 3][0]);

  for (u64 internal = 0; internal < body_sz; internal += 256) {
    // load
    u64 prev_id = band_start[dash_n] + bi * body_sz * 2 + 2 * internal; // 0100-
    vec v1 = _mm256_lddqu_si256((vec *)addr(not_imp, prev_id));
    vec v2 = _mm256_lddqu_si256((vec *)addr(not_imp, prev_id + 256));

    // compute
    vec v3 = _mm256_shuffle_epi8(v1, rshift);
    vec v4 = _mm256_shuffle_epi8(v2, lshift);

    vec v5 = _mm256_or_si256(v1, v3);
    vec v6 = _mm256_or_si256(v2, v4);

    vec v7 = _mm256_andnot_si256(mask, v5);
    vec v8 = _mm256_and_si256(mask, v6);

    vec v9 = _mm256_or_si256(v7, v8);

    vec v10 = _mm256_shuffle_epi8(v9, control);
    vec v11 = _mm256_permute4x64_epi64(v10, 0b11011000);
    u64 store_mask_sz = min(256, body_sz - internal);
    vec store_mask = mask256(store_mask_sz);
    vec v12 = _mm256_and_si256(store_mask, v11);

    // store
    u64 curr_id = band_start[dash_n + 1] + block * body_sz + internal; // 01-0-
    vec v13 = _mm256_lddqu_si256((vec *)addr(not_imp, curr_id));
    vec v14 = _mm256_andnot_si256(store_mask, v13);
    vec v15 = _mm256_or_si256(v14, v12);
    _mm256_storeu_si256((vec *)addr(not_imp, curr_id), v15);
  }
}

static inline void merge_bit_high(u64 dash_n, u64 bi, u64 body_sz, u64 block,
                                  u8 *not_imp, size_t bit_pow) {
  size_t inner_size = 1 << bit_pow;
  size_t outer_size = inner_size << 1;
  // Loop through the bits before i
  for (size_t j = 0; j < body_sz >> bit_pow; j++) {
    // Loop through bits after i (inner body)
    for (size_t k = 0; k < inner_size; k += 256) {
      // Calculating indices
      size_t dashed_index =
          band_start[dash_n + 1] + block * body_sz + j * inner_size + k;
      size_t zero_index =
          band_start[dash_n] + bi * body_sz * 2 + j * outer_size + k;
      size_t one_index = zero_index + inner_size;

      // Getting dashed term
      __m256i zero = _mm256_loadu_si256((__m256i *)(not_imp + zero_index / 8));
      __m256i one = _mm256_loadu_si256((__m256i *)(not_imp + one_index / 8));
      __m256i dashed = _mm256_or_si256(zero, one);

      // Storing to not_implicant
      _mm256_storeu_si256((__m256i *)(not_imp + dashed_index / 8), dashed);
    }
  }
}

static inline void merge_bit_base(u64 dash_n, u64 bi, u64 body_sz, u64 block,
                                  u8 *not_imp, size_t bit_pow) {
  size_t bit = 1ULL << bit_pow;
  size_t mask = bit - 1;

  for (size_t internal = 0; internal < body_sz; internal++) {
    size_t split_internal = (internal & mask) | ((internal & ~mask) << 1);

    // split_internal = offset of internal
    size_t dashed =
        band_start[dash_n + 1] + block * body_sz + internal; // 01[-]0-
    size_t zero =
        band_start[dash_n] + bi * body_sz * 2 + split_internal; // 01[0]0-
    size_t one =
        band_start[dash_n] + bi * body_sz * 2 + split_internal + bit; // 01[1]0-

    set(not_imp, dashed, get(not_imp, one) || get(not_imp, zero));
  }
}

// ========================= Not Maximal Functions ========================= //

static inline void remove_bit_low1(u64 dash_n, u64 bi, u64 body_sz, u64 block,
                                   u8 *not_imp, u8 *not_max, size_t bit_pow) {
  u64 bit = 1l << bit_pow;
  if (body_sz < 32) {
    // load
    u64 curr_id = band_start[dash_n] + bi * body_sz; // 01-0-
    u64 dashes = acc8(not_imp, curr_id) >> (curr_id % 8);

    // compute
    u64 dep = _pdep_u64(dashes, b_msk[bit_pow]);
    u64 dep2 = dep | (dep << bit);
    u64 mask = (1UL << (body_sz * 2)) - 1;
    u64 dep3 = ~dep2 & mask;

    // store
    size_t prev_id = band_start[dash_n - 1] + block * body_sz * 2; // 0100-
    acc8(not_max, prev_id) |= dep3 << prev_id % 8;
    return;
  }
  for (u64 internal = 0; internal < body_sz; internal += 32) {
    // load
    u64 curr_id = band_start[dash_n] + bi * body_sz + internal; // 01-0-
    u64 dashes = acc8(not_imp, curr_id);

    // compute
    u64 dep = _pdep_u64(dashes, b_msk[bit_pow]);
    u64 dep2 = dep | (dep << bit);
    u64 dep3 = ~dep2;

    // store
    size_t prev_id =
        band_start[dash_n - 1] + block * body_sz * 2 + 2 * internal; // 0100-
    acc8(not_max, prev_id) |= dep3;
  }
}

static inline void remove_bit_high(u64 dash_n, u64 bi, u64 body_sz, u64 block,
                                   u8 *not_imp, u8 *not_max, size_t bit_pow) {
  size_t inner_size = 1 << bit_pow;
  // Loop through bits before i
  for (size_t j = 0; j < body_sz >> bit_pow; j++) {
    // Loop through bits after i (inner body)
    for (size_t k = 0; k < inner_size; k += 256) {
      // Calculating indices
      size_t dashed_index =
          band_start[dash_n] + bi * body_sz + j * inner_size + k;
      size_t zero_index = band_start[dash_n - 1] + block * body_sz * 2 +
                          j * (inner_size << 1) + k;
      size_t one_index = zero_index + inner_size;

      // Getting dashed term
      __m256i dashed =
          _mm256_loadu_si256((__m256i *)(not_imp + dashed_index / 8));
      __m256i zero = _mm256_loadu_si256((__m256i *)(not_max + zero_index / 8));
      __m256i one = _mm256_loadu_si256((__m256i *)(not_max + one_index / 8));

      // NOT into OR
      __m256i dashed_flipped = _mm256_xor_si256(dashed, ones.vec);
      __m256i zero_updated = _mm256_or_si256(dashed_flipped, zero);
      __m256i one_updated = _mm256_or_si256(dashed_flipped, one);

      // Storing to not_maximal
      _mm256_storeu_si256((__m256i *)(not_max + zero_index / 8), zero_updated);
      _mm256_storeu_si256((__m256i *)(not_max + one_index / 8), one_updated);
    }
  }
}

static inline void remove_bit_base(u64 dash_n, u64 bi, uint64_t body_sz,
                                   u64 block, u8 *not_imp, u8 *not_max,
                                   size_t bit_pow) {
  size_t bit = 1ULL << bit_pow;
  size_t mask = bit - 1;
  for (size_t internal = 0; internal < body_sz; internal++) {
    size_t split_internal = (internal & mask) | ((internal & ~mask) << 1);

    size_t dashed = band_start[dash_n] + bi * body_sz + internal; // 01-0-
    size_t zero =
        band_start[dash_n - 1] + block * body_sz * 2 + split_internal; // 0100-
    size_t one = band_start[dash_n - 1] + block * body_sz * 2 + split_internal +
                 bit; // 0110-

    if (!get(not_imp, dashed)) {
      set(not_max, zero, true);
      set(not_max, one, true);
    }
  }
}

// ====================== Not Maximal Functions (new) ====================== //

static inline void remove_bit_1(u8 *not_maximal, u8 *not_implicant, int bits,
                                size_t *index, size_t band_size,
                                size_t dashes) {
  for (; *index < band_size - 255; *index += 256) {
    size_t actual_index = (band_start[dashes] + *index) / 8;
    __m256i not_imp =
        _mm256_loadu_si256((__m256i *)&not_implicant[actual_index]);

    __m256i close_implicant = _mm256_setzero_si256();

    __m256i masks[3] = {
        _mm256_set1_epi8(0b01010101),
        _mm256_set1_epi8(0b00110011),
        _mm256_set1_epi8(0b00001111),
    };

    __m256i impl = _mm256_andnot_si256(not_imp, _mm256_set1_epi64x(-1));
    for (int b = 0; b < 3; b++) {
      int shift = 1 << b;
      __m256i close_1 =
          _mm256_slli_epi64(_mm256_and_si256(impl, masks[b]), shift);
      __m256i close_0 =
          _mm256_and_si256(_mm256_srli_epi64(impl, shift), masks[b]);

      close_implicant =
          _mm256_or_si256(close_implicant, _mm256_or_si256(close_0, close_1));
    }

    // In 128 word flips.
    for (int b = 3; b < 7; b++) {
      close_implicant = _mm256_or_si256(
          close_implicant, _mm256_shuffle_epi8(impl, shuffle_masks[b - 3]));
    }

    // Shuffle 128 bit word.
    close_implicant = _mm256_or_si256(
        close_implicant, _mm256_permute2x128_si256(impl, impl, 0x01));

    for (int b = 8; b < bits; b++) {
      size_t other_actual_index =
          (band_start[dashes] + (*index ^ (1 << b))) / 8;
      __m256i other_not_impl =
          _mm256_loadu_si256((__m256i *)&not_implicant[other_actual_index]);
      __m256i other_impl =
          _mm256_andnot_si256(other_not_impl, _mm256_set1_epi64x(-1));
      close_implicant = _mm256_or_si256(close_implicant, other_impl);
    }

    __m256i not_max = _mm256_loadu_si256((__m256i *)&not_maximal[actual_index]);
    _mm256_storeu_si256((__m256i *)&not_maximal[actual_index],
                        _mm256_or_si256(not_max, close_implicant));
  }
}

static inline void remove_bit_2(u8 *not_maximal, u8 *not_implicant, int bits,
                                size_t *index, size_t band_size,
                                size_t dashes) {
  for (; *index < band_size - 63; *index += 64) {
    size_t actual_index = (band_start[dashes] + *index) / 8;
    uint64_t not_imp = *((uint64_t *)&not_implicant[actual_index]);

    uint64_t close_implicant = 0;

    static uint64_t masks[6] = {
        0b0101010101010101010101010101010101010101010101010101010101010101UL,
        0b0011001100110011001100110011001100110011001100110011001100110011UL,
        0b0000111100001111000011110000111100001111000011110000111100001111UL,
        0b0000000011111111000000001111111100000000111111110000000011111111UL,
        0b0000000000000000111111111111111100000000000000001111111111111111UL,
        0b0000000000000000000000000000000011111111111111111111111111111111UL,
    };

    for (int b = 0; b < 6; b++) {
      close_implicant |= ((~not_imp) & masks[b]) << (1 << b);
      close_implicant |= ((~not_imp >> (1 << b)) & masks[b]);
    }

    for (int b = 6; b < bits; b++) {
      size_t other_actual_index =
          (band_start[dashes] + (*index ^ (1 << b))) / 8;
      close_implicant |= ~(*((uint64_t *)&not_implicant[other_actual_index]));
    }

    *((uint64_t *)&not_maximal[actual_index]) |= close_implicant;
  }
}

static inline void remove_bit_3(u8 *not_maximal, u8 *not_implicant, int bits,
                                size_t *index, size_t band_size,
                                size_t dashes) {
  for (; *index < band_size - 7; *index += 8) {
    size_t actual_index = (band_start[dashes] + *index) / 8;
    uint8_t not_imp = not_implicant[actual_index];

    uint8_t close_implicant = 0;

    uint8_t masks[3] = {
        0b01010101,
        0b00110011,
        0b00001111,
    };

    for (int b = 0; b < 3; b++) {
      close_implicant |= ((~not_imp) & masks[b]) << (1 << b);
      close_implicant |= ((~not_imp >> (1 << b)) & masks[b]);
    }

    for (int b = 3; b < bits; b++) {
      size_t other_actual_index =
          (band_start[dashes] + (*index ^ (1 << b))) / 8;
      close_implicant |= ~not_implicant[other_actual_index];
    }

    not_maximal[actual_index] |= close_implicant;
  }
}

static inline void remove_bit_cleanup(u8 *not_maximal, u8 *not_implicant,
                                      int bits, size_t *index, size_t band_size,
                                      size_t dashes) {
  for (; *index < band_size; *index += 1) {
    bool close_implicant = false;
    for (int b = 0; b < bits; b++) {
      if (!get(not_implicant, band_start[dashes] + (*index ^ (1 << b)))) {
        close_implicant = true;
      }
    }

    if (close_implicant) {
      set(not_maximal, band_start[dashes] + *index, true);
    }
  }
}

// This is the dash position in the block.
void time_not_impl(size_t n, size_t dash_pos) {
  if (dash_pos >= n) {
    cout << "dash_pos < n" << endl;
    return;
  }
  const size_t body_sz = 1 << (n - 1);

  const int repetitions = 10;

  // Warm up CPU.
  for(int i = 0; i < repetitions; i++) {
    merge_bit_base(0, 0, body_sz, 0, not_impl_opt, dash_pos);
  }
  
  const auto time_start_base = std::chrono::high_resolution_clock::now();
  for(int i = 0; i < repetitions; i++) {
    merge_bit_base(0, 0, body_sz, 0, not_impl_opt, dash_pos);
  }
  const auto time_end_base = std::chrono::high_resolution_clock::now();
  
  const char *optimization = "Base";
  const auto time_start_opt = std::chrono::high_resolution_clock::now();
  for(int i = 0; i < repetitions; i++) {
    if (dash_pos <= 2 && body_sz > 4) {
      optimization = "merge_bit_low1";
      merge_bit_low1(0, 0, body_sz, 0, not_impl_opt,
        dash_pos);
    } else if (dash_pos >= 3 && dash_pos <= 6 && body_sz > 4) {
      optimization = "merge_bit_low3";
      merge_bit_low3(0, 0, body_sz, 0, not_impl_opt,
        dash_pos);
    } else if (dash_pos >= 8) {
      optimization = "merge_bit_high";
      merge_bit_high(0, 0, body_sz, 0, not_impl_opt,
        dash_pos);
    } else {
      merge_bit_base(0, 0, body_sz, 0, not_impl_opt,
        dash_pos);
    }
  }
  const auto time_end_opt = std::chrono::high_resolution_clock::now();

  cout << "======== Implicant Step [dash position " << dash_pos << "] ========" << endl;
  cout << "Base: " << (time_end_base - time_start_base)/repetitions << endl;
  cout << "Opt(" << optimization << "): " << (time_end_opt - time_start_opt)/repetitions << endl;
}

void time_not_max(size_t n, size_t dash_pos) {
  const size_t body_sz = 1 << n;

  if((dash_pos != 8 && dash_pos != 6 && dash_pos != 3) || n < dash_pos) {
    cout << "dash_pos represents the optimization choice. Please choose between: 3 (u8), 6 (u64), & 8 (u256), dash_pos <= n" << endl;
    return;
  }

  size_t index = 0;
  const int repetitions = 10;

  // Warm up
  for(int i = 0; i < repetitions; i++) {
    size_t index = 0;
    remove_bit_cleanup(not_max_opt, not_impl_opt, n, &index, body_sz, 0);
  }

  const auto time_start_base = std::chrono::high_resolution_clock::now();
  for(int i = 0; i < repetitions; i++) {
    size_t index = 0;
    remove_bit_cleanup(not_max_opt, not_impl_opt, n, &index, body_sz, 0);
  }
  const auto time_end_base = std::chrono::high_resolution_clock::now();
  
  const char *optimization = "none";
  const auto time_start_opt = std::chrono::high_resolution_clock::now();
  for(int i = 0; i < repetitions; i++) {
    size_t index = 0;
    // Going through blocks
    if (band_start[0] % 256 == 0 && n >= 8 && dash_pos == 8) {
      optimization = "u256";
      remove_bit_1(not_max_opt, not_impl_opt, n, &index, body_sz, 0);
    }
    
    if (band_start[0] % 64 == 0 && n >= 6, dash_pos == 6) {
      optimization = "u64";
      remove_bit_2(not_max_opt, not_impl_opt, n, &index, body_sz, 0);
    }
    
    // Finer grained optimized.
    if (band_start[0] % 8 == 0 && n >= 3, dash_pos == 3) {
      optimization = "u8";
      remove_bit_3(not_max_opt, not_impl_opt, n, &index, body_sz, 0);
    }

    // Clean up
    remove_bit_cleanup(not_max_opt, not_impl_opt, n, &index, body_sz, 0);
  }
  const auto time_end_opt = std::chrono::high_resolution_clock::now();

  cout << "======== Maximal Step ========" << endl;
  cout << "Base: " << (time_end_base - time_start_base)/repetitions << endl;
  cout << "Opt(" << optimization << "): " << (time_end_opt - time_start_opt)/repetitions << endl;
}

int main(int argc, char **argv) {
  const std::string help_msg = std::format(
      "Usage: {} [-s <seed>|-d <density>|-a|-h] <n> <dash_pos> <impl|max>",
      argv[0]);

  int opt;
  bool do_all = false;
  size_t seed = 420;
  double density = 0.5;

  // Read argument
  while ((opt = getopt(argc, argv, "s:d:ha")) != -1) {
    switch (opt) {
    case 's':
      if (optarg == nullptr || optarg[0] == '\0') {
        cout << "'-s' needs an input" << endl;
        exit(EXIT_FAILURE);
      }
      seed = std::stoull(optarg);
      break;
    case 'd':
      if (optarg == nullptr || optarg[0] == '\0') {
        cout << "'-d' needs an input" << endl;
        exit(EXIT_FAILURE);
      }
      density = std::stod(optarg);
      break;
    case 'a':
      do_all = true;
      break;
    case 'h':
      cout << help_msg << endl;
      return 0;
    default:
      cout << help_msg << endl;
      return 1;
    }
  }

  if (argc - optind != 3) {
    std::cout << help_msg << endl;
    exit(EXIT_FAILURE);
  }

  const size_t n = std::stoull(argv[optind]);
  const size_t dash_pos = std::stoull(argv[optind + 1]);
  const std::string type = argv[optind + 2];

  if (type != "impl" && type != "max") {
    cout << "<type> must be either 'impl' or 'max'" << endl;
    return 1;
  }

  const std::vector<bool> f = generate_random_input(n, seed, density);

  const size_t c = 1 << n;
  const size_t num_bytes = (std::pow(2, n) * 2) / 8;

  // Consider randomizing values in?
  not_impl_base = static_cast<u8 *>(calloc(num_bytes, sizeof(u8)));
  not_impl_opt = static_cast<u8 *>(calloc(num_bytes, sizeof(u8)));
  not_max_base = static_cast<u8 *>(calloc(num_bytes, sizeof(u8)));
  not_max_opt = static_cast<u8 *>(calloc(num_bytes, sizeof(u8)));

  std::vector<u8> data(num_bytes, 0);
  for (size_t v = 0; v < c; v++) {
    if (f[v]) {
      data[v / 8] |= 1 << (v % 8);
    }
  }

  init_precomp_arrays(n);
  init_shuffle_mask();

  for (size_t i = 0; i < num_bytes; i++) {
    not_impl_opt[i] = ~data[i];
    not_impl_base[i] = ~data[i];
  }

  if (type == "impl") {
    if(do_all) {
      for(size_t i = 0; i < n; i++) {
        time_not_impl(n, i);
      }
    }
  } else {
    if(do_all) {
      time_not_max(n, 3);
      time_not_max(n, 6);
      time_not_max(n, 8);
    }
    else {
      time_not_max(n, dash_pos);
    }
  }

  return 0;
}