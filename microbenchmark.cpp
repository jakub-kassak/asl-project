#include "generator.hpp"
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
u8 *not_impl_base;
u8 *not_impl_opt;
u8 *not_max_base;
u8 *not_max_opt;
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

bool is_dash(u64 dashes, size_t index) { return (dashes & (1 << index)); }

size_t next_dash(u64 dashes, size_t index) {
  while (index < 32 && !is_dash(dashes, index)) index += 1;
  return index;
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

// ========================================================================= //

static void init(size_t n) {
  binom = static_cast<size_t **>(malloc((n + 1) * sizeof(size_t *)));

  binom[0] = static_cast<size_t *>(malloc(sizeof(size_t)));
  binom[0][0] = 1;

  for (size_t i = 1; i < n + 1; i++) {
    binom[i] = static_cast<size_t *>(malloc((i + 1) * sizeof(size_t)));
    binom[i][0] = 1;
    for (size_t j = 1; j < i; j++) {
      binom[i][j] = binom[i - 1][j - 1] + binom[i - 1][j];
    }
    binom[i][i] = 1;
  }

  band_start = static_cast<size_t *>(malloc((n + 2) * sizeof(size_t *)));
  band_start[0] = 0;
  for (size_t i = 1; i < n + 1; i++) {
    band_start[i] = binom[n][i - 1] * (1 << (n - (i - 1))) + band_start[i - 1];
  }
  band_start[n + 1] = band_start[n] + 1;
}

void time_not_impl(size_t n, size_t dash_pos) {
  const size_t num_dashes = __builtin_popcount(dash_pos);
  const size_t body_sz = 1 << (n - 1 - num_dashes);

  // TODO: consider looping?
  const size_t i = num_dashes;
  const size_t inner_bc = block_count(i, num_dashes);
  const size_t bit_pow = i - num_dashes;

  for (size_t bi = 0; bi < inner_bc; bi++) {
    const size_t dashed_bi = block_count(i, num_dashes + 1) + bi;

    const auto time_start_base = std::chrono::high_resolution_clock::now();
    merge_bit_base(num_dashes, bi, body_sz, dashed_bi, not_impl_opt, bit_pow);
    const auto time_end_base = std::chrono::high_resolution_clock::now();

    const auto time_start_opt = std::chrono::high_resolution_clock::now();
    // TODO: consider providing more detailed timing (for each function)
    if (bit_pow <= 2 && body_sz > 4) {
      merge_bit_low1(num_dashes, bi, body_sz, dashed_bi, not_impl_opt, bit_pow);
    } else if (bit_pow <= 6 && body_sz > 4) {
      merge_bit_low3(num_dashes, bi, body_sz, dashed_bi, not_impl_opt, bit_pow);
    } else if (bit_pow >= 8) {
      merge_bit_high(num_dashes, bi, body_sz, dashed_bi, not_impl_opt, bit_pow);
    } else {
      merge_bit_base(num_dashes, bi, body_sz, dashed_bi, not_impl_opt, bit_pow);
    }
    const auto time_end_opt = std::chrono::high_resolution_clock::now();

    cout << "======== Inner block [" << bi << "] ========" << endl;
    cout << "Base: " << time_end_base - time_start_base << endl;
    cout << "Opt: " << time_end_opt - time_start_opt << endl;
  }
}

void time_not_max(size_t n, size_t dash_pos) {
  const size_t num_dashes = __builtin_popcount(dash_pos);
  const size_t body_sz = 1 << (n - num_dashes);
  const size_t bi = block_idx(n, num_dashes);

  cout << "num_dashes: " << num_dashes << endl;

  size_t removed_di = next_dash(dash_pos, 0);
  for (size_t i = 0; i < num_dashes && removed_di < n; i++) {
    size_t removed_dash_pos = dash_pos ^ (1 << removed_di);
    size_t sub_block = block_idx(n, removed_dash_pos);
    size_t bit_pow = removed_di - i;

    const auto time_start_base = std::chrono::high_resolution_clock::now();
    remove_bit_base(num_dashes, bi, body_sz, sub_block, not_impl_base,
                    not_max_base, bit_pow);
    const auto time_end_base = std::chrono::high_resolution_clock::now();

    const auto time_start_opt = std::chrono::high_resolution_clock::now();
    if (bit_pow <= 4 && body_sz > 4) {
      remove_bit_low1(num_dashes, bi, body_sz, sub_block, not_impl_opt,
                      not_max_opt, bit_pow);
    } else if (bit_pow >= 8) {
      remove_bit_high(num_dashes, bi, body_sz, sub_block, not_impl_opt,
                      not_max_opt, bit_pow);
    } else {
      remove_bit_base(num_dashes, bi, body_sz, sub_block, not_impl_opt,
                      not_max_opt, bit_pow);
    }
    const auto time_end_opt = std::chrono::high_resolution_clock::now();

    cout << "======== Dash removed [" << removed_di << "] ========" << endl;
    cout << "Base: " << time_end_base - time_start_base << endl;
    cout << "Opt: " << time_end_opt - time_start_opt << endl;

    removed_di = next_dash(dash_pos, removed_di + 1);
  }
}

int main(int argc, char **argv) {
  const std::string help_msg = std::format(
      "Usage: {} [-s <seed>|-d <density>|-h] <n> <dash_pos> <impl|max>",
      argv[0]);

  int opt;
  size_t seed = 420;
  double density = 0.5;

  // Read argument
  while ((opt = getopt(argc, argv, "s:d:h")) != -1) {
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
  // TODO: implement converting from string?
  const size_t dash_pos = std::stoull(argv[optind + 1]);
  const std::string type = argv[optind + 2];

  if (type != "impl" && type != "max") {
    cout << "<type> must be either 'impl' or 'max'" << endl;
    return 1;
  }

  const std::vector<bool> f = generate_random_input(n, seed, density);
  bool *f_conv = new bool[1 << n];
  std::copy(f.begin(), f.end(), f_conv);

  init(n);
  const size_t c = std::pow(3, n);
  const size_t num_bytes = (c + 7) / 8;

  // Consider randomizing values in?
  not_impl_base = static_cast<u8 *>(calloc(num_bytes, sizeof(u8)));
  not_impl_opt = static_cast<u8 *>(calloc(num_bytes, sizeof(u8)));
  not_max_base = static_cast<u8 *>(calloc(num_bytes, sizeof(u8)));
  not_max_opt = static_cast<u8 *>(calloc(num_bytes, sizeof(u8)));

  for (size_t v = 0; v < size_t(1 << n); v++) {
    if (!f[v]) {
      set(not_impl_base, idx(n, v, 0), true);
      set(not_impl_opt, idx(n, v, 0), true);
    }
  }

  if (type == "impl") {
    time_not_impl(n, dash_pos);
  } else {
    time_not_max(n, dash_pos);
  }

  return 0;
}