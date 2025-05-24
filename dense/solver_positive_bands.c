#include <immintrin.h>

#include "../cost.h"
#include "../header/solver_bands_bits.h"
#include "../memory.h"
#include "../timing.h"
#include "../tsc_x86.h"
#include "../utils/utils.h"

/**
 * Based on `solver_bands_bits_optimized.c`
 *
 * Optimization: Don't do this parent block next_dash based maximal tracking as
 * it is to time consuming.
 */

typedef uint8_t u8;
typedef uint64_t u64;
typedef uint32_t u32;
typedef __m256i vec;

#define addr(arr, i) (((uint64_t *)((size_t)(arr) + ((i) / 8))))
#define acc8(arr, i) *addr(arr, i)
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

// To create at runtime
typedef union {
  __m256i vec;
  uint64_t arr[4];
} m256i_union_t;

const m256i_union_t ones = {.arr = {-1ULL, -1ULL, -1ULL, -1ULL}};

// From Jakubs'`u32_lattice_bits` with slight modifications.
static inline bool get(uint8_t *arr, size_t i) {
  SUPPORT_OP(4);
  size_t id = i / 8;
  size_t offset = i % 8;
  return 1 & (arr[id] >> offset);
}

// From Jakubs'`u32_lattice_bits` with slight modifications.
static inline void set(uint8_t *arr, size_t i, bool val) {
  SUPPORT_OP(7);
  size_t id = i / 8;
  size_t offset = i % 8;
  arr[id] &= ~(1 << offset);
  arr[id] |= val << offset;
}

size_t count(const size_t n, size_t dashes) {
  size_t c = 0;
  for (size_t i = 0; i < n; i++)
    c += (dashes >> i & 1);
  return c;
}

// Returns index of minterm (vars)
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

// Returns block id given positions of dashes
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

// Returns positions of dashes given band (k) and block index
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

int is_dash(uint64_t dashes, int index) { return (dashes & (1UL << index)); }

// Returns the index of the next smallest dash from the given index:
// (0--00-0, 0b10)  => 0b10
// (0--00-0, 0b100) => 0b1000
int next_dash(uint64_t dashes, int index) {
  while (index < 32 && !is_dash(dashes, index))
    index += 1;
  return index;
}

size_t block_count(int total, int dashes) {
  if (dashes > total)
    return 0;
  return binom[total][dashes];
}

void print_m256i(__m256i vec) {
  uint8_t bytes[32];
  _mm256_storeu_si256((__m256i *)bytes, vec);
  for (int i = 0; i < 32; ++i) {
    printf("%02x ", bytes[i]);
  }
  printf("\n");
}

// requires not_impl to be zeroed out
static inline void merge_bit_low1(u64 dash_n, u64 bi, u64 body_sz, u64 block,
                                  u8 *not_imp, size_t bit_pow) {
  u64 bit = 1L << bit_pow;
  for (u64 internal = 0; internal < body_sz; internal += 32) {
    // load
    size_t prev_id =
        band_start[dash_n] + bi * body_sz * 2 + 2 * internal; // 0100-
    u64 vals = ((u64 *)not_imp)[prev_id / 64];

    u64 dashed_holed =
        (vals & b_msk[bit_pow]) | ((vals & ~b_msk[bit_pow]) >> bit);

    u64 dashed = _pext_u64(dashed_holed, b_msk[bit_pow]);

    // store
    size_t curr_id =
        band_start[dash_n + 1] + block * body_sz + internal; // 01-0-
    ((u64 *)not_imp)[curr_id / 64] |= dashed << curr_id % 64;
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
    ALGO_OP(256);
    vec v15 = _mm256_or_si256(v14, v12);
    _mm256_storeu_si256((vec *)addr(not_imp, curr_id), v15);
  }
}

static inline void merge_bit_low7(u64 dash_n, u64 bi, u64 body_sz, u64 block,
                                  u8 *not_imp, size_t bit_pow) {
  static const u64 mask_arr[4]
      __attribute__((aligned(32))) = {UINT64_MAX, UINT64_MAX, 0, 0};
  if (body_sz == 128) {
    ALGO_OP(128);
    // load
    u64 prev_id = band_start[dash_n] + bi * body_sz * 2; // 0100-
    vec v1 = _mm256_lddqu_si256((vec *)addr(not_imp, prev_id));

    // compute
    vec v3 = _mm256_permute2x128_si256(v1, v1, 0x11);
    vec v5 = _mm256_or_si256(v1, v3);

    // store
    u64 curr_id = band_start[dash_n + 1] + block * body_sz; // 01-0-
    __m128i lower128 = _mm256_castsi256_si128(v5);
    _mm_storeu_si128((__m128i *)addr(not_imp, curr_id), lower128);
    return;
  }
  vec mask = _mm256_loadu_si256((vec *)mask_arr);
  for (u64 internal = 0; internal < body_sz; internal += 256) {
    ALGO_OP(256);
    // load
    u64 prev_id = band_start[dash_n] + bi * body_sz * 2 + 2 * internal; // 0100-
    vec v1 = _mm256_lddqu_si256((vec *)addr(not_imp, prev_id));
    vec v2 = _mm256_lddqu_si256((vec *)addr(not_imp, prev_id + 256));

    // compute
    vec v3 = _mm256_permute2x128_si256(v1, v1, 0x11);
    vec v4 = _mm256_permute2x128_si256(v2, v2, 0x00);

    vec v5 = _mm256_or_si256(v1, v3);
    vec v6 = _mm256_or_si256(v2, v4);

    vec v7 = _mm256_and_si256(mask, v5);
    vec v8 = _mm256_andnot_si256(mask, v6);

    vec v9 = _mm256_or_si256(v7, v8);
    u64 curr_id = band_start[dash_n + 1] + block * body_sz + internal; // 01-0-
    _mm256_storeu_si256((vec *)addr(not_imp, curr_id), v9);
  }
}

static inline void merge_bit_high(u64 dash_n, u64 bi, u64 body_sz, u64 block,
                                  u8 *not_imp, size_t bit_pow) {
  size_t inner_size = 1 << bit_pow;
  size_t outer_size = inner_size << 1;
  // Loop through the bits before i
  for (int j = 0; j < body_sz >> bit_pow; j++) {
    // Loop through bits after i (inner body)
    for (int k = 0; k < inner_size; k += 256) {
      // Calculating indices
      size_t dashed_index =
          band_start[dash_n + 1] + block * body_sz + j * inner_size + k;
      size_t zero_index =
          band_start[dash_n] + bi * body_sz * 2 + j * outer_size + k;
      size_t one_index = zero_index + inner_size;

      // Getting dashed term
      __m256i zero = _mm256_loadu_si256((__m256i *)(not_imp + zero_index / 8));
      __m256i one = _mm256_loadu_si256((__m256i *)(not_imp + one_index / 8));
      ALGO_OP(256);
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

    ALGO_OP(1);
    set(not_imp, dashed, get(not_imp, one) || get(not_imp, zero));
  }
}

static __m256i shuffle_masks[4];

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

static inline void remove_bit_u256(u8 *not_maximal, u8 *not_implicant, int bits,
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

      ALGO_OP(256);
      close_implicant =
          _mm256_or_si256(close_implicant, _mm256_or_si256(close_0, close_1));
    }

    // In 128 word flips.
    for (int b = 3; b < 7; b++) {
      ALGO_OP(256);
      close_implicant = _mm256_or_si256(
          close_implicant, _mm256_shuffle_epi8(impl, shuffle_masks[b - 3]));
    }

    // Shuffle 128 bit word.
    ALGO_OP(256);
    close_implicant = _mm256_or_si256(
        close_implicant, _mm256_permute2x128_si256(impl, impl, 0x01));

    for (int b = 8; b < bits; b++) {
      size_t other_actual_index =
          (band_start[dashes] + (*index ^ (1 << b))) / 8;
      __m256i other_not_impl =
          _mm256_loadu_si256((__m256i *)&not_implicant[other_actual_index]);
      __m256i other_impl =
          _mm256_andnot_si256(other_not_impl, _mm256_set1_epi64x(-1));

      ALGO_OP(256);
      close_implicant = _mm256_or_si256(close_implicant, other_impl);
    }

    __m256i not_max = _mm256_loadu_si256((__m256i *)&not_maximal[actual_index]);
    ALGO_OP(256);
    _mm256_storeu_si256((__m256i *)&not_maximal[actual_index],
                        _mm256_or_si256(not_max, close_implicant));
  }
}

static inline void remove_bit_u64(u8 *not_maximal, u8 *not_implicant, int bits,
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
      ALGO_OP(64);
      close_implicant |= ((~not_imp) & masks[b]) << (1 << b);
      close_implicant |= ((~not_imp >> (1 << b)) & masks[b]);
    }

    for (int b = 6; b < bits; b++) {
      size_t other_actual_index =
          (band_start[dashes] + (*index ^ (1 << b))) / 8;
      ALGO_OP(64);
      close_implicant |= ~(*((uint64_t *)&not_implicant[other_actual_index]));
    }

    ALGO_OP(64);
    *((uint64_t *)&not_maximal[actual_index]) |= close_implicant;
  }
}

static inline void remove_bit_u8(u8 *not_maximal, u8 *not_implicant, int bits,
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
      ALGO_OP(8);
      close_implicant |= ((~not_imp) & masks[b]) << (1 << b);
      close_implicant |= ((~not_imp >> (1 << b)) & masks[b]);
    }

    for (int b = 3; b < bits; b++) {
      size_t other_actual_index =
          (band_start[dashes] + (*index ^ (1 << b))) / 8;
      ALGO_OP(8);
      close_implicant |= ~not_implicant[other_actual_index];
    }

    ALGO_OP(8);
    not_maximal[actual_index] |= close_implicant;
  }
}

static inline void remove_bit_base(u8 *not_maximal, u8 *not_implicant, int bits,
                                   size_t *index, size_t band_size,
                                   size_t dashes) {
  for (; *index < band_size; *index += 1) {
    bool close_implicant = false;
    for (int b = 0; b < bits; b++) {
      ALGO_OP(1);
      if (!get(not_implicant, band_start[dashes] + (*index ^ (1 << b)))) {
        close_implicant = true;
      }
    }

    if (close_implicant) {
      ALGO_OP(1);
      set(not_maximal, band_start[dashes] + *index, true);
    }
  }
}

void solve(const size_t n, uint8_t *data, const bool verbose) {
  init_precomp_arrays(n);
  init_shuffle_mask();

  const size_t c = pow3(n);
  const size_t bytes = (c + 7) / 8;
  const size_t c2 = 1ull << n;
  const size_t bytes_data = (c2 + 7) / 8;

  TIMING_TRACK("start");
  MEMORY_START("not_implicant", c);
  uint8_t *not_implicant = (uint8_t *)calloc(bytes, sizeof(uint8_t));
  for (size_t i = 0; i < bytes_data; i++) {
    not_implicant[i] = ~data[i];
  }
  TIMING_TRACK("calloc");

  // Iterating through (curr) number of dashes
  for (size_t dashes = 0; dashes < n; dashes++) {
    TIMING_TRACK("not_implicant");
    MEMORY_MARKER("dashes");
    size_t body_size = 1 << (n - 1 - dashes);

    // Iterating through positions to insert
    for (size_t i = dashes; i < n; i++) {
      MEMORY_MARKER("i");
      // Iterate all combinations with the new dash at i position
      size_t inner_block_count = block_count(i, dashes);
      size_t bit_pow = (i - dashes);

      for (size_t bi = 0; bi < inner_block_count; bi++) {
        MEMORY_MARKER("bi");
        size_t dashed_block = block_count(i, dashes + 1) + bi;
        if (bit_pow <= 2 && body_size >= 32) {
          merge_bit_low1(dashes, bi, body_size, dashed_block, not_implicant,
                         bit_pow);
        } else if (bit_pow >= 3 && bit_pow <= 6 && body_size > 4) {
          merge_bit_low3(dashes, bi, body_size, dashed_block, not_implicant,
                         bit_pow);
        } else if (bit_pow == 7) {
          merge_bit_low7(dashes, bi, body_size, dashed_block, not_implicant,
                         bit_pow);
        } else if (bit_pow >= 8) {
          merge_bit_high(dashes, bi, body_size, dashed_block, not_implicant,
                         bit_pow);
        } else {
          merge_bit_base(dashes, bi, body_size, dashed_block, not_implicant,
                         bit_pow);
        }
      }
    }
  }
  MEMORY_DONE("not_implicant");

  uint8_t *not_maximal = (uint8_t *)calloc(bytes, sizeof(uint8_t));

  MEMORY_START("not_maximal", c);
  // Current dashes (band)
  for (size_t dashes = 0; dashes < n + 1; dashes++) {
    TIMING_TRACK("not_maximal");
    size_t blocks = binom[n][dashes];
    int bits = (n - dashes);
    size_t body_size = 1 << (n - dashes);

    size_t band_size = body_size * blocks;
    size_t index = 0;

    // Going through blocks
    if (band_start[dashes] % 256 == 0 && bits >= 8) {
      remove_bit_u256(not_maximal, not_implicant, bits, &index, band_size,
                      dashes);
    }

    if (band_start[dashes] % 64 == 0 && bits >= 6) {
      remove_bit_u64(not_maximal, not_implicant, bits, &index, band_size,
                     dashes);
    }

    // Finer grained optimized.
    if (band_start[dashes] % 8 == 0 && bits >= 3) {
      remove_bit_u8(not_maximal, not_implicant, bits, &index, band_size,
                    dashes);
    }

    // Clean up
    remove_bit_base(not_maximal, not_implicant, bits, &index, band_size,
                    dashes);
  }

  MEMORY_DONE("not_maximal");

  TIMING_TRACK("not_maximal done");

  for (size_t i = 0; i < bytes; i++) {
    data[i] = ~not_implicant[i] & ~not_maximal[i];
  }

  TIMING_TRACK("final done");
}
