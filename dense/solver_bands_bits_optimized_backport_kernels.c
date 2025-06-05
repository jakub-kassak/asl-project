// This solver has UB. Check by running after compilation with
// -fsanitize=undefined.
#include <immintrin.h>

#include "../cost.h"
#include "../header/solver_bands_bits.h"
#include "../memory.h"
#include "../timing.h"
#include "../tsc_x86.h"
#include "../utils/utils.h"

/**
 * Based on `solver_u64_bands_optimized.c`
 *
 * Note: this version a backport just to estimate the performance
 * of this optimization if done all at once.
 */

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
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
  ALGO_OP(4);
  size_t id = i / 8;
  size_t offset = i % 8;
  return 1 & (arr[id] >> offset);
}

// From Jakubs'`u32_lattice_bits` with slight modifications.
static inline void set(uint8_t *arr, size_t i, bool val) {
  ALGO_OP(7);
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

bool is_dash(uint64_t dashes, int index) { return (dashes & (1UL << index)); }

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

static inline void merge_bit_low1(u64 dash_n, u64 bi, u64 body_sz, u64 block,
                                  u8 *imp, size_t dash_pos) {
  u64 bit = 1L << dash_pos;
  size_t prev_id = band_start[dash_n] + bi * body_sz * 2;    // 0100-
  size_t curr_id = band_start[dash_n + 1] + block * body_sz; // 01-0-
  if (body_sz == 8) {
    // load
    u16 vals = ((u16 *)imp)[prev_id / 16];

    u64 dashed_holed =
        (vals & b_msk[dash_pos]) | ((vals & ~b_msk[dash_pos]) >> bit);

    u64 dashed = _pext_u64(dashed_holed, b_msk[dash_pos]);

    // store
    imp[curr_id / 8] = ((u8)dashed);
    return;
  }
  if (body_sz == 16) {
    // load
    u32 vals = ((u32 *)imp)[prev_id / 32];

    u64 dashed_holed =
        (vals & b_msk[dash_pos]) | ((vals & ~b_msk[dash_pos]) >> bit);

    u64 dashed = _pext_u64(dashed_holed, b_msk[dash_pos]);

    // store
    ((u16 *)imp)[curr_id / 16] = ((u16)dashed);
    return;
  }
  if (body_sz == 32) {
    // load
    size_t prev_id = band_start[dash_n] + bi * body_sz * 2; // 0100-
    u64 vals = ((u64 *)imp)[prev_id / 64];

    u64 dashed_holed =
        (vals & b_msk[dash_pos]) | ((vals & ~b_msk[dash_pos]) >> bit);

    u64 dashed = _pext_u64(dashed_holed, b_msk[dash_pos]);

    // store
    ((u32 *)imp)[curr_id / 32] = dashed;
    return;
  }
  vec mask = _mm256_set1_epi64x(b_msk[dash_pos]);
  u64 i = 0;
  vec *prev_ptr = (vec *)(&((u64 *)imp)[prev_id / 64]);
  __m128i *curr_ptr = (__m128i *)&((u64 *)imp)[curr_id / 64];
  if (body_sz == 64) {
    // load
    vec vals = _mm256_loadu_si256(prev_ptr);

    vec part1 = _mm256_and_si256(vals, mask);
    vec part2 = _mm256_srli_epi64(_mm256_andnot_si256(mask, vals), bit);
    vec dashed_holed = _mm256_or_si256(part1, part2);

    __m128i lo128 = _mm256_castsi256_si128(dashed_holed);

    uint64_t x0 = _mm_cvtsi128_si64(lo128);
    u64 dashed0 = _pext_u64(x0, b_msk[dash_pos]);
    uint64_t x1 =
        _mm_cvtsi128_si64(_mm_shuffle_epi32(lo128, _MM_SHUFFLE(1, 0, 3, 2)));
    u64 dashed1 = _pext_u64(x1, b_msk[dash_pos]) << 32;
    u64 dashed01 = dashed0 | dashed1;

    // store
    ((u64 *)imp)[curr_id / 64] = dashed01;
    return;
  }

  if (body_sz == 128) {
    // load
    vec vals = _mm256_loadu_si256(prev_ptr++);

    vec part1 = _mm256_and_si256(vals, mask);
    vec part2 = _mm256_srli_epi64(_mm256_andnot_si256(mask, vals), bit);
    vec dashed_holed = _mm256_or_si256(part1, part2);

    uint64_t x0 = _mm256_extract_epi64(dashed_holed, 0);
    uint64_t x1 = _mm256_extract_epi64(dashed_holed, 1);
    uint64_t x2 = _mm256_extract_epi64(dashed_holed, 2);
    uint64_t x3 = _mm256_extract_epi64(dashed_holed, 3);

    u64 dashed0 = _pext_u64(x0, b_msk[dash_pos]);
    u64 dashed1 = _pext_u64(x1, b_msk[dash_pos]) << 32;
    u64 dashed2 = _pext_u64(x2, b_msk[dash_pos]);
    u64 dashed3 = _pext_u64(x3, b_msk[dash_pos]) << 32;

    u64 dashed01 = dashed0 | dashed1;
    u64 dashed23 = dashed2 | dashed3;

    __m128i dashed0123 = _mm_set_epi64x(dashed23, dashed01);

    // store
    size_t curr_id = band_start[dash_n + 1] + block * body_sz + i; // 01-0-
    _mm_storeu_si128(curr_ptr++, dashed0123);
    return;
  }

  for (; i < body_sz; i += 256) {
    // —— First chunk ——
    vec vals0 = _mm256_loadu_si256(prev_ptr++);
    vec part10 = _mm256_and_si256(vals0, mask);
    vec part20 = _mm256_srli_epi64(_mm256_andnot_si256(mask, vals0), bit);
    vec dashed_holed0 = _mm256_or_si256(part10, part20);

    uint64_t x0 = _mm256_extract_epi64(dashed_holed0, 0);
    uint64_t x1 = _mm256_extract_epi64(dashed_holed0, 1);
    uint64_t x2 = _mm256_extract_epi64(dashed_holed0, 2);
    uint64_t x3 = _mm256_extract_epi64(dashed_holed0, 3);

    u64 d0 = _pext_u64(x0, b_msk[dash_pos]);
    u64 d1 = _pext_u64(x1, b_msk[dash_pos]) << 32;
    u64 d2 = _pext_u64(x2, b_msk[dash_pos]);
    u64 d3 = _pext_u64(x3, b_msk[dash_pos]) << 32;

    u64 dash01 = d0 | d1;
    u64 dash23 = d2 | d3;
    __m128i out0 = _mm_set_epi64x(dash23, dash01);

    // —— Second chunk ——
    vec vals1 = _mm256_loadu_si256(prev_ptr++);
    vec part11 = _mm256_and_si256(vals1, mask);
    vec part21 = _mm256_srli_epi64(_mm256_andnot_si256(mask, vals1), bit);
    vec dashed_holed1 = _mm256_or_si256(part11, part21);

    uint64_t y0 = _mm256_extract_epi64(dashed_holed1, 0);
    uint64_t y1 = _mm256_extract_epi64(dashed_holed1, 1);
    uint64_t y2 = _mm256_extract_epi64(dashed_holed1, 2);
    uint64_t y3 = _mm256_extract_epi64(dashed_holed1, 3);

    u64 e0 = _pext_u64(y0, b_msk[dash_pos]);
    u64 e1 = _pext_u64(y1, b_msk[dash_pos]) << 32;
    u64 e2 = _pext_u64(y2, b_msk[dash_pos]);
    u64 e3 = _pext_u64(y3, b_msk[dash_pos]) << 32;

    u64 dash45 = e0 | e1;
    u64 dash67 = e2 | e3;
    __m128i out1 = _mm_set_epi64x(dash67, dash45);

    // —— Combined store for both chunks ——
    size_t base_idx = band_start[dash_n + 1] + block * body_sz + i;
    // store first 128-bit
    _mm_storeu_si128(curr_ptr++, out0);
    // store second 128-bit
    _mm_storeu_si128(curr_ptr++, out1);
  }
}

static inline void merge_bit1(u64 dash_n, u64 bi, u64 body_sz, u64 block,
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

static inline void merge_bit3(u64 dash_n, u64 bi, u64 body_sz, u64 block,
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

static inline void merge_bit_high(uint8_t *not_implicant, size_t n,
                                  size_t dashes, size_t dashed_bs, size_t i,
                                  size_t bi, size_t dashed_block) {
  size_t inner_offset = 1 << (i - dashes);
  size_t outer_offset = inner_offset * 2;
  // Loop through the bits before i
  for (int j = 0; j < 1 << (n - i - 1); j++) {
    // Loop through bits after i (inner body)
    for (int k = 0; k < 1 << (i - dashes - 8); k++) {
      // Calculating indices
      size_t dashed_index = band_start[dashes + 1] + dashed_block * dashed_bs +
                            j * inner_offset + k * 256;
      size_t zero_index =
          band_start[dashes] + bi * dashed_bs * 2 + k * 256 + j * outer_offset;
      size_t one_index = zero_index + inner_offset;

      // Getting dashed term
      __m256i zero =
          _mm256_loadu_si256((__m256i *)(not_implicant + zero_index / 8));
      __m256i one =
          _mm256_loadu_si256((__m256i *)(not_implicant + one_index / 8));
      __m256i dashed = _mm256_or_si256(zero, one);

      // Storing to not_implicant
      _mm256_storeu_si256((__m256i *)(not_implicant + dashed_index / 8),
                          dashed);
    }
  }
}

static inline void reduce_bit1(u64 dash_n, u64 bi, uint64_t body_sz, u64 block,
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

static inline void remove_bit_high(uint8_t *not_maximal, uint8_t *not_implicant,
                                   size_t n, size_t total_dashes,
                                   size_t dashed_bs, size_t bi, size_t i,
                                   size_t sub_block, size_t rhs_dashes) {
  size_t inner_offset = 1 << (i - rhs_dashes);
  size_t outer_offset = inner_offset * 2;
  // Loop through bits before i
  for (int j = 0; j < 1 << (n - i - total_dashes + rhs_dashes); j++) {
    // Loop through bits after i (inner body)
    for (int k = 0; k < 1 << (i - rhs_dashes - 8); k++) {
      // Calculating indices
      size_t dashed_index = band_start[total_dashes] + bi * dashed_bs +
                            k * 256 + j * inner_offset;
      size_t zero_index = band_start[total_dashes - 1] +
                          sub_block * dashed_bs * 2 + k * 256 +
                          j * outer_offset;
      size_t one_index = zero_index + inner_offset;

      // Getting dashed term
      __m256i dashed =
          _mm256_loadu_si256((__m256i *)(not_implicant + dashed_index / 8));
      __m256i zero =
          _mm256_loadu_si256((__m256i *)(not_maximal + zero_index / 8));
      __m256i one =
          _mm256_loadu_si256((__m256i *)(not_maximal + one_index / 8));

      // NOT into OR
      __m256i dashed_flipped = _mm256_xor_si256(dashed, ones.vec);
      __m256i zero_updated = _mm256_or_si256(dashed_flipped, zero);
      __m256i one_updated = _mm256_or_si256(dashed_flipped, one);

      // Storing to not_maximal
      _mm256_storeu_si256((__m256i *)(not_maximal + zero_index / 8),
                          zero_updated);
      _mm256_storeu_si256((__m256i *)(not_maximal + one_index / 8),
                          one_updated);
    }
  }
}

void solve(const size_t n, uint8_t *data, const bool verbose) {
  init_precomp_arrays(n);

  const size_t c = pow3(n);
  const size_t byte_count = (c + 8 - 1) / 8;

  TIMING_TRACK("start");
  MEMORY_START("not_implicant", c);
  uint8_t *not_implicant = (uint8_t *)calloc(byte_count, sizeof(uint8_t));
  // Set unpresent minterms to be *not* implicant
  for (size_t i = 0; i < (1 << n) / 8; i++) {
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
      size_t bit = 1ULL << bit_pow;
      size_t mask = bit - 1;
      for (size_t bi = 0; bi < inner_block_count; bi++) {
        MEMORY_MARKER("bi");
        size_t dashed_block = block_count(i, dashes + 1) + bi;
        if (bit_pow <= 2 && body_size >= 8) {
          merge_bit_low1(dashes, bi, body_size, dashed_block, not_implicant,
                         bit_pow);
          continue;
        }
        if (bit_pow >= 3 && bit_pow <= 6 && body_size > 4) {
          merge_bit3(dashes, bi, body_size, dashed_block, not_implicant,
                     bit_pow);
          continue;
        }
        if (bit_pow == 7 && body_size >= 128) {
          merge_bit_low7(dashes, bi, body_size, dashed_block, not_implicant,
                         bit_pow);
          continue;
        }
        if (bit_pow >= 8) {
          merge_bit_high(not_implicant, n, dashes, body_size, i, bi,
                         dashed_block);
          continue;
        }

        for (size_t internal = 0; internal < body_size; internal++) {
          size_t split_internal = (internal & mask) | ((internal & ~mask) << 1);

          // split_internal = offset of internal
          size_t dashed = band_start[dashes + 1] + dashed_block * body_size +
                          internal; // 01[-]0-
          size_t zero = band_start[dashes] + bi * body_size * 2 +
                        split_internal; // 01[0]0-
          size_t one = band_start[dashes] + bi * body_size * 2 +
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

  uint8_t *not_maximal = (uint8_t *)calloc(byte_count, sizeof(uint8_t));

  MEMORY_START("not_maximal", c);
  // Current dashes (band)
  for (size_t dashes = 1; dashes < n + 1; dashes++) {
    TIMING_TRACK("not_maximal");
    MEMORY_MARKER("dashes");
    size_t blocks = binom[n][dashes];
    size_t body_size = 1 << (n - dashes);

    // Going through blocks
    for (size_t bi = 0; bi < blocks; bi++) {
      MEMORY_MARKER("bi");
      size_t dash_pattern = inv_block_idx(n, dashes, bi);

      // Index of the lowest dash in the dash_pattern
      size_t removed_dash_index = next_dash(dash_pattern, 0);

      // Consider all options to remove the dash
      for (size_t i = 0; i < dashes; i++) {
        size_t sub_block =
            block_idx(n, dash_pattern ^ (1 << removed_dash_index));
        size_t bit = 1ULL << (removed_dash_index - i);
        size_t mask = bit - 1;

        if (removed_dash_index - i <= 4 && body_size > 4) {
          reduce_bit1(dashes, bi, body_size, sub_block, not_implicant,
                      not_maximal, removed_dash_index - i);
          removed_dash_index = next_dash(dash_pattern, removed_dash_index + 1);
          continue;
        }
        if (removed_dash_index - i >= 8) {
          remove_bit_high(not_maximal, not_implicant, n, dashes, body_size, bi,
                          removed_dash_index, sub_block, i);
          removed_dash_index = next_dash(dash_pattern, removed_dash_index + 1);
          continue;
        }

        for (size_t internal = 0; internal < body_size; internal++) {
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

  for (size_t i = 0; i < byte_count; i++) {
    data[i] = ~not_implicant[i] & ~not_maximal[i];
  }

  TIMING_TRACK("final done");
}
