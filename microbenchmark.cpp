#ifndef COST_H_

#include <stdbool.h>
#include <stdint.h>

typedef struct operations_s {
  uint64_t algo;
  uint64_t support;

  uint64_t A;
  uint64_t B;
  uint64_t C;
  uint64_t D;
} operations;

extern operations global_operations;

#ifdef COST_ANALYSIS
#define COST_ACTIVE true
#define ALGO_OP(c) global_operations.algo += (c)
#define SUPPORT_OP(c) global_operations.support += (c)
#define COST_OP_A(c) global_operations.A += (c)
#define COST_OP_B(c) global_operations.B += (c)
#define COST_OP_C(c) global_operations.C += (c)
#define COST_OP_D(c) global_operations.D += (c)
#else
#define COST_ACTIVE false
#define ALGO_OP(c)
#define SUPPORT_OP(c)
#define COST_OP_A(c)
#define COST_OP_B(c)
#define COST_OP_C(c)
#define COST_OP_D(c)
#endif

#endif // COST_H_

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
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
typedef uint32_t u32;
typedef __m256i vec;
typedef union {
  __m256i vec;
  u64 arr[4];
} vec_union_u64;

#define addr(arr, i) (((uint64_t *)((size_t)(arr) + ((i) / 8))))

const vec_union_u64 ones = {.arr = {-1ULL, -1ULL, -1ULL, -1ULL}};

int repetitions = 10;
const u64 b_msk[] = {
    0b0101010101010101010101010101010101010101010101010101010101010101ULL,
    0b0011001100110011001100110011001100110011001100110011001100110011ULL,
    0b0000111100001111000011110000111100001111000011110000111100001111ULL,
    0b0000000011111111000000001111111100000000111111110000000011111111ULL,
    0b0000000000000000111111111111111100000000000000001111111111111111ULL,
};

static size_t **binom;
static size_t *band_start;
static __m256i shuffle_masks[4];

// ========================== Auxiliary Functions ========================== //

operations global_operations = {.algo = 0, .support = 0};

static inline u64 min(u64 a, u64 b) { return (a < b) ? a : b; }

static inline bool get(uint8_t *arr, size_t i) {
  SUPPORT_OP(2);
  size_t id = i / 8;
  size_t offset = i % 8;
  return 1 & (arr[id] >> offset);
}

static inline void set(uint8_t *arr, size_t i, bool val) {
  SUPPORT_OP(5);
  size_t id = i / 8;
  size_t offset = i % 8;
  arr[id] &= ~(1 << offset);
  arr[id] |= val << offset;
}

// ========================= Band Helper Functions ========================= //

size_t count(const size_t n, const u64 dashes) {
  size_t c = 0;
  for (size_t i = 0; i < n; i++)
    c += (dashes >> i & 1);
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
  while (index < 32 && !is_dash(dashes, index))
    index += 1;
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
  band_start[1] = 1 << n;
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
  SUPPORT_OP(256);
  vec c = _mm256_srli_epi64(a, bit);
  return c;
}

struct SWARConsts {
  __m256i EVEN_MASK;
  __m256i PAIR_MASK;
  __m256i NIBBLE_MASK;
  __m256i BYTE_MASK;
  __m256i SHUF_MASK1;
  __m256i SHUF_MASK2;
  int PERM_IMM;
};

struct SWARConsts SWC __attribute__((aligned(32))) = {0};

void init_swar_consts() {
  SWC.EVEN_MASK = _mm256_set1_epi64x(0x5555555555555555ULL);
  SWC.PAIR_MASK = _mm256_set1_epi64x(0x3333333333333333ULL);
  SWC.NIBBLE_MASK = _mm256_set1_epi64x(0x0F0F0F0F0F0F0F0FULL);
  SWC.BYTE_MASK = _mm256_set1_epi64x(0x00FF00FF00FF00FFULL);

  // build the 256‑bit shuffle mask from an 128‑bit
  const __m128i shuf128 = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 0xFF, 0xFF,
                                        0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF);
  SWC.SHUF_MASK1 =
      _mm256_inserti128_si256(_mm256_castsi128_si256(shuf128), shuf128, 1);

  const __m128i shuf128_2 =
      _mm_setr_epi8(0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0, 2, 4, 6,
                    8, 10, 12, 14);
  SWC.SHUF_MASK2 =
      _mm256_inserti128_si256(_mm256_castsi128_si256(shuf128_2), shuf128_2, 1);

  // permute immediate to pick lanes {2,3}→{0,1}
  SWC.PERM_IMM = 0b11011000;
}

static inline __m256i extract2(__m256i x2_1, __m256i x2_2) {
  SUPPORT_OP(11 * 256);
  __m256i lo_byte1 = _mm256_and_si256(x2_1, SWC.BYTE_MASK);
  __m256i hi_byte1 =
      _mm256_srli_epi64(_mm256_andnot_si256(SWC.BYTE_MASK, x2_1), 4);
  __m256i lo_byte2 = _mm256_and_si256(x2_2, SWC.BYTE_MASK);
  __m256i hi_byte2 =
      _mm256_srli_epi64(_mm256_andnot_si256(SWC.BYTE_MASK, x2_2), 4);

  __m256i x3_1 = _mm256_or_si256(lo_byte1, hi_byte1);
  __m256i x3_2 = _mm256_or_si256(lo_byte2, hi_byte2);

  __m256i x4_1 = _mm256_shuffle_epi8(x3_1, SWC.SHUF_MASK1);
  __m256i x4_2 = _mm256_shuffle_epi8(x3_2, SWC.SHUF_MASK2);

  __m256i x5 = _mm256_or_si256(x4_1, x4_2);
  __m256i x6 = _mm256_permute4x64_epi64(x5, 0b11011000);
  return x6;
}

static inline __m256i extract1(__m256i x1_1, __m256i x1_2) {
  SUPPORT_OP(10 * 256);
  __m256i lo_nib1 = _mm256_and_si256(x1_1, SWC.NIBBLE_MASK);
  __m256i hi_nib1 =
      _mm256_srli_epi64(_mm256_andnot_si256(SWC.NIBBLE_MASK, x1_1), 2);
  __m256i lo_nib2 = _mm256_and_si256(x1_2, SWC.NIBBLE_MASK);
  __m256i hi_nib2 =
      _mm256_srli_epi64(_mm256_andnot_si256(SWC.NIBBLE_MASK, x1_2), 2);

  __m256i x2_1 = _mm256_or_si256(lo_nib1, hi_nib1);
  __m256i x2_2 = _mm256_or_si256(lo_nib2, hi_nib2);
  return extract2(x2_1, x2_2);
}

static inline __m256i extract0(__m256i v1, __m256i v2) {
  SUPPORT_OP(10 * 256);
  __m256i x0_1 = _mm256_and_si256(v1, SWC.EVEN_MASK);
  __m256i x0_2 = _mm256_and_si256(v2, SWC.EVEN_MASK);

  __m256i lo_pair1 = _mm256_and_si256(x0_1, SWC.PAIR_MASK);
  __m256i hi_pair1 =
      _mm256_srli_epi64(_mm256_andnot_si256(SWC.PAIR_MASK, x0_1), 1);
  __m256i lo_pair2 = _mm256_and_si256(x0_2, SWC.PAIR_MASK);
  __m256i hi_pair2 =
      _mm256_srli_epi64(_mm256_andnot_si256(SWC.PAIR_MASK, x0_2), 1);

  __m256i x1_1 = _mm256_or_si256(lo_pair1, hi_pair1);
  __m256i x1_2 = _mm256_or_si256(lo_pair2, hi_pair2);
  return extract1(x1_1, x1_2);
}

static inline void merge_bit_low0(u64 dash_n, u64 bi, u64 body_sz, u64 block,
                                  u8 *imp, size_t dash_pos) {
  u64 bit = 1L << dash_pos;
  size_t prev_id = band_start[dash_n] + bi * body_sz * 2;    // 0100-
  size_t curr_id = band_start[dash_n + 1] + block * body_sz; // 01-0-
  if (body_sz == 8) {
    SUPPORT_OP(6);
    ALGO_OP(8);

    u16 vals = ((u16 *)imp)[prev_id / 16];
    u64 dashed_holed =
        (vals & b_msk[dash_pos]) & ((vals & ~b_msk[dash_pos]) >> bit);

    u64 dashed = _pext_u64(dashed_holed, b_msk[dash_pos]);
    imp[curr_id / 8] = ((u8)dashed);
    return;
  }
  if (body_sz == 16) {
    SUPPORT_OP(6);
    ALGO_OP(16);
    u32 vals = ((u32 *)imp)[prev_id / 32];
    u64 dashed_holed =
        (vals & b_msk[dash_pos]) & ((vals & ~b_msk[dash_pos]) >> bit);
    u64 dashed = _pext_u64(dashed_holed, b_msk[dash_pos]);
    ((u16 *)imp)[curr_id / 16] = ((u16)dashed);
    return;
  }
  if (body_sz == 32) {
    SUPPORT_OP(6);
    ALGO_OP(32);
    size_t prev_id = band_start[dash_n] + bi * body_sz * 2; // 0100-
    u64 vals = ((u64 *)imp)[prev_id / 64];
    u64 dashed_holed =
        (vals & b_msk[dash_pos]) & ((vals & ~b_msk[dash_pos]) >> bit);
    u64 dashed = _pext_u64(dashed_holed, b_msk[dash_pos]);
    ((u32 *)imp)[curr_id / 32] = dashed;
    return;
  }
  vec mask = _mm256_set1_epi64x(b_msk[dash_pos]);
  u64 i = 0;
  vec *prev_ptr = (vec *)(&((u64 *)imp)[prev_id / 64]);
  __m128i *curr_ptr = (__m128i *)&((u64 *)imp)[curr_id / 64];
  if (body_sz == 64) {
    SUPPORT_OP(9);
    ALGO_OP(64);
    vec vals = _mm256_loadu_si256(prev_ptr);

    vec part1 = _mm256_and_si256(vals, mask);
    vec part2 = _mm256_srli_epi64(_mm256_andnot_si256(mask, vals), bit);
    vec dashed_holed = _mm256_and_si256(part1, part2);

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
    SUPPORT_OP(10);
    ALGO_OP(128);
    vec vals = _mm256_loadu_si256(prev_ptr++);

    vec part1 = _mm256_and_si256(vals, mask);
    vec part2 = _mm256_srli_epi64(_mm256_andnot_si256(mask, vals), bit);
    vec dashed_holed = _mm256_and_si256(part1, part2);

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
  }

  for (; i < body_sz; i += 256) {
    ALGO_OP(256);
    SUPPORT_OP(10 * 256);
    // —— First chunk ——
    vec vals0 = _mm256_loadu_si256(prev_ptr++);
    vec part10 = _mm256_and_si256(vals0, mask);
    vec part20 = _mm256_srli_epi64(_mm256_andnot_si256(mask, vals0), bit);
    vec dashed_holed0 = _mm256_and_si256(part10, part20);

    // —— Second chunk ——
    vec vals1 = _mm256_loadu_si256(prev_ptr++);
    vec part11 = _mm256_and_si256(vals1, mask);
    vec part21 = _mm256_srli_epi64(_mm256_andnot_si256(mask, vals1), bit);
    vec dashed_holed1 = _mm256_and_si256(part11, part21);

    // extract even bits from both chunks
    __m256i out = extract0(dashed_holed0, dashed_holed1);

    // —— Combined store for both chunks ——
    size_t base_idx = band_start[dash_n + 1] + block * body_sz + i;
    // store first 128-bit
    _mm256_storeu_si256((__m256i *)curr_ptr, out);
    curr_ptr += 2;
  }
}

static inline void merge_bit_low1(u64 dash_n, u64 bi, u64 body_sz, u64 block,
                                  u8 *imp, size_t dash_pos) {
  u64 bit = 1L << dash_pos;
  size_t prev_id = band_start[dash_n] + bi * body_sz * 2;    // 0100-
  size_t curr_id = band_start[dash_n + 1] + block * body_sz; // 01-0-
  if (body_sz == 8) {
    SUPPORT_OP(6);
    ALGO_OP(8);
    u16 vals = ((u16 *)imp)[prev_id / 16];

    u64 dashed_holed =
        (vals & b_msk[dash_pos]) & ((vals & ~b_msk[dash_pos]) >> bit);

    u64 dashed = _pext_u64(dashed_holed, b_msk[dash_pos]);

    // store
    imp[curr_id / 8] = ((u8)dashed);
    return;
  }
  if (body_sz == 16) {
    SUPPORT_OP(6);
    ALGO_OP(16);
    u32 vals = ((u32 *)imp)[prev_id / 32];

    u64 dashed_holed =
        (vals & b_msk[dash_pos]) & ((vals & ~b_msk[dash_pos]) >> bit);

    u64 dashed = _pext_u64(dashed_holed, b_msk[dash_pos]);

    // store
    ((u16 *)imp)[curr_id / 16] = ((u16)dashed);
    return;
  }
  if (body_sz == 32) {
    SUPPORT_OP(6);
    ALGO_OP(32);
    size_t prev_id = band_start[dash_n] + bi * body_sz * 2; // 0100-
    u64 vals = ((u64 *)imp)[prev_id / 64];

    u64 dashed_holed =
        (vals & b_msk[dash_pos]) & ((vals & ~b_msk[dash_pos]) >> bit);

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
    SUPPORT_OP(9);
    ALGO_OP(64);
    vec vals = _mm256_loadu_si256(prev_ptr);

    vec part1 = _mm256_and_si256(vals, mask);
    vec part2 = _mm256_srli_epi64(_mm256_andnot_si256(mask, vals), bit);
    vec dashed_holed = _mm256_and_si256(part1, part2);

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
    SUPPORT_OP(10);
    ALGO_OP(128);
    vec vals = _mm256_loadu_si256(prev_ptr++);

    vec part1 = _mm256_and_si256(vals, mask);
    vec part2 = _mm256_srli_epi64(_mm256_andnot_si256(mask, vals), bit);
    vec dashed_holed = _mm256_and_si256(part1, part2);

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
  }

  for (; i < body_sz; i += 256) {
    ALGO_OP(256);
    SUPPORT_OP(10 * 256);
    // —— First chunk ——
    vec vals0 = _mm256_loadu_si256(prev_ptr++);
    vec part10 = _mm256_and_si256(vals0, mask);
    vec part20 = _mm256_srli_epi64(_mm256_andnot_si256(mask, vals0), bit);
    vec dashed_holed0 = _mm256_and_si256(part10, part20);

    // —— Second chunk ——
    vec vals1 = _mm256_loadu_si256(prev_ptr++);
    vec part11 = _mm256_and_si256(vals1, mask);
    vec part21 = _mm256_srli_epi64(_mm256_andnot_si256(mask, vals1), bit);
    vec dashed_holed1 = _mm256_and_si256(part11, part21);

    // extract even bits from both chunks
    __m256i out = extract1(dashed_holed0, dashed_holed1);

    // —— Combined store for both chunks ——
    size_t base_idx = band_start[dash_n + 1] + block * body_sz + i;
    // store first 128-bit
    _mm256_storeu_si256((__m256i *)curr_ptr, out);
    curr_ptr += 2;
  }
}

static inline void merge_bit_low2(u64 dash_n, u64 bi, u64 body_sz, u64 block,
                                  u8 *imp, size_t dash_pos) {
  u64 bit = 1L << dash_pos;
  size_t prev_id = band_start[dash_n] + bi * body_sz * 2;    // 0100-
  size_t curr_id = band_start[dash_n + 1] + block * body_sz; // 01-0-
  if (body_sz == 8) {
    SUPPORT_OP(6);
    ALGO_OP(8);

    u16 vals = ((u16 *)imp)[prev_id / 16];

    u64 dashed_holed =
        (vals & b_msk[dash_pos]) & ((vals & ~b_msk[dash_pos]) >> bit);

    u64 dashed = _pext_u64(dashed_holed, b_msk[dash_pos]);

    // store
    imp[curr_id / 8] = ((u8)dashed);
    return;
  }
  if (body_sz == 16) {
    SUPPORT_OP(6);
    ALGO_OP(16);
    u32 vals = ((u32 *)imp)[prev_id / 32];

    u64 dashed_holed =
        (vals & b_msk[dash_pos]) & ((vals & ~b_msk[dash_pos]) >> bit);

    u64 dashed = _pext_u64(dashed_holed, b_msk[dash_pos]);

    // store
    ((u16 *)imp)[curr_id / 16] = ((u16)dashed);
    return;
  }
  if (body_sz == 32) {
    SUPPORT_OP(6);
    ALGO_OP(32);
    size_t prev_id = band_start[dash_n] + bi * body_sz * 2; // 0100-
    u64 vals = ((u64 *)imp)[prev_id / 64];

    u64 dashed_holed =
        (vals & b_msk[dash_pos]) & ((vals & ~b_msk[dash_pos]) >> bit);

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
    SUPPORT_OP(9);
    ALGO_OP(64);
    vec vals = _mm256_loadu_si256(prev_ptr);

    vec part1 = _mm256_and_si256(vals, mask);
    vec part2 = _mm256_srli_epi64(_mm256_andnot_si256(mask, vals), bit);
    vec dashed_holed = _mm256_and_si256(part1, part2);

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
    SUPPORT_OP(10);
    ALGO_OP(128);
    vec vals = _mm256_loadu_si256(prev_ptr++);

    vec part1 = _mm256_and_si256(vals, mask);
    vec part2 = _mm256_srli_epi64(_mm256_andnot_si256(mask, vals), bit);
    vec dashed_holed = _mm256_and_si256(part1, part2);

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
  }

  for (; i < body_sz; i += 256) {
    ALGO_OP(256);
    SUPPORT_OP(10 * 256);
    // —— First chunk ——
    vec vals0 = _mm256_loadu_si256(prev_ptr++);
    vec part10 = _mm256_and_si256(vals0, mask);
    vec part20 = _mm256_srli_epi64(_mm256_andnot_si256(mask, vals0), bit);
    vec dashed_holed0 = _mm256_and_si256(part10, part20);

    // —— Second chunk ——
    vec vals1 = _mm256_loadu_si256(prev_ptr++);
    vec part11 = _mm256_and_si256(vals1, mask);
    vec part21 = _mm256_srli_epi64(_mm256_andnot_si256(mask, vals1), bit);
    vec dashed_holed1 = _mm256_and_si256(part11, part21);

    // extract even bits from both chunks
    __m256i out = extract2(dashed_holed0, dashed_holed1);

    // —— Combined store for both chunks ——
    size_t base_idx = band_start[dash_n + 1] + block * body_sz + i;
    // store first 128-bit
    _mm256_storeu_si256((__m256i *)curr_ptr, out);
    curr_ptr += 2;
  }
}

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

static inline void merge_bit_low3(u64 dash_n, u64 bi, u64 body_sz, u64 block,
                                  u8 *imp, size_t bit_pow) {
  vec rshift = _mm256_loadu_si256((vec *)&shift_right[bit_pow - 3][0]);
  vec lshift = _mm256_loadu_si256((vec *)&shift_left[bit_pow - 3][0]);
  vec mask = _mm256_loadu_si256((vec *)&mask_bytes[bit_pow - 3][0]);
  vec control = _mm256_loadu_si256((vec *)&control_bytes[bit_pow - 3][0]);
  if (body_sz < 256) {
    ALGO_OP(body_sz);
    SUPPORT_OP(11);
    // load
    u64 prev_id = band_start[dash_n] + bi * body_sz * 2; // 0100-
    vec v1 = _mm256_lddqu_si256((vec *)addr(imp, prev_id));
    vec v2 = _mm256_lddqu_si256((vec *)addr(imp, prev_id + 256));

    // compute
    vec v3 = _mm256_shuffle_epi8(v1, rshift);
    vec v4 = _mm256_shuffle_epi8(v2, lshift);

    vec v5 = _mm256_and_si256(v1, v3);
    vec v6 = _mm256_and_si256(v2, v4);

    vec v7 = _mm256_andnot_si256(mask, v5);
    vec v8 = _mm256_and_si256(mask, v6);

    vec v9 = _mm256_or_si256(v7, v8);

    vec v10 = _mm256_shuffle_epi8(v9, control);
    vec v11 = _mm256_permute4x64_epi64(v10, 0b11011000);
    vec store_mask = mask256(body_sz);
    vec v12 = _mm256_and_si256(store_mask, v11);

    // store
    u64 curr_id = band_start[dash_n + 1] + block * body_sz; // 01-0-
    vec v13 = _mm256_lddqu_si256((vec *)addr(imp, curr_id));
    vec v14 = _mm256_andnot_si256(store_mask, v13);
    vec v15 = _mm256_or_si256(v14, v12);
    _mm256_storeu_si256((vec *)addr(imp, curr_id), v15);
    return;
  }

#pragma GCC unroll 4
  for (u64 internal = 0; internal < body_sz; internal += 256) {
    ALGO_OP(256);
    SUPPORT_OP(8 * 256);
    // load
    u64 prev_id = band_start[dash_n] + bi * body_sz * 2 + 2 * internal; // 0100-
    vec v1 = _mm256_lddqu_si256((vec *)addr(imp, prev_id));
    vec v2 = _mm256_lddqu_si256((vec *)addr(imp, prev_id + 256));

    // compute
    vec v3 = _mm256_shuffle_epi8(v1, rshift);
    vec v4 = _mm256_shuffle_epi8(v2, lshift);

    vec v5 = _mm256_and_si256(v1, v3);
    vec v6 = _mm256_and_si256(v2, v4);

    vec v7 = _mm256_andnot_si256(mask, v5);
    vec v8 = _mm256_and_si256(mask, v6);

    vec v9 = _mm256_or_si256(v7, v8);

    vec v10 = _mm256_shuffle_epi8(v9, control);
    vec v11 = _mm256_permute4x64_epi64(v10, 0b11011000);

    // store
    u64 curr_id = band_start[dash_n + 1] + block * body_sz + internal; // 01-0-
    _mm256_storeu_si256((vec *)addr(imp, curr_id), v11);
  }
}

static inline void merge_bit_low7(u64 dash_n, u64 bi, u64 body_sz, u64 block,
                                  u8 *imp, size_t bit_pow) {
  static const u64 mask_arr[4]
      __attribute__((aligned(32))) = {UINT64_MAX, UINT64_MAX, 0, 0};
  if (body_sz == 128) {
    ALGO_OP(128);
    SUPPORT_OP(2);
    // load
    u64 prev_id = band_start[dash_n] + bi * body_sz * 2; // 0100-
    vec v1 = _mm256_lddqu_si256((vec *)addr(imp, prev_id));

    // compute
    vec v3 = _mm256_permute2x128_si256(v1, v1, 0x11); // executes on P01
    vec v5 = _mm256_and_si256(v1, v3);

    // store
    u64 curr_id = band_start[dash_n + 1] + block * body_sz; // 01-0-
    __m128i lower128 = _mm256_castsi256_si128(v5);
    _mm_storeu_si128((__m128i *)addr(imp, curr_id), lower128);
    return;
  }
  vec mask = _mm256_loadu_si256((vec *)mask_arr);
#pragma GCC unroll 4
  for (u64 internal = 0; internal < body_sz; internal += 256) {
    ALGO_OP(256);
    SUPPORT_OP(5 * 256);
    // load
    u64 prev_id = band_start[dash_n] + bi * body_sz * 2 + 2 * internal; // 0100-
    vec v1 = _mm256_lddqu_si256((vec *)addr(imp, prev_id));
    vec v2 = _mm256_lddqu_si256((vec *)addr(imp, prev_id + 256));

    // compute
    vec v3 = _mm256_permute2x128_si256(v1, v1, 0x11);
    vec v4 = _mm256_permute2x128_si256(v2, v2, 0x00);

    vec v5 = _mm256_and_si256(v1, v3);
    vec v6 = _mm256_and_si256(v2, v4);

    vec v7 = _mm256_and_si256(mask, v5);
    vec v8 = _mm256_andnot_si256(mask, v6);

    vec v9 = _mm256_or_si256(v7, v8);
    u64 curr_id = band_start[dash_n + 1] + block * body_sz + internal; // 01-0-
    _mm256_storeu_si256((vec *)addr(imp, curr_id), v9);
  }
}

static inline void merge_bit_high(u64 dash_n, u64 bi, u64 body_sz, u64 block,
                                  u8 *imp, size_t bit_pow) {
  size_t inner_size = 1 << bit_pow;
  size_t outer_size = inner_size << 1;
  // Loop through the bits before i
  for (int j = 0; j < body_sz >> bit_pow; j++) {
    // Loop through bits after i (inner body)
    for (int k = 0; k < inner_size; k += 256) {
      ALGO_OP(256);
      SUPPORT_OP(256);
      // Calculating indices
      size_t dashed_index =
          band_start[dash_n + 1] + block * body_sz + j * inner_size + k;
      size_t zero_index =
          band_start[dash_n] + bi * body_sz * 2 + j * outer_size + k;
      size_t one_index = zero_index + inner_size;

      // Getting dashed term
      __m256i zero = _mm256_loadu_si256((__m256i *)(imp + zero_index / 8));
      __m256i one = _mm256_loadu_si256((__m256i *)(imp + one_index / 8));
      __m256i dashed = _mm256_and_si256(zero, one);

      // Storing to implicant
      _mm256_storeu_si256((__m256i *)(imp + dashed_index / 8), dashed);
    }
  }
}

static inline void merge_bit_base(u64 dash_n, u64 bi, u64 body_sz, u64 block,
                                  u8 *imp, size_t bit_pow) {
  size_t bit = 1ULL << bit_pow;
  size_t mask = bit - 1;

  for (size_t internal = 0; internal < body_sz; internal++) {
    SUPPORT_OP(6);
    size_t split_internal = (internal & mask) | ((internal & ~mask) << 1);

    // split_internal = offset of internal
    size_t dashed =
        band_start[dash_n + 1] + block * body_sz + internal; // 01[-]0-
    size_t zero =
        band_start[dash_n] + bi * body_sz * 2 + split_internal; // 01[0]0-
    size_t one =
        band_start[dash_n] + bi * body_sz * 2 + split_internal + bit; // 01[1]0-

    ALGO_OP(1);
    set(imp, dashed, get(imp, one) && get(imp, zero));
  }
}

static inline u8 merge_bit_opt(u64 dash_n, u64 bi, u64 body_sz, u64 block,
                               u8 *impl_opt, size_t dash_pos) {
  u8 opt_id = 0;
  if (dash_pos == 0 && body_sz >= 16) {
    opt_id = 1;
    merge_bit_low0(0, 0, body_sz, 0, impl_opt, dash_pos);
  } else if (dash_pos == 1 && body_sz > 4) {
    opt_id = 2;
    merge_bit_low1(0, 0, body_sz, 0, impl_opt, dash_pos);
  } else if (dash_pos == 2 && body_sz > 4) {
    opt_id = 3;
    merge_bit_low2(0, 0, body_sz, 0, impl_opt, dash_pos);
  } else if (dash_pos >= 3 && dash_pos <= 6 && body_sz > 4) {
    opt_id = 4;
    merge_bit_low3(0, 0, body_sz, 0, impl_opt, dash_pos);
  } else if (dash_pos == 7) {
    opt_id = 5;
    merge_bit_low7(0, 0, body_sz, 0, impl_opt, dash_pos);
  } else if (dash_pos >= 8) {
    opt_id = 6;
    merge_bit_high(0, 0, body_sz, 0, impl_opt, dash_pos);
  } else {
    opt_id = 7;
  }
  return opt_id;
}

// ========================= Not Maximal Functions ========================= //
static inline __m256i remove_bit_u256_local(__m256i imp) {
  __m256i is_maximal = imp;

  __m256i masks[3] = {
      _mm256_set1_epi8(0b01010101),
      _mm256_set1_epi8(0b00110011),
      _mm256_set1_epi8(0b00001111),
  };

  for (int b = 0; b < 3; b++) {
    ALGO_OP(256);
    int shift = 1 << b;
    is_maximal = _mm256_andnot_si256(
        _mm256_slli_epi64(_mm256_and_si256(imp, masks[b]), shift), is_maximal);
    is_maximal = _mm256_andnot_si256(
        _mm256_and_si256(_mm256_srli_epi64(imp, shift), masks[b]), is_maximal);
  }

  // In 128 word flips.
  for (int b = 3; b < 7; b++) {
    ALGO_OP(256);
    is_maximal = _mm256_andnot_si256(
        _mm256_shuffle_epi8(imp, shuffle_masks[b - 3]), is_maximal);
  }

  // Shuffle 128 bit word.
  ALGO_OP(256);
  is_maximal = _mm256_andnot_si256(_mm256_permute2x128_si256(imp, imp, 0x01),
                                   is_maximal);
  return is_maximal;
}

// At some point the overhead of recursion becomes bigger than the gains we get
// from locality (smallest cache sizes).
const int cutoff = 8;

// Operates on single blocks, bits is just the upper part 0 => full block.
// maximal and implicant on on the current block.
static inline void rec_remove_vec(u8 *maximal, u8 *implicant, int bits,
                                  size_t offset) {
  if (bits <= cutoff) {
    for (size_t i = 0; i < (1UL << bits); i++) {
      size_t actual_index = (offset + i) << 5;

      __m256i imp = _mm256_loadu_si256((__m256i *)&implicant[actual_index]);
      __m256i is_maximal = remove_bit_u256_local(imp);

      for (int b = 0; b < bits; b++) {
        ALGO_OP(256);
        size_t other_actual_index = ((offset + i) ^ (1 << b)) << 5;
        __m256i other_impl =
            _mm256_loadu_si256((__m256i *)&implicant[other_actual_index]);

        is_maximal = _mm256_andnot_si256(other_impl, is_maximal);
      }

      _mm256_storeu_si256((__m256i *)&maximal[actual_index], is_maximal);
    }
    return;
  }

  rec_remove_vec(maximal, implicant, bits - 1, offset);
  rec_remove_vec(maximal, implicant, bits - 1, offset ^ (1 << (bits - 1)));

  size_t other_offset = offset ^ (1 << (bits - 1));
  for (size_t i = 0; i < 1UL << (bits - 1); i++) {
    ALGO_OP(256);
    size_t actual_index = (offset + i) << 5;
    size_t other_index = (other_offset + i) << 5;

    __m256i other_impl = _mm256_loadu_si256((__m256i *)&implicant[other_index]);
    __m256i is_maximal = _mm256_loadu_si256((__m256i *)&maximal[actual_index]);

    is_maximal = _mm256_andnot_si256(other_impl, is_maximal);
    _mm256_storeu_si256((__m256i *)&maximal[actual_index], is_maximal);
  }

  // Also resolve in other direction.
  for (size_t i = 0; i < 1UL << (bits - 1); i++) {
    ALGO_OP(256);
    size_t actual_index = (other_offset + i) << 5;
    size_t other_index = (offset + i) << 5;

    __m256i other_impl = _mm256_loadu_si256((__m256i *)&implicant[other_index]);
    __m256i is_maximal = _mm256_loadu_si256((__m256i *)&maximal[actual_index]);

    is_maximal = _mm256_andnot_si256(other_impl, is_maximal);
    _mm256_storeu_si256((__m256i *)&maximal[actual_index], is_maximal);
  }
}

// Assumes that bits >= 8.
static inline void remove_bit_u256_blocked(u8 *maximal, u8 *implicant, int bits,
                                           size_t *index, size_t band_size,
                                           size_t dashes) {
  for (; *index < band_size; *index += 1 << bits) {
    size_t actual_index = (band_start[dashes] + *index) / 8;
    rec_remove_vec(&maximal[actual_index], &implicant[actual_index], bits - 8,
                   0);
  }
}

static inline void remove_bit_u256(u8 *maximal, u8 *implicant, int bits,
                                   size_t *index, size_t band_size,
                                   size_t dashes) {
  for (; *index < band_size - 255; *index += 256) {
    size_t actual_index = (band_start[dashes] + *index) / 8;
    __m256i imp = _mm256_loadu_si256((__m256i *)&implicant[actual_index]);

    __m256i is_maximal = imp;

    __m256i masks[3] = {
        _mm256_set1_epi8(0b01010101),
        _mm256_set1_epi8(0b00110011),
        _mm256_set1_epi8(0b00001111),
    };

    for (int b = 0; b < 3; b++) {
      int shift = 1 << b;
      ALGO_OP(256);
      is_maximal = _mm256_andnot_si256(
          _mm256_slli_epi64(_mm256_and_si256(imp, masks[b]), shift),
          is_maximal);
      is_maximal = _mm256_andnot_si256(
          _mm256_and_si256(_mm256_srli_epi64(imp, shift), masks[b]),
          is_maximal);
    }

    // In 128 word flips.
    for (int b = 3; b < 7; b++) {
      ALGO_OP(256);
      is_maximal = _mm256_andnot_si256(
          _mm256_shuffle_epi8(imp, shuffle_masks[b - 3]), is_maximal);
    }

    // Shuffle 128 bit word.
    ALGO_OP(256);
    is_maximal = _mm256_andnot_si256(_mm256_permute2x128_si256(imp, imp, 0x01),
                                     is_maximal);

    for (int b = 8; b < bits; b++) {
      ALGO_OP(256);
      size_t other_actual_index =
          (band_start[dashes] + (*index ^ (1 << b))) / 8;
      __m256i other_impl =
          _mm256_loadu_si256((__m256i *)&implicant[other_actual_index]);

      is_maximal = _mm256_andnot_si256(other_impl, is_maximal);
    }

    _mm256_storeu_si256((__m256i *)&maximal[actual_index], is_maximal);
  }
}

static inline void remove_bit_u64(u8 *maximal, u8 *implicant, int bits,
                                  size_t *index, size_t band_size,
                                  size_t dashes) {
  for (; *index < band_size - 63; *index += 64) {
    size_t actual_index = (band_start[dashes] + *index) / 8;
    uint64_t imp = *((uint64_t *)&implicant[actual_index]);

    uint64_t is_maximal = imp;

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
      is_maximal &= ~((imp & masks[b]) << (1ULL << b));
      is_maximal &= ~((imp >> (1ULL << b)) & masks[b]);
    }

    for (int b = 6; b < bits; b++) {
      ALGO_OP(64);
      size_t other_actual_index =
          (band_start[dashes] + (*index ^ (1 << b))) / 8;
      is_maximal &= ~(*(uint64_t *)&implicant[other_actual_index]);
    }

    *((uint64_t *)&maximal[actual_index]) = is_maximal;
  }
}

static inline void remove_bit_u8(u8 *maximal, u8 *implicant, int bits,
                                 size_t *index, size_t band_size,
                                 size_t dashes) {
  for (; *index < band_size - 7; *index += 8) {
    size_t actual_index = (band_start[dashes] + *index) / 8;
    uint8_t imp = implicant[actual_index];

    uint8_t is_maximal = imp;

    uint8_t masks[3] = {
        0b01010101,
        0b00110011,
        0b00001111,
    };

    for (int b = 0; b < 3; b++) {
      ALGO_OP(8);
      is_maximal &= ~((imp & masks[b]) << (1 << b));
      is_maximal &= ~((imp >> (1 << b)) & masks[b]);
    }

    for (int b = 3; b < bits; b++) {
      ALGO_OP(8);
      size_t other_actual_index =
          (band_start[dashes] + (*index ^ (1 << b))) / 8;
      is_maximal &= ~implicant[other_actual_index];
    }

    maximal[actual_index] = is_maximal;
  }
}

static inline void remove_bit_base(u8 *maximal, u8 *implicant, int bits,
                                   size_t *index, size_t band_size,
                                   size_t dashes) {
  for (; *index < band_size; *index += 1) {
    bool is_maximal = get(implicant, band_start[dashes] + *index);
    for (int b = 0; b < bits; b++) {
      ALGO_OP(1);
      is_maximal &= !get(implicant, band_start[dashes] + (*index ^ (1 << b)));
    }

    set(maximal, band_start[dashes] + *index, is_maximal);
  }
}

// This is the dash position in the block.
void time_impl(size_t n, u8 *impl_base, u8 *impl_opt, size_t dash_pos) {
  if (dash_pos >= n) {
    cout << "dash_pos < n" << endl;
    return;
  }
  const size_t body_sz = 1 << (n - 1);

  double cpu_ghz = 3.493474; // CPU frequency in Hz
  const char *optimization[8] = {
      "Base",           "merge_bit_low0", "merge_bit_low1", "merge_bit_low2",
      "merge_bit_low3", "merge_bit_low7", "merge_bit_high", "merge_bit_base"};
  u8 opt_id = 0;

  // Warm up CPU.
  for (int i = 0; i < repetitions; i++) {
    merge_bit_opt(0, 0, body_sz, 0, impl_opt, dash_pos);
  }

  merge_bit_base(0, 0, body_sz, 0, impl_base, dash_pos);
  global_operations.algo = 0;
  global_operations.support = 0;
  const auto time_start_base = std::chrono::high_resolution_clock::now();
  for (int i = 0; i < repetitions; i++) {
    merge_bit_base(0, 0, body_sz, 0, impl_base, dash_pos);
  }
  const auto time_end_base = std::chrono::high_resolution_clock::now();
  auto duration_ns1 = std::chrono::duration_cast<std::chrono::nanoseconds>(
                          time_end_base - time_start_base)
                          .count();
  uint64_t cycles_base = static_cast<uint64_t>(duration_ns1 * cpu_ghz);
  auto base_operations = global_operations;

  opt_id = merge_bit_opt(0, 0, body_sz, 0, impl_opt, dash_pos);
  global_operations.algo = 0;
  global_operations.support = 0;
  const auto time_start_opt = std::chrono::high_resolution_clock::now();
  for (int i = 0; i < repetitions; i++) {
    opt_id = merge_bit_opt(0, 0, body_sz, 0, impl_opt, dash_pos);
  }
  const auto time_end_opt = std::chrono::high_resolution_clock::now();
  auto opt_operations = global_operations;
  auto duration_ns2 = std::chrono::duration_cast<std::chrono::nanoseconds>(
                          time_end_opt - time_start_opt)
                          .count();
  uint64_t cycles_opt = static_cast<uint64_t>(duration_ns2 * cpu_ghz);

  auto time_base = time_end_base - time_start_base;
  auto time_opt = time_end_opt - time_start_opt;
  cout << "======== Implicant Step [dash position " << dash_pos
       << "] ========" << endl;
  cout << "Base: " << time_base / repetitions << endl;
  cout << "Opt(" << optimization[opt_id] << "): " << time_opt / repetitions
       << endl;
  cout << "Cycles base: " << cycles_base << endl;
  cout << "Operations base: " << base_operations.algo << endl;
  cout << "Cycles opt: " << cycles_opt << endl;
  cout << "Operations opt: " << opt_operations.algo << endl;
  cout << "Speedup: " << time_base / time_opt << endl;
}

void time_max(size_t n, u8 *impl_base, u8 *impl_opt, u8 *max_base, u8 *max_opt,
              size_t dash_pos) {
  const size_t body_sz = 1 << n;

  if ((dash_pos != 8 && dash_pos != 6 && dash_pos != 3 && dash_pos != 16) ||
      n < dash_pos) {
    cout << "dash_pos represents the optimization choice. Please choose "
            "between: 3 (u8), 6 (u64), & 8 (u256), dash_pos <= n"
         << endl;
    return;
  }

  size_t index = 0;
  double cpu_ghz = 3.493474; // CPU frequency in Hz

  // Warm up
  for (int i = 0; i < repetitions; i++) {
    size_t index = 0;
    remove_bit_base(max_opt, impl_opt, n, &index, body_sz, 0);
  }

  // load the cache
  remove_bit_base(max_base, impl_base, n, &index, body_sz, 0);
  global_operations.algo = 0;
  global_operations.support = 0;
  const auto time_start_base = std::chrono::high_resolution_clock::now();
  for (int i = 0; i < repetitions; i++) {
    size_t index = 0;
    remove_bit_base(max_base, impl_base, n, &index, body_sz, 0);
  }
  const auto time_end_base = std::chrono::high_resolution_clock::now();
  auto duration_ns1 = std::chrono::duration_cast<std::chrono::nanoseconds>(
                          time_end_base - time_start_base)
                          .count();
  uint64_t cycles_base = static_cast<uint64_t>(duration_ns1 * cpu_ghz);
  auto base_operations = global_operations;

  // load the cache
  index = 0;
  remove_bit_u256_blocked(max_opt, impl_opt, n, &index, body_sz, 0);
  global_operations.algo = 0;
  global_operations.support = 0;
  const char *optimization = "none";
  const auto time_start_opt = std::chrono::high_resolution_clock::now();
  for (int i = 0; i < repetitions; i++) {
    size_t index = 0;
    // Going through blocks
    if (band_start[0] % 256 == 0 && n >= 16 && dash_pos == 16) {
      optimization = "u256-blocked";
      remove_bit_u256_blocked(max_opt, impl_opt, n, &index, body_sz, 0);
    }

    if (band_start[0] % 256 == 0 && n >= 8 && dash_pos == 8) {
      optimization = "u256";
      remove_bit_u256(max_opt, impl_opt, n, &index, body_sz, 0);
    }

    if (band_start[0] % 64 == 0 && n >= 6, dash_pos == 6) {
      optimization = "u64";
      remove_bit_u64(max_opt, impl_opt, n, &index, body_sz, 0);
    }

    // Finer grained optimized.
    if (band_start[0] % 8 == 0 && n >= 3, dash_pos == 3) {
      optimization = "u8";
      remove_bit_u8(max_opt, impl_opt, n, &index, body_sz, 0);
    }

    // Clean up
    remove_bit_base(max_opt, impl_opt, n, &index, body_sz, 0);
  }
  const auto time_end_opt = std::chrono::high_resolution_clock::now();
  auto opt_operations = global_operations;
  auto duration_ns2 = std::chrono::duration_cast<std::chrono::nanoseconds>(
                          time_end_opt - time_start_opt)
                          .count();
  uint64_t cycles_opt = static_cast<uint64_t>(duration_ns2 * cpu_ghz);

  auto time_base = time_end_base - time_start_base;
  auto time_opt = time_end_opt - time_start_opt;
  cout << "======== Maximal Step ========" << endl;
  cout << "Base: " << (time_end_base - time_start_base) / repetitions << endl;
  cout << "Opt(" << optimization
       << "): " << (time_end_opt - time_start_opt) / repetitions << endl;
  cout << "Operations base: " << base_operations.algo<< endl;
  cout << "Cycles opt: " << cycles_opt << endl;
  cout << "Operations opt: " << opt_operations.algo << endl;
  cout << "Speedup: " << time_base / time_opt << endl;
}

int main(int argc, char **argv) {
  const std::string help_msg = std::format(
      "Usage: {} [-s <seed>|-d <density>|-a|-t|-h] <n> <dash_pos> <impl|max>",
      argv[0]);

  int opt;
  bool do_all = false;
  size_t seed = 420;
  double density = 0.5;
  bool test_correctness = false;

  // Read argument
  while ((opt = getopt(argc, argv, "s:d:r:hat")) != -1) {
    switch (opt) {
    case 's':
      if (optarg == nullptr || optarg[0] == '\0') {
        cout << "'-s' needs an input" << endl;
        exit(EXIT_FAILURE);
      }
      seed = std::stoull(optarg);
      break;
    case 'r':
      if (optarg == nullptr || optarg[0] == '\0') {
        cout << "'-s' needs an input" << endl;
        exit(EXIT_FAILURE);
      }
      repetitions = std::stoull(optarg);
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
    case 't':
      test_correctness = true;
      break;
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
  const size_t byte_count = (std::pow(3, n) + 8 - 1) / 8;

  // Consider randomizing values in?
  uint8_t *impl_base = nullptr;
  int ret = posix_memalign((void **)&impl_base, 32, byte_count);
  assert(ret == 0);
  uint8_t *impl_opt = nullptr;
  ret = posix_memalign((void **)&impl_opt, 32, byte_count);
  assert(ret == 0);
  u8 *max_base = nullptr;
  ret = posix_memalign((void **)&max_base, 32, byte_count);
  assert(ret == 0);
  u8 *max_opt = nullptr;
  ret = posix_memalign((void **)&max_opt, 32, byte_count);
  assert(ret == 0);

  for (size_t v = 0; v < c; v++) {
    if (f[v]) {
      impl_base[v / 8] |= 1 << (v % 8);
      impl_opt[v / 8] |= 1 << (v % 8);
    }
  }

  init_swar_consts();
  init_precomp_arrays(n);
  init_shuffle_mask();

  if (type == "impl") {
    // Correctness check
    if (test_correctness) {
      bool correct = true;
      const size_t body_sz = 1 << (n - 1);
      for (size_t dash_pos = 0; dash_pos < n; dash_pos++) {
        merge_bit_base(0, 0, body_sz, 0, &impl_base[0], dash_pos);
        merge_bit_opt(0, 0, body_sz, 0, &impl_opt[0], dash_pos);
        for (size_t i = 0; i < c; i++) {
          if (get(impl_base, i) != get(impl_opt, i)) {
            cout << "Correctness check for dash position " << dash_pos
                 << " failed at index " << i << endl;
            correct = false;
            break;
          }
        }
      }
      if (!correct) {
        return 1;
      } else {
        cout << "All correct.\n";
      }
    }

    if (do_all) {
      for (size_t i = 0; i <= 3; i++) {
        time_impl(n, &impl_base[0], &impl_opt[0], i);
      }
      time_impl(n, &impl_base[0], &impl_opt[0], 7);
      time_impl(n, &impl_base[0], &impl_opt[0], 8);
    } else {
      time_impl(n, &impl_base[0], &impl_opt[0], dash_pos);
    }
  } else {
    if (do_all) {
      time_max(n, &impl_base[0], &impl_opt[0], max_base, max_opt, 3);
      time_max(n, &impl_base[0], &impl_opt[0], max_base, max_opt, 6);
      time_max(n, &impl_base[0], &impl_opt[0], max_base, max_opt, 8);
      time_max(n, &impl_base[0], &impl_opt[0], max_base, max_opt, 16);
    } else {
      time_max(n, &impl_base[0], &impl_opt[0], max_base, max_opt, dash_pos);
    }
  }

  free(impl_base);
  free(impl_opt);
  free(max_base);
  free(max_opt);
  return 0;
}
