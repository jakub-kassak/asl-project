#include <immintrin.h>

#include "../cost.h"
#include "../header/solver_small_mem2.h"
#include "../memory.h"
#include "../timing.h"
#include "../tsc_x86.h"
#include "../utils/utils.h"

/**
 * Based on `solver_small_mem_blocked.c`
 *
 * Change: Using more efficient low dash kernel (PEXT replaced by SWAR technique).
 */

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
typedef __m256i vec;

#define addr(arr, i) (((uint64_t *)((size_t)(arr) + ((i) / 8))))

const u64 b_msk[] = {
    0b0101010101010101010101010101010101010101010101010101010101010101ULL,
    0b0011001100110011001100110011001100110011001100110011001100110011ULL,
    0b0000111100001111000011110000111100001111000011110000111100001111ULL,
    0b0000000011111111000000001111111100000000111111110000000011111111ULL,
    0b0000000000000000111111111111111100000000000000001111111111111111ULL,
};

static inline uint64_t min(uint64_t a, uint64_t b) { return (a < b) ? a : b; }

// From Jakubs'`u32_lattice_bits` with slight modifications.
static inline bool get(const uint8_t *const arr, const size_t i) {
  SUPPORT_OP(4);
  const size_t id = i / 8;
  const size_t offset = i % 8;
  return 1 & (arr[id] >> offset);
}

// From Jakubs'`u32_lattice_bits` with slight modifications.
static inline void set(uint8_t *const arr, const size_t i, const bool val) {
  SUPPORT_OP(7);
  const size_t id = i / 8;
  const size_t offset = i % 8;
  arr[id] &= ~(1 << offset);
  arr[id] |= val << offset;
}

static inline void print_bin(u64 x, const char *name) {
  printf("%s ", name);
  for (int i = 0; i < 64; i++) {
    printf(" %ld,", (x >> i) & 1);
  }
  printf("\n");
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

static inline bool merge_bit_low0(u64 dash_n, u64 bi, u64 body_sz, u64 block,
                                  u8 *imp, size_t dash_pos) {
  u64 bit = 1L << dash_pos;
  size_t prev_id = band_start[dash_n] + bi * body_sz * 2;    // 0100-
  size_t curr_id = band_start[dash_n + 1] + block * body_sz; // 01-0-
  if (body_sz == 8) {
    // load
    u16 vals = ((u16 *)imp)[prev_id / 16];

    u64 dashed_holed =
        (vals & b_msk[dash_pos]) & ((vals & ~b_msk[dash_pos]) >> bit);

    u64 dashed = _pext_u64(dashed_holed, b_msk[dash_pos]);

    // store
    imp[curr_id / 8] = ((u8)dashed);
    return dashed > 0;
  }
  if (body_sz == 16) {
    // load
    u32 vals = ((u32 *)imp)[prev_id / 32];

    u64 dashed_holed =
        (vals & b_msk[dash_pos]) & ((vals & ~b_msk[dash_pos]) >> bit);

    u64 dashed = _pext_u64(dashed_holed, b_msk[dash_pos]);

    // store
    ((u16 *)imp)[curr_id / 16] = ((u16)dashed);
    return dashed > 0;
  }
  if (body_sz == 32) {
    // load
    size_t prev_id = band_start[dash_n] + bi * body_sz * 2; // 0100-
    u64 vals = ((u64 *)imp)[prev_id / 64];

    u64 dashed_holed =
        (vals & b_msk[dash_pos]) & ((vals & ~b_msk[dash_pos]) >> bit);

    u64 dashed = _pext_u64(dashed_holed, b_msk[dash_pos]);

    // store
    ((u32 *)imp)[curr_id / 32] = dashed;
    return dashed > 0;
  }
  vec mask = _mm256_set1_epi64x(b_msk[dash_pos]);
  vec *prev_ptr = (vec *)(&((u64 *)imp)[prev_id / 64]);
  __m128i *curr_ptr = (__m128i *)&((u64 *)imp)[curr_id / 64];
  if (body_sz == 64) {
    // load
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
    return dashed01 > 0;
  }

  if (body_sz == 128) {
    // load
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
    size_t curr_id = band_start[dash_n + 1] + block * body_sz; // 01-0-
    _mm_storeu_si128(curr_ptr++, dashed0123);
    return !_mm_testz_si128(dashed0123, dashed0123);
  }

  vec any_maximal = _mm256_setzero_si256();
  for (u64 i = 0; i < body_sz; i += 256) {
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
    vec out = extract0(dashed_holed0, dashed_holed1);
    any_maximal = _mm256_or_si256(any_maximal, out);

    // —— Combined store for both chunks ——
    size_t base_idx = band_start[dash_n + 1] + block * body_sz + i;
    // store first 128-bit
    _mm256_storeu_si256((vec *)curr_ptr, out);
    curr_ptr += 2;
  }
  return !_mm256_testz_si256(any_maximal, any_maximal);
}

static inline bool merge_bit_low1(u64 dash_n, u64 bi, u64 body_sz, u64 block,
                                  u8 *imp, size_t dash_pos) {
  u64 bit = 1L << dash_pos;
  size_t prev_id = band_start[dash_n] + bi * body_sz * 2;    // 0100-
  size_t curr_id = band_start[dash_n + 1] + block * body_sz; // 01-0-
  if (body_sz == 8) {
    // load
    u16 vals = ((u16 *)imp)[prev_id / 16];

    u64 dashed_holed =
        (vals & b_msk[dash_pos]) & ((vals & ~b_msk[dash_pos]) >> bit);

    u64 dashed = _pext_u64(dashed_holed, b_msk[dash_pos]);

    // store
    imp[curr_id / 8] = ((u8)dashed);
    return dashed > 0;
  }
  if (body_sz == 16) {
    // load
    u32 vals = ((u32 *)imp)[prev_id / 32];

    u64 dashed_holed =
        (vals & b_msk[dash_pos]) & ((vals & ~b_msk[dash_pos]) >> bit);

    u64 dashed = _pext_u64(dashed_holed, b_msk[dash_pos]);

    // store
    ((u16 *)imp)[curr_id / 16] = ((u16)dashed);
    return dashed > 0;
  }
  if (body_sz == 32) {
    // load
    size_t prev_id = band_start[dash_n] + bi * body_sz * 2; // 0100-
    u64 vals = ((u64 *)imp)[prev_id / 64];

    u64 dashed_holed =
        (vals & b_msk[dash_pos]) & ((vals & ~b_msk[dash_pos]) >> bit);

    u64 dashed = _pext_u64(dashed_holed, b_msk[dash_pos]);

    // store
    ((u32 *)imp)[curr_id / 32] = dashed;
    return dashed > 0;
  }
  vec mask = _mm256_set1_epi64x(b_msk[dash_pos]);
  vec *prev_ptr = (vec *)(&((u64 *)imp)[prev_id / 64]);
  __m128i *curr_ptr = (__m128i *)&((u64 *)imp)[curr_id / 64];
  if (body_sz == 64) {
    // load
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
    return dashed01 > 0;
  }

  if (body_sz == 128) {
    // load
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
    size_t curr_id = band_start[dash_n + 1] + block * body_sz; // 01-0-
    _mm_storeu_si128(curr_ptr++, dashed0123);
    return !_mm_testz_si128(dashed0123, dashed0123);
  }

  vec any_maximal = _mm256_setzero_si256();
  for (u64 i = 0; i < body_sz; i += 256) {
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
    vec out = extract1(dashed_holed0, dashed_holed1);
    any_maximal = _mm256_or_si256(any_maximal, out);

    // —— Combined store for both chunks ——
    size_t base_idx = band_start[dash_n + 1] + block * body_sz + i;
    // store first 128-bit
    _mm256_storeu_si256((vec *)curr_ptr, out);
    curr_ptr += 2;
  }
  return !_mm256_testz_si256(any_maximal, any_maximal);
}

static inline bool merge_bit_low2(u64 dash_n, u64 bi, u64 body_sz, u64 block,
                                  u8 *imp, size_t dash_pos) {
  u64 bit = 1L << dash_pos;
  size_t prev_id = band_start[dash_n] + bi * body_sz * 2;    // 0100-
  size_t curr_id = band_start[dash_n + 1] + block * body_sz; // 01-0-
  if (body_sz == 8) {
    // load
    u16 vals = ((u16 *)imp)[prev_id / 16];

    u64 dashed_holed =
        (vals & b_msk[dash_pos]) & ((vals & ~b_msk[dash_pos]) >> bit);

    u64 dashed = _pext_u64(dashed_holed, b_msk[dash_pos]);

    // store
    imp[curr_id / 8] = ((u8)dashed);
    return dashed > 0;
  }
  if (body_sz == 16) {
    // load
    u32 vals = ((u32 *)imp)[prev_id / 32];

    u64 dashed_holed =
        (vals & b_msk[dash_pos]) & ((vals & ~b_msk[dash_pos]) >> bit);

    u64 dashed = _pext_u64(dashed_holed, b_msk[dash_pos]);

    // store
    ((u16 *)imp)[curr_id / 16] = ((u16)dashed);
    return dashed > 0;
  }
  if (body_sz == 32) {
    // load
    size_t prev_id = band_start[dash_n] + bi * body_sz * 2; // 0100-
    u64 vals = ((u64 *)imp)[prev_id / 64];

    u64 dashed_holed =
        (vals & b_msk[dash_pos]) & ((vals & ~b_msk[dash_pos]) >> bit);

    u64 dashed = _pext_u64(dashed_holed, b_msk[dash_pos]);

    // store
    ((u32 *)imp)[curr_id / 32] = dashed;
    return dashed > 0;
  }
  vec mask = _mm256_set1_epi64x(b_msk[dash_pos]);
  vec *prev_ptr = (vec *)(&((u64 *)imp)[prev_id / 64]);
  __m128i *curr_ptr = (__m128i *)&((u64 *)imp)[curr_id / 64];
  if (body_sz == 64) {
    // load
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
    return dashed01 > 0;
  }

  if (body_sz == 128) {
    // load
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
    size_t curr_id = band_start[dash_n + 1] + block * body_sz; // 01-0-
    _mm_storeu_si128(curr_ptr++, dashed0123);
    return !_mm_testz_si128(dashed0123, dashed0123);
  }

  vec any_implicant = _mm256_setzero_si256();
  for (u64 i = 0; i < body_sz; i += 256) {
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
    vec out = extract1(dashed_holed0, dashed_holed1);
    any_implicant = _mm256_or_si256(any_implicant, out);

    // —— Combined store for both chunks ——
    size_t base_idx = band_start[dash_n + 1] + block * body_sz + i;
    // store first 128-bit
    _mm256_storeu_si256((vec *)curr_ptr, out);
    curr_ptr += 2;
  }
  return !_mm256_testz_si256(any_implicant, any_implicant);
}

static inline bool merge_bit_low3(u64 dash_n, u64 bi, u64 body_sz, u64 block,
                                  u8 *imp, size_t bit_pow) {
  // TODO: initialize these arrays with other init stuff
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

  __m256i any_imp = _mm256_setzero_si256();
  for (u64 internal = 0; internal < body_sz; internal += 256) {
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
    u64 store_mask_sz = min(256, body_sz - internal);
    vec store_mask = mask256(store_mask_sz);
    vec v12 = _mm256_and_si256(store_mask, v11);

    // store
    u64 curr_id = band_start[dash_n + 1] + block * body_sz + internal; // 01-0-
    vec v13 = _mm256_lddqu_si256((vec *)addr(imp, curr_id));
    vec v14 = _mm256_andnot_si256(store_mask, v13);
    ALGO_OP(256);
    vec v15 = _mm256_or_si256(v14, v12);
    _mm256_storeu_si256((vec *)addr(imp, curr_id), v15);
    any_imp = _mm256_or_si256(v9, any_imp);
  }
  return !_mm256_testz_si256(any_imp, any_imp);
}

static inline bool merge_bit_low7(u64 dash_n, u64 bi, u64 body_sz, u64 block,
                                  u8 *imp, size_t bit_pow) {
  static const u64 mask_arr[4]
      __attribute__((aligned(32))) = {UINT64_MAX, UINT64_MAX, 0, 0};
  if (body_sz == 128) {
    ALGO_OP(128);
    // load
    u64 prev_id = band_start[dash_n] + bi * body_sz * 2; // 0100-
    vec v1 = _mm256_lddqu_si256((vec *)addr(imp, prev_id));

    // compute
    vec v3 = _mm256_permute2x128_si256(v1, v1, 0x11);
    vec v5 = _mm256_and_si256(v1, v3);

    // store
    u64 curr_id = band_start[dash_n + 1] + block * body_sz; // 01-0-
    __m128i lower128 = _mm256_castsi256_si128(v5);
    _mm_storeu_si128((__m128i *)addr(imp, curr_id), lower128);
    return !_mm_testz_si128(lower128, lower128);
  }
  __m256i any_imp = _mm256_setzero_si256();
  vec mask = _mm256_loadu_si256((vec *)mask_arr);
  for (u64 internal = 0; internal < body_sz; internal += 256) {
    ALGO_OP(256);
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
    any_imp = _mm256_or_si256(v9, any_imp);
  }
  return !_mm256_testz_si256(any_imp, any_imp);
}

static inline bool merge_bit_high(u64 dash_n, u64 bi, u64 body_sz, u64 block,
                                  u8 *imp, size_t bit_pow) {
  __m256i any_imp = _mm256_setzero_si256();
  size_t inner_size = 1ULL << bit_pow;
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
      __m256i zero = _mm256_loadu_si256((__m256i *)(imp + zero_index / 8));
      __m256i one = _mm256_loadu_si256((__m256i *)(imp + one_index / 8));
      ALGO_OP(256);
      __m256i dashed = _mm256_and_si256(zero, one);

      // Storing to implicant
      _mm256_storeu_si256((__m256i *)(imp + dashed_index / 8), dashed);
      any_imp = _mm256_or_si256(dashed, any_imp);
    }
  }
  return !_mm256_testz_si256(any_imp, any_imp);
}

static inline bool merge_bit_base(u64 dash_n, u64 bi, u64 body_sz, u64 block,
                                  u8 *imp, size_t bit_pow) {
  size_t bit = 1ULL << bit_pow;
  size_t mask = bit - 1;

  bool any_imp = false;
  for (size_t internal = 0; internal < body_sz; internal++) {
    size_t split_internal = (internal & mask) | ((internal & ~mask) << 1);

    size_t dashed =
        band_start[dash_n + 1] + block * body_sz + internal; // 01[-]0-
    size_t zero =
        band_start[dash_n] + bi * body_sz * 2 + split_internal; // 01[0]0-
    size_t one =
        band_start[dash_n] + bi * body_sz * 2 + split_internal + bit; // 01[1]0-
    ALGO_OP(1);
    bool is_imp = get(imp, one) && get(imp, zero);
    any_imp |= is_imp;
    set(imp, dashed, is_imp);
  }
  return any_imp > 0;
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

static inline __m256i remove_bit_u256_local(__m256i imp) {
  __m256i is_maximal = imp;

  __m256i masks[3] = {
      _mm256_set1_epi8(0b01010101),
      _mm256_set1_epi8(0b00110011),
      _mm256_set1_epi8(0b00001111),
  };

  for (int b = 0; b < 3; b++) {
    int shift = 1ULL << b;
    is_maximal = _mm256_andnot_si256(
        _mm256_slli_epi64(_mm256_and_si256(imp, masks[b]), shift), is_maximal);
    is_maximal = _mm256_andnot_si256(
        _mm256_and_si256(_mm256_srli_epi64(imp, shift), masks[b]), is_maximal);

    ALGO_OP(256);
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
const int cutoff = 10;

// Operates on single blocks, bits is just the upper part 0 => full block.
// maximal and implicant on on the current block.
static inline bool rec_remove_vec(__m256i *const maximal, const __m256i *const implicant, const int bits,
                                  const size_t offset, const bool top) {
  __m256i any_maximal = _mm256_setzero_si256();

  if (bits <= cutoff) {
    for (size_t i = 0; i < (1ULL << bits); i++) {
      const size_t actual_index = offset + i;

      __m256i imp = _mm256_loadu_si256(&implicant[actual_index]);
      __m256i is_maximal = remove_bit_u256_local(imp);

      for (int b = 0; b < bits; b++) {
        const size_t other_actual_index = (offset + i) ^ (1ULL << b);
        __m256i other_impl =
            _mm256_loadu_si256(&implicant[other_actual_index]);

        ALGO_OP(256);
        is_maximal = _mm256_andnot_si256(other_impl, is_maximal);
      }

      if (top) {
        any_maximal = _mm256_or_si256(any_maximal, is_maximal);
      }

      _mm256_storeu_si256(&maximal[actual_index], is_maximal);
    }
    return !_mm256_testz_si256(any_maximal, any_maximal);
  }

  rec_remove_vec(maximal, implicant, bits - 1, offset, false);
  rec_remove_vec(maximal, implicant, bits - 1, offset ^ (1ULL << (bits - 1)),
                 false);

  size_t other_offset = offset ^ (1ULL << (bits - 1));
  for (size_t i = 0; i < 1ULL << (bits - 1); i++) {
    __m256i *const is_maximal_ptr = &maximal[offset + i];

    __m256i is_maximal = _mm256_loadu_si256(is_maximal_ptr);

    const __m256i other_is_implicant = _mm256_loadu_si256(&implicant[other_offset + i]);

    ALGO_OP(256);
    is_maximal = _mm256_andnot_si256(other_is_implicant, is_maximal);

    if (top) {
      any_maximal = _mm256_or_si256(any_maximal, is_maximal);
    }

    _mm256_storeu_si256(is_maximal_ptr, is_maximal);
  }

  // Also resolve in other direction.

  for (size_t i = 0; i < 1ULL << (bits - 1); i++) {
    __m256i *const is_maximal_ptr = &maximal[other_offset + i];

    __m256i is_maximal = _mm256_loadu_si256(is_maximal_ptr);

    const __m256i other_is_implicant = _mm256_loadu_si256(&implicant[offset + i]);

    ALGO_OP(256);
    is_maximal = _mm256_andnot_si256(other_is_implicant, is_maximal);

    if (top) {
      any_maximal = _mm256_or_si256(any_maximal, is_maximal);
    }

    _mm256_storeu_si256(is_maximal_ptr, is_maximal);
  }

  return !_mm256_testz_si256(any_maximal, any_maximal);
}

// precondition: bits >= 8
static inline bool remove_bit_u256(u8 *const maximal, const u8 *const implicant, const int bits,
                                   size_t *const index, const size_t band_size,
                                   const size_t dashes) {
  bool any_maximal = false;
  for (; *index < band_size; *index += 1ULL << bits) {
    const size_t actual_index = (band_start[dashes] + *index) / 8;
    any_maximal |= rec_remove_vec((__m256i *)&maximal[actual_index],
                                  (__m256i *)&implicant[actual_index], bits - 8, 0, true);
  }
  return any_maximal;
}

static inline bool remove_bit_u64(u8 *const maximal, const u8 *const implicant, const int bits,
                                  size_t *const index, const size_t band_size,
                                  const size_t dashes) {
  u64 any_maximal = 0;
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
      size_t other_actual_index =
          (band_start[dashes] + (*index ^ (1ULL << b))) / 8;
      ALGO_OP(64);
      is_maximal &= ~(*(uint64_t *)&implicant[other_actual_index]);
    }

    ALGO_OP(64);
    *((uint64_t *)&maximal[actual_index]) = is_maximal;
    any_maximal |= is_maximal;
  }
  return any_maximal > 0;
}

static inline bool remove_bit_u8(u8 *const maximal, const u8 *const implicant, const int bits,
                                 size_t *const index, const size_t band_size,
                                 const size_t dashes) {
  u8 any_maximal = 0;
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
      is_maximal &= ~((imp & masks[b]) << (1ULL << b));
      is_maximal &= ~((imp >> (1ULL << b)) & masks[b]);
    }

    for (int b = 3; b < bits; b++) {
      size_t other_actual_index =
          (band_start[dashes] + (*index ^ (1ULL << b))) / 8;
      ALGO_OP(8);
      is_maximal &= ~implicant[other_actual_index];
    }

    ALGO_OP(8);
    maximal[actual_index] = is_maximal;
    any_maximal |= is_maximal;
  }
  return any_maximal > 0;
}

static inline bool remove_bit_base(u8 *const maximal, const u8 *const implicant, const int bits,
                                   size_t *const index, const size_t band_size,
                                   const size_t dashes) {
  bool any_maximal = false;
  for (; *index < band_size; *index += 1) {
    bool is_maximal = get(implicant, band_start[dashes] + *index);
    for (int b = 0; b < bits; b++) {
      ALGO_OP(1);
      is_maximal &= !get(implicant, band_start[dashes] + (*index ^ (1ULL << b)));
    }

    ALGO_OP(1);
    any_maximal |= is_maximal;
    set(maximal, band_start[dashes] + *index, is_maximal);
  }
  return any_maximal;
}

static void print_dash_pat(u64 n, u64 dash_pat) {
  for (int i = n - 1; i >= 0; i--) {
    if (dash_pat >> i & 1)
      printf("-");
    else
      printf("x");
  }
  printf("\n");
}

static void print_implicant(u64 n, u64 dashes, u64 body) {
  for (int i = n - 1; i >= 0; i--) {
    if (dashes >> i & 1)
      printf("-");
    else if (body >> i & 1)
      printf("1");
    else
      printf("0");
  }
  printf("\n");
}

static void print_implicants(u64 body_size, u8 *maximal, u64 dash_pat, u64 n) {
  for (int i = 0; i < body_size; i++) {
    if (get(maximal, i)) {
      u64 body = i;
      for (int j = 0; j < n; j++) {
        if (dash_pat >> j & 1) {
          size_t mask = (1ULL << j) - 1;

          body = (body & mask) | ((body & ~mask) << 1);
        }
      }
      printf("Implicant: ");
      print_implicant(n, dash_pat, body);
      continue;
    }
  }
}

static void print_array(u8 *arr, size_t size) {
  for (size_t i = 0; i < size; i++) {
    if (!get(arr, i))
      continue;
    for (size_t j = 0; j < 4; j++) {
      printf("%ld", i >> (3 - j) & 1);
    }
    printf(": | ");
    if (get(arr, i))
      printf("1");
    else
      printf("0");
    printf("\n");
  }
  printf("\n");
}

static void flush(const size_t body_size, const u64 dash_pattern,
           const uint8_t *const maximal, FILE *const f_data, FILE *const f_header) {
  u64 buffer[2] = {dash_pattern, body_size};
  size_t written = fwrite(buffer, sizeof(u64), 2, f_header);
  if (written < 2) {
    perror("flush_bits: fwrite header failed");
    exit(2);
  }
  fflush(f_header);

  size_t byte_count = (body_size + 7) / 8;
  size_t total_written = 0;
  while (total_written < byte_count) {
    size_t written =
        fwrite(maximal + total_written, 1, byte_count - total_written, f_data);
    if (written == 0) {
      perror("flush_bits: fwrite data failed");
      exit(2);
    }
    fflush(f_data);
    total_written += written;
  }
}

void solve_rec(const size_t n, uint8_t *const implicant, uint8_t *const maximal,
               const u64 prev_dash_pat, const int idx, const size_t body_size,
               const u64 dashes, const bool verbose, FILE *const f_data,
               FILE *const f_header) {
  // remove non maximal
  int bits = (n - dashes);
  size_t index = 0;
  bool any_maximal = false;
  if (band_start[dashes] % 256 == 0 && bits >= 8) {
    any_maximal |=
        remove_bit_u256(maximal, implicant, bits, &index, body_size, dashes);
  }
  if (band_start[dashes] % 64 == 0 && bits >= 6) {
    any_maximal |=
        remove_bit_u64(maximal, implicant, bits, &index, body_size, dashes);
  }
  if (band_start[dashes] % 8 == 0 && bits >= 3) {
    any_maximal |=
        remove_bit_u8(maximal, implicant, bits, &index, body_size, dashes);
  }
  any_maximal |=
      remove_bit_base(maximal, implicant, bits, &index, body_size, dashes);

  if (any_maximal)
    flush(body_size, prev_dash_pat, maximal, f_data, f_header);

  // recursively merge
  if (idx < 0)
    return;
  size_t dashed_block = 2, bi = 0;
  for (int i = idx; i >= 0; i--) {
    u64 dash_pat = prev_dash_pat | (1ULL << i);
    bool any_imp = false;
    if (i == 0 && body_size / 2 >= 8) {
      any_imp |= merge_bit_low0(0, 0, body_size / 2, 2, implicant, i);
    } else if (i == 1 && i <= 6 && body_size / 2 > 4) {
      any_imp |= merge_bit_low1(0, 0, body_size / 2, 2, implicant, i);
    } else if (i == 2 && i <= 6 && body_size / 2 > 4) {
      any_imp |= merge_bit_low2(0, 0, body_size / 2, 2, implicant, i);
    } else if (i >= 3 && i <= 6 && body_size / 2 > 4) {
      any_imp |= merge_bit_low3(0, 0, body_size / 2, 2, implicant, i);
    } else if (i >= 3 && i <= 6 && body_size / 2 > 4) {
      any_imp |= merge_bit_low3(0, 0, body_size / 2, 2, implicant, i);
    } else if (i == 7) {
      any_imp |= merge_bit_low7(0, 0, body_size / 2, 2, implicant, i);
    } else if (i >= 8) {
      any_imp |= merge_bit_high(0, 0, body_size / 2, 2, implicant, i);
    } else {
      any_imp |= merge_bit_base(0, 0, body_size / 2, 2, implicant, i);
    }
    if (any_imp)
      solve_rec(n, implicant + body_size / 8, maximal, dash_pat, i - 1,
                body_size / 2, dashes + 1, verbose, f_data, f_header);
  }
}

void solve(const size_t n, uint8_t *implicant, uint8_t *maximal,
           const bool verbose, FILE *f_data, FILE *f_header) {
  init_swar_consts();
  init_precomp_arrays(n);
  init_shuffle_mask();

  TIMING_TRACK("start");

  u64 curr_dash_pat = 0;
  int idx = n - 1;
  size_t body_size = 1ULL << n;
  u64 dashes = 0;

  solve_rec(n, implicant, maximal, curr_dash_pat, idx, body_size, dashes,
            verbose, f_data, f_header);

  free(band_start);
  TIMING_TRACK("done");
}
