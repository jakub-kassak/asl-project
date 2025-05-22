#include "../header/solver_base_like_u64.h"
#include "../cost.h"
#include "../memory.h"
#include "../tsc_x86.h"
#include <assert.h>
#include <string.h>
#include <stdalign.h>

#include <immintrin.h>

// Based on `solver_u64_lattice_bit_ops_avx.c` by using a recursive function to
// achieve better memory locality while traversing the data during the not-maximal stage.

// max n s.t. 3^n < 2^64
static const size_t max_pow3_arg = 40;

static size_t *pow3;

__attribute__((constructor))
static void init_pow3(void) {
  pow3 = malloc(sizeof(size_t) * (max_pow3_arg + 1));
  pow3[0] = 1;
  for (size_t i = 0; i < max_pow3_arg; i++) {
    pow3[i + 1] = pow3[i] * 3ULL;
  }
}

static inline size_t idx(const size_t n, const uint64_t vars, const uint64_t dashes) {
  size_t res = 0;
  size_t p = 1;
  for (size_t i = 0; i < n; i++) {
    const size_t d = ((vars >> i) & 1) + 2 * ((dashes >> i) & 1);
    res += p * d;
    p *= 3;
  }
  return res;
}

alignas(32) static const uint64_t masks[5][4] = {
  { 0b0100100100100100100100100100100100100100100100100100100100100100ULL,
    0b0010010010010010010010010010010010010010010010010010010010010010ULL,
    0b1001001001001001001001001001001001001001001001001001001001001001ULL,
    0b0100100100100100100100100100100100100100100100100100100100100100ULL },
  { 0b0111000000111000000111000000111000000111000000111000000111000000ULL,
    0b0011100000011100000011100000011100000011100000011100000011100000ULL,
    0b0001110000001110000001110000001110000001110000001110000001110000ULL,
    0b0000111000000111000000111000000111000000111000000111000000111000ULL },
  { 0b0000000000111111111000000000000000000111111111000000000000000000ULL,
    0b1100000000000000000011111111100000000000000000011111111100000000ULL,
    0b0001111111110000000000000000001111111110000000000000000001111111ULL,
    0b0000000000000111111111000000000000000000111111111000000000000000ULL },
  { 0b1111111111000000000000000000000000000000000000000000000000000000ULL,
    0b0000000000000000000000000000000000000000000000011111111111111111ULL,
    0b0000000000000000000000000000001111111111111111111111111110000000ULL,
    0b0000000000000111111111111111111111111111000000000000000000000000ULL },
  { 0b0000000000000000000000000000000000000000000000000000000000000000ULL,
    0b0000000000000000000000000000000000000000000000000000000000000000ULL,
    0b1111111111111111111111111111110000000000000000000000000000000000ULL,
    0b0000000000000111111111111111111111111111111111111111111111111111ULL }
};

static inline __m256i vec_shift_right(const __m256i x, size_t n) {
  const __m256i lo = _mm256_srli_epi64(x, n);
  const __m256i hi = _mm256_slli_epi64(x, 64 - n);

  const __m256i hi_permuted = _mm256_permute4x64_epi64(hi, _MM_SHUFFLE(0, 3, 2, 1));
  const __m256i hi_masked = _mm256_and_si256(hi_permuted, _mm256_set_epi64x(0LL, -1LL, -1LL, -1LL));

  return _mm256_or_si256(lo, hi_masked);
}

static inline __m256i vec_shift_right_lane(const __m256i x) {
  const __m256i permuted = _mm256_permute4x64_epi64(x, _MM_SHUFFLE(0, 3, 2, 1));

  return _mm256_and_si256(permuted, _mm256_set_epi64x(0LL, -1LL, -1LL, -1LL));
}

static inline void block_apply_maximality(__m256i *const block) {
  __m256i data = _mm256_load_si256(block);

  const size_t bit_shifts[5] = { 1, 3, 9, 27, 81 % 64 };

  #pragma GCC unroll 4
  for (size_t i = 0; i < 4; i++)
  {
    __m256i cur_data = _mm256_and_si256(data, _mm256_load_si256((__m256i *)&masks[i]));

    const size_t shift_bits = bit_shifts[i];

    for (size_t k = 0; k < 2; k++) {
      cur_data = vec_shift_right(cur_data, shift_bits);
      data = _mm256_andnot_si256(cur_data, data);
      ALGO_OP(81);
    }
  }

  {
    __m256i cur_data = _mm256_and_si256(data, _mm256_load_si256((__m256i *)&masks[4]));

    const size_t shift_bits = bit_shifts[4];

    for (size_t k = 0; k < 2; k++) {
      cur_data = vec_shift_right_lane(cur_data);
      cur_data = vec_shift_right(cur_data, shift_bits);
      data = _mm256_andnot_si256(cur_data, data);
      ALGO_OP(81);
    }
  }

  _mm256_store_si256(block, data);
}

static inline void apply_single_maximality(__m256i *const base, const size_t stride) {
  const __m256i data_zero = _mm256_load_si256(base + stride * 0);
  const __m256i data_one = _mm256_load_si256(base + stride * 1);
  const __m256i data_dash = _mm256_load_si256(base + stride * 2);

  _mm256_store_si256(base + stride * 0, _mm256_andnot_si256(data_dash, data_zero));
  ALGO_OP(243);
  _mm256_store_si256(base + stride * 1, _mm256_andnot_si256(data_dash, data_one));
  ALGO_OP(243);
}

static void rec_apply_maximality(__m256i *const data, const size_t span_exp) {
  if (span_exp == 0) {
    block_apply_maximality(data);
  } else {
    for (size_t i = 0; i < 3; i++) {
      rec_apply_maximality(data + pow3[span_exp - 1] * i, span_exp - 1);
    }

    for (size_t i = 0; i < pow3[span_exp - 1]; i++) {
      apply_single_maximality(data + i, pow3[span_exp - 1]);
    }
  }
}

void solve(const size_t n, uint64_t *const raw_data, const bool verbose) {
  __m256i *const data = __builtin_assume_aligned(raw_data, 4 * sizeof(uint64_t));

  assert(n >= 5);
  const size_t trits_in_block = 5;

  const size_t c = pow3[n];
  MEMORY_START("not_implicant", c);

  uint64_t start = start_tsc();

  for (size_t up = 0; up < (1 << (n - trits_in_block)); up++) {
    const size_t up3 = idx(n - trits_in_block, up, 0);
    for (size_t i = 0; i < trits_in_block; i++) {
      uint64_t raw_implicant_data0[1 + 4];
      uint64_t raw_implicant_data1[1 + 4];
      raw_implicant_data0[0] = 0;
      raw_implicant_data1[0] = 0;
      uint64_t *implicant_data0 = &raw_implicant_data0[1];
      uint64_t *implicant_data1 = &raw_implicant_data1[1];
      uint64_t block[4];
      memcpy(block, &data[up3], 4 * sizeof(uint64_t));
      memcpy(implicant_data0, block, 4 * sizeof(uint64_t));
      memcpy(implicant_data1, block, 4 * sizeof(uint64_t));
      const size_t shift = pow3[i];
      const size_t shift_words = shift / 64;
      const size_t shift_bits = shift % 64;
      for (long j = 4 - 1; j >= 0; j--) {
        implicant_data1[j] = implicant_data1[j - shift_words];
      }
      for (long j = 4 - 1; j >= 0; j--) {
        implicant_data1[j] = (implicant_data1[j] << shift_bits) | (implicant_data1[j - 1] >> (64 - shift_bits));
      }
      for (long j = 0; j < 4; j++) {
        implicant_data0[j] = implicant_data0[j] & implicant_data1[j];
      }
      ALGO_OP(243);
      for (long j = 4 - 1; j >= 0; j--) {
        implicant_data0[j] = implicant_data0[j - shift_words];
      }
      for (long j = 4 - 1; j >= 0; j--) {
        implicant_data0[j] = (implicant_data0[j] << shift_bits) | (implicant_data0[j - 1] >> (64 - shift_bits));
      }

      for (long j = 0; j < 4; j++) {
        implicant_data0[j] |= block[j];
      }
      ALGO_OP(243);
      memcpy(&data[up3], implicant_data0, 4 * sizeof(uint64_t));
    }
  }

  uint64_t mid_implicant = start_tsc();

  for (size_t i = 0; i < n - trits_in_block; i++) {
    for (size_t up = 0; up < (1 << (n - trits_in_block - 1 - i)); up++) {
      const size_t up3 = idx(n - trits_in_block, up << (i + 1), 0);
      for (size_t down = 0; down < pow3[i]; down++) {
        __m256i *loc_zero = &data[up3 + 0 * pow3[i] + down];
        __m256i *loc_one = &data[up3 + 1 * pow3[i] + down];
        __m256i *loc_dash = &data[up3 + 2 * pow3[i] + down];

        __m256i data_zero = _mm256_load_si256(loc_zero);
        __m256i data_one = _mm256_load_si256(loc_one);

        _mm256_store_si256(loc_dash, _mm256_and_si256(data_zero, data_one));
        ALGO_OP(243);
      }
    }
  }
  MEMORY_DONE("not_implicant");

  uint64_t mid = start_tsc();

  rec_apply_maximality(data, n - trits_in_block);

  MEMORY_DONE("not_maximal");

  uint64_t end = start_tsc();

  if (verbose) {
    printf("%20s: %lu\n", "implicant", mid - start);
    printf("%20s: %lu\n", "implicant low", mid_implicant - start);
    printf("%20s: %lu\n", "implicant high", mid - mid_implicant);
    printf("%20s: %lu\n", "not_maximal", end - mid);
  }
}
