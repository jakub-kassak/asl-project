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

static inline __m256i vec_shift_left(const __m256i x, size_t n) {
  const __m256i local = _mm256_slli_epi64(x, n);
  const __m256i neighbor = _mm256_srli_epi64(x, 64 - n);

  const __m256i neighbor_permuted = _mm256_permute4x64_epi64(neighbor, _MM_SHUFFLE(2, 1, 0, 3));
  const __m256i neighbor_masked = _mm256_and_si256(neighbor_permuted, _mm256_set_epi64x(-1LL, -1LL, -1LL, 0LL));

  return _mm256_or_si256(local, neighbor_masked);
}

static inline __m256i vec_shift_left_lane(const __m256i x) {
  const __m256i permuted = _mm256_permute4x64_epi64(x, _MM_SHUFFLE(2, 1, 0, 3));

  return _mm256_and_si256(permuted, _mm256_set_epi64x(-1LL, -1LL, -1LL, 0LL));
}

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

static void rec_apply_maximality(__m256i *const restrict data, const size_t span_exp) {
  if (span_exp == 2) {
    block_apply_maximality(data + 0);
    block_apply_maximality(data + 1);
    block_apply_maximality(data + 2);

    apply_single_maximality(data + 0 * 3, 1);

    block_apply_maximality(data + 1 * 3 + 0);
    block_apply_maximality(data + 1 * 3 + 1);
    block_apply_maximality(data + 1 * 3 + 2);

    apply_single_maximality(data + 1 * 3, 1);

    block_apply_maximality(data + 2 * 3 + 0);
    block_apply_maximality(data + 2 * 3 + 1);
    block_apply_maximality(data + 2 * 3 + 2);

    apply_single_maximality(data + 2 * 3, 1);

    apply_single_maximality(data + 0, 3);
    apply_single_maximality(data + 1, 3);
    apply_single_maximality(data + 2, 3);
  } else if (span_exp == 1) {
    block_apply_maximality(data + 0);
    block_apply_maximality(data + 1);
    block_apply_maximality(data + 2);

    apply_single_maximality(data, 1);
  } else if (span_exp == 0) {
    block_apply_maximality(data);
  } else {
    for (size_t i = 0; i < 3; i++) {
      rec_apply_maximality(data + pow3[span_exp - 1] * i, span_exp - 1);
    }

    const size_t len = pow3[span_exp - 3];
    const size_t stride = pow3[span_exp - 1];
    for (size_t i = 0; i < len; i++) {
      apply_single_maximality(data + 9 * i + 0, stride);
      apply_single_maximality(data + 9 * i + 1, stride);
      apply_single_maximality(data + 9 * i + 2, stride);
      apply_single_maximality(data + 9 * i + 3, stride);
      apply_single_maximality(data + 9 * i + 4, stride);
      apply_single_maximality(data + 9 * i + 5, stride);
      apply_single_maximality(data + 9 * i + 6, stride);
      apply_single_maximality(data + 9 * i + 7, stride);
      apply_single_maximality(data + 9 * i + 8, stride);
    }
    /*
    const size_t len = pow3[span_exp - 2];
    const size_t stride = pow3[span_exp - 1];
    for (size_t i = 0; i < len; i++) {
      apply_single_maximality(data + 3 * i + 0, stride);
      apply_single_maximality(data + 3 * i + 1, stride);
      apply_single_maximality(data + 3 * i + 2, stride);
    }
    */
    /*
    for (size_t i = 0; i < pow3[span_exp - 3]; i++) {
      apply_single_maximality(data + 9 * i + 0, pow3[span_exp - 1]);
      apply_single_maximality(data + 9 * i + 1, pow3[span_exp - 1]);
      apply_single_maximality(data + 9 * i + 2, pow3[span_exp - 1]);
      apply_single_maximality(data + 9 * i + 3, pow3[span_exp - 1]);
      apply_single_maximality(data + 9 * i + 4, pow3[span_exp - 1]);
      apply_single_maximality(data + 9 * i + 5, pow3[span_exp - 1]);
      apply_single_maximality(data + 9 * i + 6, pow3[span_exp - 1]);
      apply_single_maximality(data + 9 * i + 7, pow3[span_exp - 1]);
      apply_single_maximality(data + 9 * i + 8, pow3[span_exp - 1]);
    }
    */
  }
}

static inline void block_compute_implicants(__m256i *const block) {
  __m256i data = _mm256_load_si256(block);

  const size_t bit_shifts[5] = { 1, 3, 9, 27, 81 % 64 };

  #pragma GCC unroll 4
  for (size_t i = 0; i < 4; i++)
  {
    __m256i zero_contrib = vec_shift_left(data, bit_shifts[i]);
    __m256i one_contrib = vec_shift_left(zero_contrib, bit_shifts[i]);
    data = _mm256_or_si256(data, _mm256_and_si256(zero_contrib, one_contrib));
  }

  {
    __m256i zero_contrib = vec_shift_left_lane(vec_shift_left(data, bit_shifts[4]));
    __m256i one_contrib = vec_shift_left_lane(vec_shift_left(zero_contrib, bit_shifts[4]));
    data = _mm256_or_si256(data, _mm256_and_si256(zero_contrib, one_contrib));
  }
  _mm256_store_si256(block, data);
}

static inline void compute_single_implicants(__m256i *const base, const size_t stride) {
  _mm256_store_si256(
      base + stride * 2,
      _mm256_and_si256(
        _mm256_load_si256(base + stride * 0),
        _mm256_load_si256(base + stride * 1)
      )
  );
}

static void rec_compute_implicants(__m256i *const data, const size_t span_exp) {
  if (span_exp == 2) {
    block_compute_implicants(data + 0 + 0 * 3);
    block_compute_implicants(data + 1 + 0 * 3);
    compute_single_implicants(data + 0 * 3, 1);

    block_compute_implicants(data + 0 + 1 * 3);
    block_compute_implicants(data + 1 + 1 * 3);
    compute_single_implicants(data + 1 * 3, 1);

    compute_single_implicants(data + 0, 3);
    compute_single_implicants(data + 1, 3);
    compute_single_implicants(data + 2, 3);
  } else if (span_exp == 1) {
    block_compute_implicants(data + 0);
    block_compute_implicants(data + 1);
    compute_single_implicants(data, 1);
  } else if (span_exp == 0) {
    block_compute_implicants(data);
  } else {
    rec_compute_implicants(data + pow3[span_exp - 1] * 0, span_exp - 1);
    rec_compute_implicants(data + pow3[span_exp - 1] * 1, span_exp - 1);

    const size_t len = pow3[span_exp - 3];
    const size_t stride = pow3[span_exp - 1];
    for (size_t i = 0; i < len; i++) {
      compute_single_implicants(data + 9 * i + 0, stride);
      compute_single_implicants(data + 9 * i + 1, stride);
      compute_single_implicants(data + 9 * i + 2, stride);
      compute_single_implicants(data + 9 * i + 3, stride);
      compute_single_implicants(data + 9 * i + 4, stride);
      compute_single_implicants(data + 9 * i + 5, stride);
      compute_single_implicants(data + 9 * i + 6, stride);
      compute_single_implicants(data + 9 * i + 7, stride);
      compute_single_implicants(data + 9 * i + 8, stride);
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

  rec_compute_implicants(data, n - trits_in_block);

  MEMORY_DONE("not_implicant");

  uint64_t mid = start_tsc();

  rec_apply_maximality(data, n - trits_in_block);

  MEMORY_DONE("not_maximal");

  uint64_t end = start_tsc();

  if (verbose) {
    printf("%20s: %lu\n", "implicant", mid - start);
    printf("%20s: %lu\n", "not_maximal", end - mid);
  }
}
