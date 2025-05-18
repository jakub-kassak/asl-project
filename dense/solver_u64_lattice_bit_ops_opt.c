#include "../header/solver_base_like_u64.h"
#include "../cost.h"
#include "../memory.h"
#include "../utils/utils.h"
#include "../tsc_x86.h"
#include <assert.h>
#include <string.h>

// Based on `solver_u64_lattice_bit_ops_unroll.c` by optimizing the
// processing of the low-bit blocks for the not-maximal pass.

static inline size_t idx(const size_t n, const uint64_t vars, const uint64_t dashes) {
  size_t res = 0;
  size_t p = 1;
  for (size_t i = 0; i < n; i++) {
    ALGO_OP(7); // Ignore (_ & 1)
    const size_t d = ((vars >> i) & 1) + 2 * ((dashes >> i) & 1);
    res += p * d;
    p *= 3;
  }
  return res;
}

static const uint64_t masks[5][4] = {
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

static inline void block_apply_maximality(uint64_t *const block) {
  uint64_t data[4];
  memcpy(data, block, sizeof(data));

  const size_t bit_shifts[5] = { 1, 3, 9, 27, 81 % 64 };
  const size_t word_shifts[5] = { 0, 0, 0, 0, 1 };

  #pragma GCC unroll 5
  for (size_t i = 0; i < 5; i++)
  {
    uint64_t cur_data[4 + 1];
    cur_data[4] = 0;

    for (size_t j = 0; j < 4; j++) {
      cur_data[j] = data[j] & masks[i][j];
    }

    const size_t shift_bits = bit_shifts[i];

    for (size_t k = 0; k < 2; k++) {
      for (size_t j = 0; j < 4; j++) {
        cur_data[j] = cur_data[j + word_shifts[i]];
      }
      for (size_t j = 0; j < 4; j++) {
        cur_data[j] = (cur_data[j] >> shift_bits) | (cur_data[j + 1] << (64 - shift_bits));
      }
      for (size_t j = 0; j < 4; j++) {
        data[j] &= ~cur_data[j];
      }
    }
  }

  memcpy(block, data, sizeof(data));
}

void solve(const size_t n, uint64_t * data, const bool verbose) {
  data = __builtin_assume_aligned(data, 4 * sizeof(uint64_t));
  uint64_t pow3[n + 1];
  pow3[0] = 1;
  for (size_t i = 0; i < n; i++) {
    pow3[i + 1] = pow3[i] * 3;
  }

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
      memcpy(implicant_data0, &data[4 * up3], 4 * sizeof(uint64_t));
      memcpy(implicant_data1, &data[4 * up3], 4 * sizeof(uint64_t));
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
      for (long j = 4 - 1; j >= 0; j--) {
        implicant_data0[j] = implicant_data0[j - shift_words];
      }
      for (long j = 4 - 1; j >= 0; j--) {
        implicant_data0[j] = (implicant_data0[j] << shift_bits) | (implicant_data0[j - 1] >> (64 - shift_bits));
      }
      for (long j = 0; j < 4; j++) {
        data[4 * up3 + j] |= implicant_data0[j];
      }
    }
  }

  uint64_t mid_implicant = start_tsc();

  for (size_t i = 0; i < n - trits_in_block; i++) {
    for (size_t up = 0; up < (1 << (n - trits_in_block - 1 - i)); up++) {
      const size_t up3 = idx(n - trits_in_block, up << (i + 1), 0);
      for (size_t down = 0; down < pow3[i]; down++) {
        data[4 * (up3 + 2 * pow3[i] + down) + 0] = data[4 * (up3 + 1 * pow3[i] + down) + 0] & data[4 * (up3 + 0 * pow3[i] + down) + 0];
        data[4 * (up3 + 2 * pow3[i] + down) + 1] = data[4 * (up3 + 1 * pow3[i] + down) + 1] & data[4 * (up3 + 0 * pow3[i] + down) + 1];
        data[4 * (up3 + 2 * pow3[i] + down) + 2] = data[4 * (up3 + 1 * pow3[i] + down) + 2] & data[4 * (up3 + 0 * pow3[i] + down) + 2];
        data[4 * (up3 + 2 * pow3[i] + down) + 3] = data[4 * (up3 + 1 * pow3[i] + down) + 3] & data[4 * (up3 + 0 * pow3[i] + down) + 3];
      }
    }
  }
  MEMORY_DONE("not_implicant");

  uint64_t mid = start_tsc();

  for (size_t up = 0; up < pow3[n - trits_in_block]; up++) {
    block_apply_maximality(&data[4 * up]);
  }

  uint64_t mid_maximal = start_tsc();

  for (size_t i = 0; i < n - trits_in_block; i++) {
    for (size_t up = 0; up < pow3[n - trits_in_block - 1 - i]; up++) {
      const size_t up3 = up * pow3[i + 1];
      for (size_t down = 0; down < pow3[i]; down++) {
        data[4 * (up3 + 0 * pow3[i] + down) + 0] &= ~data[4 * (up3 + 2 * pow3[i] + down) + 0];
        data[4 * (up3 + 1 * pow3[i] + down) + 0] &= ~data[4 * (up3 + 2 * pow3[i] + down) + 0];
        data[4 * (up3 + 0 * pow3[i] + down) + 1] &= ~data[4 * (up3 + 2 * pow3[i] + down) + 1];
        data[4 * (up3 + 1 * pow3[i] + down) + 1] &= ~data[4 * (up3 + 2 * pow3[i] + down) + 1];
        data[4 * (up3 + 0 * pow3[i] + down) + 2] &= ~data[4 * (up3 + 2 * pow3[i] + down) + 2];
        data[4 * (up3 + 1 * pow3[i] + down) + 2] &= ~data[4 * (up3 + 2 * pow3[i] + down) + 2];
        data[4 * (up3 + 0 * pow3[i] + down) + 3] &= ~data[4 * (up3 + 2 * pow3[i] + down) + 3];
        data[4 * (up3 + 1 * pow3[i] + down) + 3] &= ~data[4 * (up3 + 2 * pow3[i] + down) + 3];
      }
    }
  }
  MEMORY_DONE("not_maximal");

  uint64_t end = start_tsc();

  if (verbose) {
    printf("%20s: %lu\n", "implicant", mid - start);
    printf("%20s: %lu\n", "implicant low", mid_implicant - start);
    printf("%20s: %lu\n", "implicant high", mid - mid_implicant);
    printf("%20s: %lu\n", "not_maximal", end - mid);
    printf("%20s: %lu\n", "not_maximal low", mid_maximal - mid);
    printf("%20s: %lu\n", "not_maximal high", end - mid_maximal);
  }
}
