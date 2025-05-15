#include "../header/solver_u64.h"
#include "../cost.h"
#include "../memory.h"
#include "../utils/utils.h"
#include "../tsc_x86.h"
#include <assert.h>
#include <string.h>

typedef result_t term_set_t;

// Based on `solver_u64_lattice_mem_pow3` by chaning operations to
// be on whole words of bits instead of `bool`s.

size_t idx(const size_t n, const uint64_t vars, const uint64_t dashes) {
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

const uint64_t masks[5][4] = {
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

result_t solve(const size_t n, const bool *f, const bool verbose) {
  uint64_t pow3[n + 1];
  pow3[0] = 1;
  for (size_t i = 0; i < n; i++) {
    pow3[i + 1] = pow3[i] * 3;
  }

  assert(n >= 5);
  const size_t trits_in_block = 5;

  const size_t c = pow3[n];
  MEMORY_START("not_implicant", c);
  uint64_t *implicant = calloc(pow3[n - trits_in_block], sizeof(uint64_t) * 4);

  uint64_t start = start_tsc();

  for (size_t v_high = 0; v_high < (1 << (n - trits_in_block)); v_high++) {
    const size_t high3 = idx(n - trits_in_block, v_high, 0);
    for (size_t v_low = 0; v_low < (1 << trits_in_block); v_low++) {
      const size_t low3 = idx(trits_in_block, v_low, 0);
      if (f[(v_high << trits_in_block) | v_low]) {
         implicant[4 * high3 + low3 / 64] |= (1ULL << (low3 % 64));
      }
    }
  }

  for (size_t up = 0; up < (1 << (n - trits_in_block)); up++) {
    const size_t up3 = idx(n - trits_in_block, up, 0);
    for (size_t i = 0; i < trits_in_block; i++) {
      uint64_t raw_implicant_data0[1 + 4];
      uint64_t raw_implicant_data1[1 + 4];
      raw_implicant_data0[0] = 0;
      raw_implicant_data1[0] = 0;
      uint64_t *implicant_data0 = &raw_implicant_data0[1];
      uint64_t *implicant_data1 = &raw_implicant_data1[1];
      memcpy(implicant_data0, &implicant[4 * up3], 4 * sizeof(uint64_t));
      memcpy(implicant_data1, &implicant[4 * up3], 4 * sizeof(uint64_t));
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
        implicant[4 * up3 + j] |= implicant_data0[j];
      }
    }
  }

  uint64_t mid_implicant = start_tsc();

  for (size_t i = 0; i < n - trits_in_block; i++) {
    for (size_t up = 0; up < (1 << (n - trits_in_block - 1 - i)); up++) {
      const size_t up3 = idx(n - trits_in_block, up << (i + 1), 0);
      for (size_t down = 0; down < pow3[i]; down++) {
        implicant[4 * (up3 + 2 * pow3[i] + down) + 0] = implicant[4 * (up3 + 1 * pow3[i] + down) + 0] & implicant[4 * (up3 + 0 * pow3[i] + down) + 0];
        implicant[4 * (up3 + 2 * pow3[i] + down) + 1] = implicant[4 * (up3 + 1 * pow3[i] + down) + 1] & implicant[4 * (up3 + 0 * pow3[i] + down) + 1];
        implicant[4 * (up3 + 2 * pow3[i] + down) + 2] = implicant[4 * (up3 + 1 * pow3[i] + down) + 2] & implicant[4 * (up3 + 0 * pow3[i] + down) + 2];
        implicant[4 * (up3 + 2 * pow3[i] + down) + 3] = implicant[4 * (up3 + 1 * pow3[i] + down) + 3] & implicant[4 * (up3 + 0 * pow3[i] + down) + 3];
      }
    }
  }
  MEMORY_DONE("not_implicant");

  uint64_t mid = start_tsc();

  uint64_t *not_maximal = (uint64_t *)calloc(pow3[n - trits_in_block], sizeof(uint64_t) * 4);
  for (size_t up = 0; up < pow3[n - trits_in_block]; up++) {
    for (size_t i = 0; i < trits_in_block; i++) {
      uint64_t implicant_data[4 + 1];
      implicant_data[4] = 0;
      for (size_t j = 0; j < 4; j++) {
        implicant_data[j] = implicant[4 * up + j] & masks[i][j];
      }
      const size_t shift = pow3[i];
      const size_t shift_words = shift / 64;
      const size_t shift_bits = shift % 64;

      for (size_t k = 0; k < 2; k++) {
        for (size_t j = 0; j < 4; j++) {
          implicant_data[j] = implicant_data[j + shift_words];
        }
        for (size_t j = 0; j < 4; j++) {
          implicant_data[j] = (implicant_data[j] >> shift_bits) | (implicant_data[j + 1] << (64 - shift_bits));
        }
        for (size_t j = 0; j < 4; j++) {
          not_maximal[4 * up + j] |= implicant_data[j];
        }
      }
    }
  }

  uint64_t mid_maximal = start_tsc();

  for (size_t i = 0; i < n - trits_in_block; i++) {
    for (size_t up = 0; up < pow3[n - trits_in_block - 1 - i]; up++) {
      const size_t up3 = up * pow3[i + 1];
      for (size_t down = 0; down < pow3[i]; down++) {
        not_maximal[4 * (up3 + 0 * pow3[i] + down) + 0] |= implicant[4 * (up3 + 2 * pow3[i] + down) + 0];
        not_maximal[4 * (up3 + 1 * pow3[i] + down) + 0] |= implicant[4 * (up3 + 2 * pow3[i] + down) + 0];
        not_maximal[4 * (up3 + 0 * pow3[i] + down) + 1] |= implicant[4 * (up3 + 2 * pow3[i] + down) + 1];
        not_maximal[4 * (up3 + 1 * pow3[i] + down) + 1] |= implicant[4 * (up3 + 2 * pow3[i] + down) + 1];
        not_maximal[4 * (up3 + 0 * pow3[i] + down) + 2] |= implicant[4 * (up3 + 2 * pow3[i] + down) + 2];
        not_maximal[4 * (up3 + 1 * pow3[i] + down) + 2] |= implicant[4 * (up3 + 2 * pow3[i] + down) + 2];
        not_maximal[4 * (up3 + 0 * pow3[i] + down) + 3] |= implicant[4 * (up3 + 2 * pow3[i] + down) + 3];
        not_maximal[4 * (up3 + 1 * pow3[i] + down) + 3] |= implicant[4 * (up3 + 2 * pow3[i] + down) + 3];
      }
    }
  }
  MEMORY_DONE("not_maximal");

  uint64_t end = start_tsc();

  term_set_t primes;
  primes.count = 0;
  size_t primes_allocated = 16;
  primes.implicants = (implicant_t *)malloc(sizeof(implicant_t) * primes_allocated);
  for (size_t i = 0; i < pow3[n - trits_in_block]; i++) {
    for (size_t j = 0; j < pow3[trits_in_block]; j++) {
      if ((implicant[i * 4 + j / 64] & (1ULL << (j % 64))) && !(not_maximal[i * 4 + j / 64] & (1ULL << (j % 64)))) {
        uint64_t vars = 0;
        uint64_t dashes = 0;
        size_t r = i * pow3[trits_in_block] + j;
        for (size_t j = 0; j < n; j++) {
          ALGO_OP(6);
          const size_t d = r % 3;
          r /= 3;
          vars |= (uint64_t)(d == 1) << j;
          dashes |= (uint64_t)(d / 2) << j;
        }
        if (primes_allocated == primes.count) {
          primes_allocated *= 2;
          primes.implicants = (implicant_t *)realloc(primes.implicants, sizeof(implicant_t) * primes_allocated);
        }
        primes.implicants[primes.count++] = (implicant_t) { .vars = vars, .dashes = dashes };
      }
    }
  }

  uint64_t final = start_tsc();

  if (verbose) {
    printf("%20s: %lu\n", "implicant", mid - start);
    printf("%20s: %lu\n", "implicant low", mid_implicant - start);
    printf("%20s: %lu\n", "implicant high", mid - mid_implicant);
    printf("%20s: %lu\n", "not_maximal", end - mid);
    printf("%20s: %lu\n", "not_maximal low", mid_maximal - mid);
    printf("%20s: %lu\n", "not_maximal high", end - mid_maximal);
    printf("%20s: %lu\n", "output", final - end);
  }

  return primes;
}
