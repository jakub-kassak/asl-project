#include "../header/solver_u64.h"
#include "../cost.h"
#include "../memory.h"
#include "../utils/utils.h"
#include "../tsc_x86.h"
#include <assert.h>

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
  uint64_t *not_implicant = calloc(pow3[n - trits_in_block], sizeof(uint64_t) * 4);

  uint64_t start = start_tsc();

  for (size_t v_high = 0; v_high < (1 << (n - trits_in_block)); v_high++) {
    const size_t high3 = idx(n - trits_in_block, v_high, 0);
    for (size_t v_low = 0; v_low < (1 << trits_in_block); v_low++) {
      const size_t low3 = idx(trits_in_block, v_low, 0);
      if (!f[(v_high << trits_in_block) | v_low]) {
         not_implicant[4 * high3 + low3 / 64] |= (1ULL << (low3 % 64));
      }
    }
  }

  for (size_t up = 0; up < (1 << (n - trits_in_block)); up++) {
    const size_t up3 = idx(n - trits_in_block, up, 0);
    for (size_t i = 0; i < 5; i++) {
      for (size_t upp = 0; upp < (1 << (trits_in_block - 1 - i)); upp++) {
        const size_t upp3 = idx(trits_in_block, upp << (i + 1), 0);
        for (size_t down = 0; down < pow3[i]; down++) {
          const size_t bit_idx_in0 = upp3 + 0 * pow3[i] + down;
          const size_t bit_idx_in1 = upp3 + 1 * pow3[i] + down;
          const size_t bit_idx_res = upp3 + 2 * pow3[i] + down;
          assert(bit_idx_in0 < 256);
          assert(bit_idx_in1 < 256);
          assert(bit_idx_res < 256);
          not_implicant[4 * up3 + bit_idx_res / 64] |=
            (((not_implicant[4 * up3 + bit_idx_in0 / 64] >> (bit_idx_in0 % 64)) & 1)
            | ((not_implicant[4 * up3 + bit_idx_in1 / 64] >> (bit_idx_in1 % 64)) & 1)) << (bit_idx_res % 64);
        }
      }
    }
  }
  for (size_t i = 0; i < n - trits_in_block; i++) {
    for (size_t up = 0; up < (1 << (n - trits_in_block - 1 - i)); up++) {
      const size_t up3 = idx(n - trits_in_block, up << (i + 1), 0);
      for (size_t down = 0; down < pow3[i]; down++) {
        not_implicant[4 * (up3 + 2 * pow3[i] + down) + 0] = not_implicant[4 * (up3 + 1 * pow3[i] + down) + 0] | not_implicant[4 * (up3 + 0 * pow3[i] + down) + 0];
        not_implicant[4 * (up3 + 2 * pow3[i] + down) + 1] = not_implicant[4 * (up3 + 1 * pow3[i] + down) + 1] | not_implicant[4 * (up3 + 0 * pow3[i] + down) + 1];
        not_implicant[4 * (up3 + 2 * pow3[i] + down) + 2] = not_implicant[4 * (up3 + 1 * pow3[i] + down) + 2] | not_implicant[4 * (up3 + 0 * pow3[i] + down) + 2];
        not_implicant[4 * (up3 + 2 * pow3[i] + down) + 3] = not_implicant[4 * (up3 + 1 * pow3[i] + down) + 3] | not_implicant[4 * (up3 + 0 * pow3[i] + down) + 3];
      }
    }
  }
  MEMORY_DONE("not_implicant");

  uint64_t mid = start_tsc();

  MEMORY_START("not_maximal", c);
  uint64_t *not_maximal = (uint64_t *)calloc(pow3[n - trits_in_block], sizeof(uint64_t) * 4);
  for (size_t up = 0; up < pow3[n - trits_in_block]; up++) {
    for (size_t i = 0; i < trits_in_block; i++) {
      for (size_t upp = 0; upp < pow3[trits_in_block - 1 - i]; upp++) {
        const size_t upp3 = upp * pow3[i + 1];
        for (size_t down = 0; down < pow3[i]; down++) {
          const size_t bit_idx_out0 = upp3 + 0 * pow3[i] + down;
          const size_t bit_idx_out1 = upp3 + 1 * pow3[i] + down;
          const size_t bit_idx_src = upp3 + 2 * pow3[i] + down;
          assert(bit_idx_out0 < 256);
          assert(bit_idx_out1 < 256);
          assert(bit_idx_src < 256);
          not_maximal[4 * up + bit_idx_out0 / 64] |=
            ((~not_implicant[4 * up + bit_idx_src / 64] >> (bit_idx_src % 64)) & 1) << (bit_idx_out0 % 64);
          not_maximal[4 * up + bit_idx_out1 / 64] |=
            ((~not_implicant[4 * up + bit_idx_src / 64] >> (bit_idx_src % 64)) & 1) << (bit_idx_out1 % 64);
        }
      }
    }
  }
  for (size_t i = 0; i < n - trits_in_block; i++) {
    for (size_t up = 0; up < pow3[n - trits_in_block - 1 - i]; up++) {
      const size_t up3 = up * pow3[i + 1];
      for (size_t down = 0; down < pow3[i]; down++) {
        not_maximal[4 * (up3 + 0 * pow3[i] + down) + 0] |= ~not_implicant[4 * (up3 + 2 * pow3[i] + down) + 0];
        not_maximal[4 * (up3 + 1 * pow3[i] + down) + 0] |= ~not_implicant[4 * (up3 + 2 * pow3[i] + down) + 0];
        not_maximal[4 * (up3 + 0 * pow3[i] + down) + 1] |= ~not_implicant[4 * (up3 + 2 * pow3[i] + down) + 1];
        not_maximal[4 * (up3 + 1 * pow3[i] + down) + 1] |= ~not_implicant[4 * (up3 + 2 * pow3[i] + down) + 1];
        not_maximal[4 * (up3 + 0 * pow3[i] + down) + 2] |= ~not_implicant[4 * (up3 + 2 * pow3[i] + down) + 2];
        not_maximal[4 * (up3 + 1 * pow3[i] + down) + 2] |= ~not_implicant[4 * (up3 + 2 * pow3[i] + down) + 2];
        not_maximal[4 * (up3 + 0 * pow3[i] + down) + 3] |= ~not_implicant[4 * (up3 + 2 * pow3[i] + down) + 3];
        not_maximal[4 * (up3 + 1 * pow3[i] + down) + 3] |= ~not_implicant[4 * (up3 + 2 * pow3[i] + down) + 3];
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
      if (!(not_implicant[i * 4 + j / 64] & (1ULL << (j % 64))) && !(not_maximal[i * 4 + j / 64] & (1ULL << (j % 64)))) {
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
    printf("%15s: %lu\n", "not_implicant", mid - start);
    printf("%15s: %lu\n", "not_maximal", end - mid);
    printf("%15s: %lu\n", "output", final - end);
  }

  return primes;
}
