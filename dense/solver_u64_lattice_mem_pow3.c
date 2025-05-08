#include "../cost.h"
#include "../header/solver_u64.h"
#include "../memory.h"
#include "../tsc_x86.h"
#include "../utils/utils.h"

typedef result_t term_set_t;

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

  const size_t c = pow3[n];
  MEMORY_START("not_implicant", c);
  bool *not_implicant = (bool *)calloc(c, sizeof(bool));

  uint64_t start = start_tsc();

  for (size_t v = 0; v < (1 << n); v++) {
    ALGO_OP(1);
    if (!f[v]) {
      not_implicant[idx(n, v, 0)] = true;
    }
  }
  for (size_t i = 0; i < n; i++) {
    MEMORY_MARKER("n");
    for (size_t up = 0; up < (1 << (n - 1 - i)); up++) {
      const size_t up3 = idx(n, up << (i + 1), 0);
      MEMORY_MARKER("up");
      for (size_t down = 0; down < pow3[i]; down++) {
        ALGO_OP(1);
        MEMORY_MARKER("down");
        MEMORY_ACCESS(up3 + 2 * pow3[i] + down);
        MEMORY_ACCESS(up3 + 1 * pow3[i] + down);
        MEMORY_ACCESS(up3 + 0 * pow3[i] + down);
        not_implicant[up3 + 2 * pow3[i] + down] =
            not_implicant[up3 + 1 * pow3[i] + down] ||
            not_implicant[up3 + 0 * pow3[i] + down];
      }
    }
  }
  MEMORY_DONE("not_implicant");

  uint64_t mid = start_tsc();

  MEMORY_START("not_maximal", c);
  bool *not_maximal = (bool *)calloc(c, sizeof(bool));
  for (size_t i = 0; i < n; i++) {
    MEMORY_MARKER("i");
    for (size_t up = 0; up < pow3[n - 1 - i]; up++) {
      MEMORY_MARKER("up");
      const size_t up3 = up * pow3[i + 1];
      for (size_t down = 0; down < pow3[i]; down++) {
        ALGO_OP(1);
        MEMORY_MARKER("down");
        MEMORY_ACCESS(up3 + 2 * pow3[i] + down);
        MEMORY_ACCESS(up3 + 1 * pow3[i] + down);
        MEMORY_ACCESS(up3 + 0 * pow3[i] + down);
        if (!not_implicant[up3 + 2 * pow3[i] + down]) {
          not_maximal[up3 + 0 * pow3[i] + down] = true;
          not_maximal[up3 + 1 * pow3[i] + down] = true;
        }
      }
    }
  }
  MEMORY_DONE("not_maximal");

  uint64_t end = start_tsc();

  term_set_t primes;
  primes.count = 0;
  size_t primes_allocated = 16;
  primes.implicants =
      (implicant_t *)malloc(sizeof(implicant_t) * primes_allocated);
  for (size_t i = 0; i < pow3[n]; i++) {
    if (!not_implicant[i] && !not_maximal[i]) {
      uint64_t vars = 0;
      uint64_t dashes = 0;
      size_t r = i;
      for (size_t j = 0; j < n; j++) {
        ALGO_OP(6);
        const size_t d = r % 3;
        r /= 3;
        vars |= (uint64_t)(d == 1) << j;
        dashes |= (uint64_t)(d / 2) << j;
      }
      if (primes_allocated == primes.count) {
        primes_allocated *= 2;
        primes.implicants = (implicant_t *)realloc(
            primes.implicants, sizeof(implicant_t) * primes_allocated);
      }
      primes.implicants[primes.count++] =
          (implicant_t){.vars = vars, .dashes = dashes};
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
