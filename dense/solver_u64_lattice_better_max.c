#include "../header/solver_u64.h"
#include "../cost.h"
#include "../memory.h"
#include "../utils/utils.h"
#include "../tsc_x86.h"
#include <assert.h>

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

result_t solve(const size_t n, const bool *f) {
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
        not_implicant[up3 + 2 * pow3[i] + down] = not_implicant[up3 + 1 * pow3[i] + down] || not_implicant[up3 + 0 * pow3[i] + down];
      }
    }
  }
  MEMORY_DONE("not_implicant");

  uint64_t mid = start_tsc();

  term_set_t primes;
  primes.count = 0;
  size_t primes_allocated = 16;
  primes.implicants = (implicant_t *)malloc(sizeof(implicant_t) * primes_allocated);

  bool *not_maximal = (bool *)calloc(c, sizeof(bool));
  for (size_t v = c - 1; v != (size_t)-1; v--) {
    if (!not_implicant[v] && !not_maximal[v]) {
      uint64_t vars = 0;
      uint64_t dashes = 0;
      size_t r = v;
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

      uint64_t st_vars[4 * n];
      uint64_t st_dashes[4 * n];
      uint64_t st_undetermined[4 * n];
      size_t stp = 1;
      st_vars[0] = vars;
      st_dashes[0] = dashes;
      st_undetermined[0] = dashes;

      while (stp) {
        stp--;
        const uint64_t vars = st_vars[stp];
        const uint64_t dashes = st_dashes[stp];
        const uint64_t undetermined = st_undetermined[stp];

        assert(!(undetermined & ~dashes));

        const size_t i = idx(n, vars, dashes);
        if (not_maximal[i]) {
          continue;
        }
        if (undetermined) {
          const int tz = __builtin_ctzll(undetermined);
          const uint64_t critical = 1ULL << tz;

          // This if-statement could also just be replaced by the current
          // else-branch. The fact that it isn't is an optimization.
          if (undetermined == critical) {
            not_maximal[i] = true;
            not_maximal[i - pow3[tz]] = true;
            not_maximal[i - 2 * pow3[tz]] = true;
          }
          else
          {
            st_vars[stp] = vars;
            st_dashes[stp] = dashes;
            st_undetermined[stp] = undetermined & ~critical;
            stp++;
            st_vars[stp] = vars;
            st_dashes[stp] = dashes & ~critical;
            st_undetermined[stp] = undetermined & ~critical;
            stp++;
            st_vars[stp] = vars | critical;
            st_dashes[stp] = dashes & ~critical;
            st_undetermined[stp] = undetermined & ~critical;
            stp++;
          }
        } else {
          not_maximal[i] = true;
        }
        //assert(stp <= 4 * n);
      }
    }
  }
  MEMORY_DONE("not_maximal");

  uint64_t end = start_tsc();

  printf("%15s: %lu\n", "not_implicant", mid - start);
  printf("%15s: %lu\n", "not_maximal", end - mid);

  return primes;
}
