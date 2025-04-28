#include "solver_u64.h"

static bool check_dashes_align(const implicant_t m1, const implicant_t m2) {
  return m1.dashes == m2.dashes;
}

static bool check_minterm_difference(const implicant_t m1, const implicant_t m2) {
  const uint64_t xr = m1.vars ^ m2.vars;
  return xr != 0 && (xr & (xr - 1)) == 0;
}

static implicant_t merge_minterms(const implicant_t m1, const implicant_t m2) {
  const uint64_t xr = m1.vars ^ m2.vars;
  return (implicant_t) {
    .vars = m1.vars & ~xr,
    .dashes = m1.dashes | xr
  };
}

static bool terms_eq(const implicant_t t1, const implicant_t t2) {
  return t1.vars == t2.vars && t1.dashes == t2.dashes;
}

typedef result_t term_set_t;

static size_t bit_count(uint64_t v) {
  size_t c = 0;
  while (v) {
    c += v & 1;
    v >>= 1;
  }
  return c;
}

size_t pow3(size_t n) {
  size_t res = 1;
  while (n--) {
    res *= 3;
  }
  return res;
}

size_t idx(const size_t n, const uint64_t vars, const uint64_t dashes) {
  size_t res = 0;
  size_t p = 1;
  for (size_t i = 0; i < n; i++) {
    const size_t d = ((vars >> i) & 1) + 2 * ((dashes >> i) & 1);
    res += p * d;
    p *= 3;
  }
  return res;
}

result_t solve(const size_t n, const bool *f) {
  const size_t c = pow3(n);
  bool *not_implicant = (bool *)calloc(c, sizeof(bool));
  for (size_t v = 0; v < (1 << n); v++) {
    if (!f[v]) {
      not_implicant[idx(n, v, 0)] = true;
    }
  }
  for (size_t i = 0; i < n; i++) {
    for (size_t up = 0; up < (1 << (n - 1 - i)); up++) {
      const size_t up3 = idx(n, up << (i + 1), 0);
      for (size_t down = 0; down < pow3(i); down++) {
        not_implicant[up3 + 2 * pow3(i) + down] = not_implicant[up3 + 1 * pow3(i) + down] || not_implicant[up3 + 0 * pow3(i) + down];
      }
    }
  }
  bool *not_maximal = (bool *)calloc(c, sizeof(bool));
  for (size_t i = 0; i < n; i++) {
    for (size_t up = 0; up < pow3(n - 1 - i); up++) {
      const size_t up3 = up * pow3(i + 1);
      for (size_t down = 0; down < pow3(i); down++) {
        if (!not_implicant[up3 + 2 * pow3(i) + down]) {
          not_maximal[up3 + 0 * pow3(i) + down] = true;
          not_maximal[up3 + 1 * pow3(i) + down] = true;
        }
      }
    }
  }
  term_set_t primes;
  primes.count = 0;
  size_t primes_allocated = 16;
  primes.implicants = (implicant_t *)malloc(sizeof(implicant_t) * primes_allocated);
  for (size_t i = 0; i < pow3(n); i++) {
    if (!not_implicant[i] && !not_maximal[i]) {
      uint64_t vars = 0;
      uint64_t dashes = 0;
      size_t r = i;
      for (size_t j = 0; j < n; j++) {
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
  return primes;
}
