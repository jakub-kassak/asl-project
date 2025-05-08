#include "../header/solver_u64.h"
#include <string.h>

static bool check_dashes_align(const implicant_t m1, const implicant_t m2) {
  return m1.dashes == m2.dashes;
}

static bool check_minterm_difference(const implicant_t m1,
                                     const implicant_t m2) {
  const uint64_t xr = m1.vars ^ m2.vars;
  return xr != 0 && (xr & (xr - 1)) == 0;
}

static implicant_t merge_minterms(const implicant_t m1, const implicant_t m2) {
  const uint64_t xr = m1.vars ^ m2.vars;
  return (implicant_t){.vars = m1.vars & ~xr, .dashes = m1.dashes | xr};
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

result_t solve(const size_t n, const bool *f, const bool verbose) {
  term_set_t terms[n + 1];
  memset(terms, 0, sizeof(terms));
  size_t c = 1 << n;
  for (size_t v = 0; v < c; v++) {
    if (f[v]) {
      terms[bit_count(v)].count++;
    }
  }
  for (size_t i = 0; i <= n; i++) {
    terms[i].implicants =
        (implicant_t *)malloc(sizeof(implicant_t) * terms[i].count);
  }
  size_t nxt[n + 1];
  memset(nxt, 0, sizeof(nxt));
  for (size_t v = 0; v < c; v++) {
    if (f[v]) {
      const size_t i = bit_count(v);
      terms[i].implicants[nxt[i]] = (implicant_t){.vars = v, .dashes = 0};
      nxt[i]++;
    }
  }

  term_set_t primes;
  primes.count = 0;
  size_t primes_allocated = 16;
  primes.implicants =
      (implicant_t *)malloc(sizeof(implicant_t) * primes_allocated);

  bool merged_something;

  do {
    merged_something = false;

    term_set_t merged[n + 1];
    memset(merged, 0, sizeof(merged));
    size_t merged_allocated[n + 1];
    for (size_t i = 0; i <= n; i++) {
      const size_t to_allocate = 16;
      merged_allocated[i] = to_allocate;
      merged[i].implicants = malloc(sizeof(implicant_t) * to_allocate);
    }
    bool *merges[n + 1];
    for (size_t i = 0; i <= n; i++) {
      merges[i] = (bool *)calloc(terms[i].count, sizeof(bool));
    }
    for (size_t i = 0; i < n; i++) {
      for (size_t j = 0; j < terms[i].count; j++) {
        for (size_t k = 0; k < terms[i + 1].count; k++) {
          const implicant_t m1 = terms[i].implicants[j];
          const implicant_t m2 = terms[i + 1].implicants[k];
          if (check_dashes_align(m1, m2) && check_minterm_difference(m1, m2)) {
            const implicant_t m = merge_minterms(m1, m2);
            bool present = false;
            for (size_t k = 0; k < merged[i].count; k++) {
              if (terms_eq(m, merged[i].implicants[k])) {
                present = true;
                break;
              }
            }
            if (!present) {
              if (merged_allocated[i] == merged[i].count) {
                merged_allocated[i] *= 2;
                merged[i].implicants = (implicant_t *)realloc(
                    merged[i].implicants,
                    sizeof(implicant_t) * merged_allocated[i]);
              }
              merged[i].implicants[merged[i].count] = m;
              merged[i].count++;
            }
            merged_something = true;
            merges[i][j] = true;
            merges[i + 1][k] = true;
          }
        }
      }
    }
    for (size_t i = 0; i <= n; i++) {
      for (size_t j = 0; j < terms[i].count; j++) {
        if (!merges[i][j]) {
          if (primes_allocated == primes.count) {
            primes_allocated *= 2;
            primes.implicants = (implicant_t *)realloc(
                primes.implicants, sizeof(implicant_t) * primes_allocated);
          }
          primes.implicants[primes.count] = terms[i].implicants[j];
          primes.count++;
        }
      }
    }

    for (size_t i = 0; i <= n; i++) {
      free(merges[i]);
      free(terms[i].implicants);
      terms[i] = merged[i];
    }

  } while (merged_something);

  return primes;
}
