#include "../header/solver_u64.h"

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

result_t solve(const size_t n, const bool *f, const bool verbose) {
  term_set_t terms;
  size_t c = 1 << n;
  terms.count = 0;
  for (size_t i = 0; i < c; i++) {
    if (f[i]) {
      terms.count++;
    }
  }
  terms.implicants = (implicant_t *)malloc(sizeof(implicant_t) * terms.count);
  size_t nxt = 0;
  for (size_t v = 0; v < c; v++) {
    if (f[v]) {
      terms.implicants[nxt] = (implicant_t){.vars = v, .dashes = 0};
      nxt++;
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

    term_set_t merged;
    merged.count = 0;
    size_t merged_allocated = 16;
    merged.implicants = malloc(sizeof(implicant_t) * merged_allocated);
    bool *merges = (bool *)calloc(terms.count, sizeof(bool));
    for (size_t i = 0; i < terms.count; i++) {
      for (size_t j = i + 1; j < terms.count; j++) {
        const implicant_t m1 = terms.implicants[i];
        const implicant_t m2 = terms.implicants[j];
        if (check_dashes_align(m1, m2) && check_minterm_difference(m1, m2)) {
          const implicant_t m = merge_minterms(m1, m2);
          bool present = false;
          for (size_t k = 0; k < merged.count; k++) {
            if (terms_eq(m, merged.implicants[k])) {
              present = true;
              break;
            }
          }
          if (!present) {
            if (merged_allocated == merged.count) {
              merged_allocated *= 2;
              merged.implicants = (implicant_t *)realloc(
                  merged.implicants, sizeof(implicant_t) * merged_allocated);
            }
            merged.implicants[merged.count] = m;
            merged.count++;
          }
          merged_something = true;
          merges[i] = true;
          merges[j] = true;
        }
      }
    }
    for (size_t j = 0; j < terms.count; j++) {
      if (!merges[j]) {
        if (primes_allocated == primes.count) {
          primes_allocated *= 2;
          primes.implicants = (implicant_t *)realloc(
              primes.implicants, sizeof(implicant_t) * primes_allocated);
        }
        primes.implicants[primes.count] = terms.implicants[j];
        primes.count++;
      }
    }

    free(merges);
    free(terms.implicants);
    terms = merged;

  } while (merged_something);

  return primes;
}
