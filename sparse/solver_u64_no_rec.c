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

  bool merged_something;

  do {
    merged_something = false;

    size_t count_allocated = 16;
    term_set_t result;
    result.count = 0;
    result.implicants = malloc(sizeof(implicant_t) * count_allocated);
    bool *merges = (bool *)calloc(terms.count, sizeof(bool));
    for (size_t i = 0; i < terms.count; i++) {
      for (size_t j = i + 1; j < terms.count; j++) {
        const implicant_t m1 = terms.implicants[i];
        const implicant_t m2 = terms.implicants[j];
        if (check_dashes_align(m1, m2) && check_minterm_difference(m1, m2)) {
          const implicant_t merged = merge_minterms(m1, m2);
          bool present = false;
          for (size_t k = 0; k < result.count; k++) {
            if (terms_eq(merged, result.implicants[k])) {
              present = true;
              break;
            }
          }
          if (!present) {
            if (count_allocated == result.count) {
              count_allocated *= 2;
              result.implicants = (implicant_t *)realloc(
                  result.implicants, sizeof(implicant_t) * count_allocated);
            }
            result.implicants[result.count] = merged;
            result.count++;
          }
          merged_something = true;
          merges[i] = true;
          merges[j] = true;
        }
      }
    }
    for (size_t j = 0; j < terms.count; j++) {
      if (!merges[j]) {
        bool present = false;
        for (size_t k = 0; k < result.count; k++) {
          if (terms_eq(terms.implicants[j], result.implicants[k])) {
            present = true;
            break;
          }
        }
        if (!present) {
          if (count_allocated == result.count) {
            count_allocated *= 2;
            result.implicants = (implicant_t *)realloc(
                result.implicants, sizeof(implicant_t) * count_allocated);
          }
          result.implicants[result.count] = terms.implicants[j];
          result.count++;
        }
      }
    }

    free(terms.implicants);
    terms = result;

  } while (merged_something);

  return terms;
}
