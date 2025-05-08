#include "../header/solver_u64.h"
#include "../cost.h"

static bool check_dashes_align(const implicant_t m1, const implicant_t m2) {
  ALGO_OP(1);
  return m1.dashes == m2.dashes;
}

static bool check_minterm_difference(const implicant_t m1,
                                     const implicant_t m2) {
  ALGO_OP(5);
  const uint64_t xr = m1.vars ^ m2.vars;
  return xr != 0 && (xr & (xr - 1)) == 0;
}

static implicant_t merge_minterms(const implicant_t m1, const implicant_t m2) {
  ALGO_OP(4);
  const uint64_t xr = m1.vars ^ m2.vars;
  return (implicant_t){.vars = m1.vars & ~xr, .dashes = m1.dashes | xr};
}

static bool terms_eq(const implicant_t t1, const implicant_t t2) {
  ALGO_OP(3);
  return t1.vars == t2.vars && t1.dashes == t2.dashes;
}

typedef result_t term_set_t;

static result_t get_prime_implicants(term_set_t terms) {
  size_t count_allocated = 16;
  term_set_t result;
  result.count = 0;
  result.implicants = malloc(sizeof(implicant_t) * count_allocated);
  bool *merges = (bool *)calloc(terms.count, sizeof(bool));
  size_t numberOfMerges = 0;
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
        numberOfMerges++;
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
  if (numberOfMerges == 0) {
    return result;
  } else {
    return get_prime_implicants(result);
  }
}

result_t solve(const size_t n, const bool *f, const bool verbose) {
  term_set_t minterms;
  size_t c = 1 << n;
  minterms.count = 0;
  for (size_t i = 0; i < c; i++) {
    if (f[i]) {
      minterms.count++;
    }
  }
  minterms.implicants =
      (implicant_t *)malloc(sizeof(implicant_t) * minterms.count);
  size_t nxt = 0;
  for (size_t v = 0; v < c; v++) {
    if (f[v]) {
      minterms.implicants[nxt] = (implicant_t){.vars = v, .dashes = 0};
      nxt++;
    }
  }
  return get_prime_implicants(minterms);
}
