#include "../header/solver_enum_arr.h"
#include "../cost.h"

static bool check_dashes_align(const size_t n, const implicant_t m1,
                               const implicant_t m2) {
  for (size_t i = 0; i < n; i++) {
    ALGO_OP(1);
    if ((m1[i] == Dash) != (m2[i] == Dash)) {
      return false;
    }
  }
  return true;
}

static bool check_minterm_difference(const size_t n, const implicant_t m1,
                                     const implicant_t m2) {
  size_t diff_bits = 0;
  for (size_t i = 0; i < n; i++) {
    ALGO_OP(1);
    if ((m1[i] == Zero) != (m2[i] == Zero)) {
      diff_bits++;
    }
  }
  return diff_bits == 1;
}

static varval_t *merge_minterms(const size_t n, const implicant_t m1,
                                const implicant_t m2) {
  varval_t *r = (varval_t *)malloc(sizeof(varval_t) * n);
  for (size_t i = 0; i < n; i++) {
    ALGO_OP(1);
    if (m1[i] == m2[i]) {
      r[i] = m1[i];
    } else {
      r[i] = Dash;
    }
  }
  return r;
}

static bool terms_eq(const size_t n, const implicant_t t1,
                     const implicant_t t2) {
  for (size_t i = 0; i < n; i++) {
    ALGO_OP(1);
    if (t1[i] != t2[i]) {
      return false;
    }
  }
  return true;
}

typedef result_t term_set_t;

static result_t get_prime_implicants(const size_t n, term_set_t terms) {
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
      if (check_dashes_align(n, m1, m2) &&
          check_minterm_difference(n, m1, m2)) {
        const implicant_t merged = merge_minterms(n, m1, m2);
        bool present = false;
        for (size_t k = 0; k < result.count; k++) {
          if (terms_eq(n, merged, result.implicants[k])) {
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
        } else {
          free(merged);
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
        if (terms_eq(n, terms.implicants[j], result.implicants[k])) {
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
      } else {
        free(terms.implicants[j]);
      }
    } else {
      free(terms.implicants[j]);
    }
  }
  if (numberOfMerges == 0) {
    return result;
  } else {
    return get_prime_implicants(n, result);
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
  for (size_t i = 0; i < c; i++) {
    if (f[i]) {
      minterms.implicants[nxt] = malloc(sizeof(varval_t) * n);
      for (size_t j = 0; j < n; j++) {
        minterms.implicants[nxt][j] = ((i >> j) & 1) ? One : Zero;
      }
      nxt++;
    }
  }
  return get_prime_implicants(n, minterms);
}
