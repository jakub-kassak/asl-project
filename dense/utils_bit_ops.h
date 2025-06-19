#ifndef DENSE_UTILS_BIT_OPS_H
#define DENSE_UTILS_BIT_OPS_H

#include "types.h"
#include "../cost.h"

/**
 * Precondition: `i` is a power of two <= 256
 *
 * Returns a 256-bit mask where exactly the first `i` bits are set to 1
 */
static inline vec mask256(const u64 i) {
  const u64 A[3][4] __attribute__((aligned(32))) = {
      {UINT64_MAX, 0, 0, 0},
      {UINT64_MAX, UINT64_MAX, 0, 0},
      {UINT64_MAX, UINT64_MAX, UINT64_MAX, UINT64_MAX},
  };
  if (i == 128) {
    return _mm256_loadu_si256((const __m256i *)&A[1][0]);
  } else if (i == 256) {
    return _mm256_loadu_si256((const __m256i *)&A[2][0]);
  }

  const vec a = _mm256_loadu_si256((const __m256i *)&A[0][0]);
  SUPPORT_OP(256);
  const vec c = _mm256_srli_epi64(a, 64 - i);
  return c;
}

/**
 * Precondition: `value` is non-zero only on the `n` least significant bits
 *
 * Returns the number of bits set to 1 in `value`
 */
static inline size_t count(const size_t n, const uint64_t value) {
  size_t c = 0;
  for (size_t i = 0; i < n; i++) {
    c += (value >> i & 1);
  }
  return c;
}

#endif // DENSE_UTILS_BIT_OPS_H
