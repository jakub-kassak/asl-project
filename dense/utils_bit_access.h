#ifndef DENSE_UTILS_BIT_ACCESS_H
#define DENSE_UTILS_BIT_ACCESS_H

#include <stdlib.h>

#include "../cost.h"

#define addr(arr, i) (((uint64_t *)((size_t)(arr) + ((i) / 8))))

/// Returns bit at index `i` if `arr` is interpreted as
/// an array storing 8 bits in each byte
///
/// Complementary to `set_bit`
static inline bool get_bit(const uint8_t *const arr, const size_t i) {
  SUPPORT_OP(4);
  size_t id = i / 8;
  size_t offset = i % 8;
  return 1 & (arr[id] >> offset);
}

/// Sets bit at index `i` to `val` if `arr` is interpreted as an array
/// storing 8 bits in each byte
///
/// Complementary to `get_bit`
static inline void set_bit(uint8_t *const arr, const size_t i, const bool val) {
  SUPPORT_OP(7);
  size_t id = i / 8;
  size_t offset = i % 8;
  arr[id] &= ~(1 << offset);
  arr[id] |= val << offset;
}

#endif // DENSE_UTILS_BIT_ACCESS_H
