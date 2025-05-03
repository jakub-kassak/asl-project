#include <stddef.h>
#include <stdint.h>

static inline size_t pow3(size_t e) {
  uint64_t ret = 1;
  uint64_t cur = 3;
  while (e) {
    if (e & 1) {
      // ALGO_OP(1);
      ret = ret * cur;
    }
    // ALGO_OP(2);
    e >>= 1;
    cur = cur * cur;
  }
  return ret;
}
