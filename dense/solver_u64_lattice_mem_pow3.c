#include "../cost.h"
#include "../header/solver_base_like_bool.h"
#include "../memory.h"
#include "../tsc_x86.h"
#include "../utils/utils.h"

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

void solve(const size_t n, bool *const data, const bool verbose) {
  uint64_t pow3[n + 1];
  pow3[0] = 1;
  for (size_t i = 0; i < n; i++) {
    pow3[i + 1] = pow3[i] * 3;
  }

  const size_t c = pow3[n];
  MEMORY_START("not_implicant", c);

  uint64_t start = start_tsc();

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
        data[up3 + 2 * pow3[i] + down] =
            data[up3 + 1 * pow3[i] + down] &&
            data[up3 + 0 * pow3[i] + down];
      }
    }
  }
  MEMORY_DONE("not_implicant");

  uint64_t mid = start_tsc();

  MEMORY_START("not_maximal", c);
  bool *not_maximal = (bool *)calloc(c, sizeof(bool));
  for (size_t i = 0; i < n; i++) {
    MEMORY_MARKER("i");
    for (size_t up = 0; up < pow3[n - 1 - i]; up++) {
      MEMORY_MARKER("up");
      const size_t up3 = up * pow3[i + 1];
      for (size_t down = 0; down < pow3[i]; down++) {
        ALGO_OP(1);
        MEMORY_MARKER("down");
        MEMORY_ACCESS(up3 + 2 * pow3[i] + down);
        MEMORY_ACCESS(up3 + 1 * pow3[i] + down);
        MEMORY_ACCESS(up3 + 0 * pow3[i] + down);
        if (data[up3 + 2 * pow3[i] + down]) {
          data[up3 + 0 * pow3[i] + down] = false;
          data[up3 + 1 * pow3[i] + down] = false;
        }
      }
    }
  }
  MEMORY_DONE("not_maximal");

  uint64_t end = start_tsc();

  if (verbose) {
    printf("%15s: %lu\n", "not_implicant", mid - start);
    printf("%15s: %lu\n", "not_maximal", end - mid);
  }
}
