#include "../header/solver_u32_lattice_bits.h"
#include "../cost.h"

typedef result_t term_set_t;

static inline size_t idx(const size_t n, const uint64_t vars,
                         const uint64_t dashes) {
  size_t res = 0;
  size_t p = 1;
  for (size_t i = 0; i < n; i++) {
    // ALGO_OP(7); // Ignore (_ & 1)
    const size_t d = ((vars >> i) & 1) + 2 * ((dashes >> i) & 1);
    res += p * d;
    p *= 3;
  }
  return res;
}

static inline void set(uint64_t *arr, size_t i, uint64_t val) {
  ALGO_OP(7);
  size_t id = i / 64;
  size_t offset = i % 64;
  arr[id] &= ~(1ULL << offset);
  arr[id] |= val << offset;
}

static inline uint64_t get(uint64_t *arr, size_t i) {
  ALGO_OP(4);
  size_t id = i / 64;
  size_t offset = i % 64;
  return 1 & (arr[id] >> offset);
}

result_t solve(const size_t n, const bool f[], uint64_t not_implicant[]) {
  uint64_t pow3[n + 1];
  pow3[0] = 1;
  for (size_t i = 0; i < n; i++) {
    pow3[i + 1] = 3 * pow3[i];
  }

  for (size_t v = 0; v < (1 << n); v++) {
    ALGO_OP(1);
    if (!f[v]) {
      set(not_implicant, idx(n, v, 0), 1);
    }
  }
  for (size_t i = 0; i < n; i++) {
    for (size_t up = 0; up < (1 << (n - 1 - i)); up++) {
      const size_t up3 = idx(n, up << (i + 1), 0);
      for (size_t down = 0; down < pow3[i]; down++) {
        ALGO_OP(1);
        uint64_t parent1 = get(not_implicant, up3 + 1 * pow3[i] + down);
        uint64_t parent2 = get(not_implicant, up3 + 0 * pow3[i] + down);
        set(not_implicant, up3 + 2 * pow3[i] + down, parent1 | parent2);
      }
    }
  }

  for (size_t size = 1; size < pow3[n]; size *= 3) {
    for (size_t block = 0; block < pow3[n - 1] / size; block++) {
      for (size_t offset = 0; offset < size; offset++) {
        size_t id1 = 3 * size * block + offset;
        size_t id2 = 3 * size * block + size + offset;
        size_t id3 = 3 * size * block + 2 * size + offset;

        if (!get(not_implicant, id3)) {
          set(not_implicant, id1, 1);
          set(not_implicant, id2, 1);
        }
      }
    }
  }

  term_set_t primes;
  primes.count = 0;
  size_t primes_allocated = 16;
  primes.implicants =
      (implicant_t *)malloc(sizeof(implicant_t) * primes_allocated);
  for (size_t i = 0; i < pow3[n]; i++) {
    if (!get(not_implicant, i)) {
      uint64_t vars = 0;
      uint64_t dashes = 0;
      size_t r = i;
      for (size_t j = 0; j < n; j++) {
        ALGO_OP(6);
        const size_t d = r % 3;
        r /= 3;
        vars |= (uint64_t)(d == 1) << j;
        dashes |= (uint64_t)(d / 2) << j;
      }
      if (primes_allocated == primes.count) {
        primes_allocated *= 2;
        primes.implicants = (implicant_t *)realloc(
            primes.implicants, sizeof(implicant_t) * primes_allocated);
      }
      primes.implicants[primes.count++] =
          (implicant_t){.vars = vars, .dashes = dashes};
    }
  }
  return primes;
}
