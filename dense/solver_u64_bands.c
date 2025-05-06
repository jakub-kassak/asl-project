#include "../header/solver_u64.h"
#include "../cost.h"
#include "../memory.h"
#include "../utils/utils.h"

typedef result_t term_set_t;

/**
 * Based on `solver_u64_lattice.c`
 * 
 * Optimization: More efficient access pattern using bands of 'k dashes'.
 * 
 * Each band is of the size binom(n, k) (for each dash alignment) times 2^(n-k) (for each block of a dash alignment).
 */

static size_t **binom;
static size_t *band_start;

static void init(size_t n) {
  binom = malloc((n+1) * sizeof(size_t *));

  binom[0] = malloc(sizeof(size_t));
  binom[0][0] = 1;

  for(size_t i = 1; i < n+1; i++) {
    binom[i] = malloc((i+1) * sizeof(size_t));
    binom[i][0] = 1;
    for(size_t j = 1; j < i; j++) {
      binom[i][j] = binom[i-1][j-1] + binom[i-1][j];
    }
    binom[i][i] = 1;
  }

  band_start = malloc((n+1) * sizeof(size_t *));
  band_start[0] = 0;
  for(size_t i = 1; i < n+1; i++) {
    band_start[i] = binom[n][i-1] * (1 << (n-(i-1))) + band_start[i-1];
  }
}

size_t count(const size_t n, size_t dashes) {
  size_t c = 0;
  for(size_t i = 0; i < n; i++) c += (dashes>>i & 1);
  return c;
}

size_t idx(const size_t n, const uint64_t vars, const uint64_t dashes) {
  if (dashes == 0) {
    // Short cut for inserting.
    return vars;
  }

  size_t k = count(n, dashes);
  size_t remaining = k;
  size_t block_index = 0;
  u_int64_t body = vars;

  for (int i = n-1; i >= 0; i--) {
    if (remaining == i+1) {
      body = body >> remaining;
      break;
    }

    if ((dashes >> i) & 1) {
      size_t mask = (1<<i) - 1;
      body = (body>>1) & ~mask | body & mask;
      block_index += binom[i][remaining];
      remaining -= 1;
    }
  }

  size_t p = 1<<(n-k);
  return block_index * p + ((p-1) & body);
}

size_t block_count(int total, int dashes) {
  if (dashes > total) return 0;

  return binom[total][dashes];
}

result_t solve(const size_t n, const bool *f) {
  init(n);

  const size_t c = pow3(n);
  MEMORY_START("not_implicant", c);
  bool *not_implicant = (bool *)calloc(c, sizeof(bool));

  for (size_t v = 0; v < (1 << n); v++) {
    ALGO_OP(1);
    if (!f[v]) {
      not_implicant[idx(n, v, 0)] = true;
    }
  }

  for (int dashes = 0; dashes < n; dashes++) {
    MEMORY_MARKER("dashes");
    // Front index of dash added.
    for (int i = dashes; i < n; i++) {
      MEMORY_MARKER("i");
      // Iterate all structure with this dash position
      size_t inner_block_count = block_count(i-1, dashes-1);
      for(int bi = 0; bi < inner_block_count; bi++) {
        MEMORY_MARKER("bi");
        size_t block = block_count(i, dashes+1) + bi;
        size_t body_size = 1<<(n-1-dashes);
        
        for(int internal = 0; internal < body_size; internal++) {
          size_t bit = 1<<(i-dashes);
          size_t mask = bit-1;
          size_t split_internal = (internal & mask) | ((internal & ~mask) << 1);

          size_t dashed = band_start[dashes+1] + block*body_size + internal;        // 01-0-
          size_t zero = band_start[dashes] + bi*body_size*2 + split_internal;       // 0100-
          size_t one  = band_start[dashes] + bi*body_size*2 + split_internal + bit; // 0110-

          MEMORY_MARKER("internal");
          MEMORY_ACCESS(one);
          MEMORY_ACCESS(zero);
          MEMORY_ACCESS(dashed);
          not_implicant[dashed] = not_implicant[one] || not_implicant[zero];
        }
      }
    }
  }
  MEMORY_DONE("not_implicant");

  bool *not_maximal = (bool *)calloc(c, sizeof(bool));
  for (size_t i = 0; i < n; i++) {
    for (size_t up = 0; up < pow3(n - 1 - i); up++) {
      const size_t up3 = up * pow3(i + 1);
      for (size_t down = 0; down < pow3(i); down++) {
        ALGO_OP(1);
        if (!not_implicant[up3 + 2 * pow3(i) + down]) {
          not_maximal[up3 + 0 * pow3(i) + down] = true;
          not_maximal[up3 + 1 * pow3(i) + down] = true;
        }
      }
    }
  }
  term_set_t primes;
  primes.count = 0;
  size_t primes_allocated = 16;
  primes.implicants = (implicant_t *)malloc(sizeof(implicant_t) * primes_allocated);
  for (size_t i = 0; i < pow3(n); i++) {
    if (!not_implicant[i] && !not_maximal[i]) {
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
        primes.implicants = (implicant_t *)realloc(primes.implicants, sizeof(implicant_t) * primes_allocated);
      }
      primes.implicants[primes.count++] = (implicant_t) { .vars = vars, .dashes = dashes };
    }
  }
  return primes;
}
