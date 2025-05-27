#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>

// precondition: `data` points to 3 ^ n bits
void solve(size_t n, uint8_t *input, uint8_t *output, bool verbose,
           FILE *stream);

/**
 * After initializing for input size `n`:
 * Array of `n + 1` arrays.
 * For 0 <= i <= n, `binom[i]` is an array of `i + 1` integers, where
 * `binom[i][j]` is equal to the binomial coefficient `i` over `j`.
 */
static size_t **binom;
/**
 * After initializing for input size `n`:
 * Array of `n + 2` integers. `band_start[i]` is the total number of
 * implicants with fewer than `i` dashes. For i <= n, it is the index of
 * the first implicant with `i` dashes. For i = n + 1, it is the index one
 * past the last implicant.
 */
static size_t *band_start;

/// Initializes `binom` and `band_start` (see their documentation)
static void init_precomp_arrays(size_t n) {
  binom = (size_t **)malloc((n + 1) * sizeof(size_t *));

  for (size_t i = 0; i < n + 1; i++) {
    binom[i] = (size_t *)malloc((i + 1) * sizeof(size_t));
    binom[i][0] = 1;
    for (size_t j = 1; j < i; j++) {
      binom[i][j] = binom[i - 1][j - 1] + binom[i - 1][j];
    }
    binom[i][i] = 1;
  }

  band_start = (size_t *)malloc((n + 2) * sizeof(size_t));
  band_start[0] = 0;
  for (size_t i = 1; i <= n + 1; i++) {
    band_start[i] = binom[n][i - 1] * (1 << (n - (i - 1))) + band_start[i - 1];
  }
}
