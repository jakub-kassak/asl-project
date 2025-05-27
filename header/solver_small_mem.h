#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>

// precondition: `data` points to 3 * 2 ^ n bits
void solve(size_t n, uint8_t *input, uint8_t *output, bool verbose,
           FILE *stream);

static size_t *band_start;

/// Initializes band_start` (see their documentation) for backward 
/// compatibility with merge kernels
static void init_precomp_arrays(size_t n) {
  band_start = (size_t *)malloc((n + 2) * sizeof(size_t));
  for (size_t i = 0; i <= n + 1; i++) {
    band_start[i] = 0;
  }
}
