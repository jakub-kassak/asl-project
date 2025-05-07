#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

typedef struct {
  uint32_t vars;
  uint32_t dashes;
} implicant_t;

typedef struct {
  size_t count;
  implicant_t *implicants;
} result_t;

result_t solve(size_t n, const bool *f, uint64_t *not_implicant,
               uint64_t *not_maximal);
