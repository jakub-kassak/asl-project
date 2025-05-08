#include <stdbool.h>
#include <stdlib.h>

typedef enum { Zero, One, Dash } varval_t;

typedef varval_t *implicant_t;

typedef struct {
  size_t count;
  implicant_t *implicants;
} result_t;

result_t solve(size_t n, const bool *f, const bool verbose);
