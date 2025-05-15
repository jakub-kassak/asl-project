#include <stdbool.h>
#include <stdlib.h>
#include <stdint.h>

__attribute__((unused))
static const size_t trits_in_block = 5;

// precondition: n >= 5 && `data` points to 3 ^ (n - trits_in_block) `uint64_t`s
void solve(size_t n, uint64_t *data, bool verbose);
