#ifndef DENSE_UTILS_PRINT_H
#define DENSE_UTILS_PRINT_H

#include <stdio.h>

#include "types.h"
#include "utils_bit_access.h"

static inline void print_bin(const u64 x, const char *const name) {
  printf("%s ", name);
  for (int i = 0; i < 64; i++) {
    printf(" %ld,", (x >> i) & 1);
  }
  printf("\n");
}


static void print_dash_pattern(const u64 n, const u64 dash_pattern) {
  for (int i = n - 1; i >= 0; i--) {
    if (dash_pattern >> i & 1) {
      printf("-");
    } else {
      printf("x");
    }
  }
  printf("\n");
}

static void print_implicant(const u64 n, const u64 dashes, const u64 body) {
  for (int i = n - 1; i >= 0; i--) {
    if (dashes >> i & 1) {
      printf("-");
    } else if (body >> i & 1) {
      printf("1");
    } else {
      printf("0");
    }
  }
  printf("\n");
}

/// Prints all implicants in a block.
/// The block can have up to `block_size` implicants -- the first `block_size`
/// bits are inspected and the implicant printed for each bit that is 1
static void print_block_implicants(const u64 block_size, const u8 *const block, const u64 dash_pattern, const u64 n) {
  for (int i = 0; i < block_size; i++) {
    if (get_bit(block, i)) {
      u64 body = i;
      for (int j = 0; j < n; j++) {
        if (dash_pattern >> j & 1) {
          const size_t mask = (1ULL << j) - 1;

          body = (body & mask) | ((body & ~mask) << 1);
        }
      }
      printf("Implicant: ");
      print_implicant(n, dash_pattern, body);
      continue;
    }
  }
}

static void print_array(const u8 *const arr, const size_t size) {
  for (size_t i = 0; i < size; i++) {
    if (!get_bit(arr, i))
      continue;
    for (size_t j = 0; j < 4; j++) {
      printf("%ld", i >> (3 - j) & 1);
    }
    printf(": | ");
    if (get_bit(arr, i))
      printf("1");
    else
      printf("0");
    printf("\n");
  }
  printf("\n");
}

#endif // DENSE_UTILS_PRINT_H
