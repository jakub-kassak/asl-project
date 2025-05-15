#include "../cost.h"
#include "../header/solver_u32_lattice_bits.h"
#include "../memory.h"
#include "../utils/utils.h"
#include <immintrin.h>

typedef uint8_t u8;
typedef uint64_t u64;
typedef uint32_t u32;
typedef __m256i vec;
typedef result_t term_set_t;

#define addr(arr, i) (((uint64_t *)((size_t)(arr) + ((i) / 8))))
#define acc8(arr, i) *addr(arr, i)
#define pext(a, mask)                                                          \
  = ((uint64_t)_pext_u64((unsigned long long)(a), (unsigned long long)(mask)))

static inline uint64_t min(uint64_t a, uint64_t b) { return (a < b) ? a : b; }
/**
 * Based on `solver_u64_bands.c`
 *
 * Optimization: Using bit ops to parallelise the term merging for low indices
 * of leading dash.
 *
 * Each band is of the size binom(n, k) (for each dash alignment) times 2^(n-k)
 * (for each block of a dash alignment).
 */

size_t inv_block_idx(int n, int k, size_t index);

const u64 b_msk[] = {
    0b0101010101010101010101010101010101010101010101010101010101010101ULL,
    0b0011001100110011001100110011001100110011001100110011001100110011ULL,
    0b0000111100001111000011110000111100001111000011110000111100001111ULL,
    0b0000000011111111000000001111111100000000111111110000000011111111ULL,
    0b0000000000000000111111111111111100000000000000001111111111111111ULL,
};

static size_t **binom;
static size_t *band_start;

static void init(size_t n) {
  binom = malloc((n + 1) * sizeof(size_t *));

  binom[0] = malloc(sizeof(size_t));
  binom[0][0] = 1;

  for (size_t i = 1; i < n + 1; i++) {
    binom[i] = malloc((i + 1) * sizeof(size_t));
    binom[i][0] = 1;
    for (size_t j = 1; j < i; j++) {
      binom[i][j] = binom[i - 1][j - 1] + binom[i - 1][j];
    }
    binom[i][i] = 1;
  }

  band_start = malloc((n + 2) * sizeof(size_t *));
  band_start[0] = 0;
  for (size_t i = 1; i < n + 1; i++) {
    band_start[i] = binom[n][i - 1] * (1 << (n - (i - 1))) + band_start[i - 1];
  }
  band_start[n + 1] = band_start[n] + 1;
}

static inline void set(u64 *arr, size_t i, uint64_t val) {
  ALGO_OP(7);
  size_t id = i / 64;
  size_t offset = i % 64;
  arr[id] &= ~(1ULL << offset);
  arr[id] |= val << offset;
}

static inline void set1(u64 *arr, size_t i) {
  ALGO_OP(4);
  arr[i / 64] |= 1ULL << i % 64;
}

static inline u64 get(uint64_t *arr, size_t i) {
  ALGO_OP(4);
  size_t id = i / 64;
  size_t offset = i % 64;
  return 1 & (arr[id] >> offset);
}

size_t count(const size_t n, size_t dashes) {
  size_t c = 0;
  for (size_t i = 0; i < n; i++)
    c += (dashes >> i & 1);
  return c;
}

size_t idx(const size_t n, const u64 vars, const uint64_t dashes) {
  if (dashes == 0) {
    // Short cut for inserting.
    return vars;
  }

  size_t k = count(n, dashes);
  size_t remaining = k;
  size_t block_index = 0;
  u64 body = vars;

  for (int i = n - 1; i >= 0; i--) {
    if (remaining == i + 1) {
      body = body >> remaining;
      break;
    }

    if ((dashes >> i) & 1) {
      size_t mask = (1 << i) - 1;
      body = (body >> 1) & ~mask | body & mask;
      block_index += binom[i][remaining];
      remaining -= 1;
    }
  }

  size_t p = 1 << (n - k);
  return block_index * p + ((p - 1) & body);
}

implicant_t inv_idx(int n, int k, size_t index) {
  size_t body_size = 1 << (n - k);
  size_t dashes = inv_block_idx(n, k, index / body_size);
  size_t body = index % body_size;

  for (int i = 0; i < n; i++) {
    if (dashes >> i & 1) {
      size_t mask = (1 << i) - 1;

      body = (body & mask) | ((body & ~mask) << 1);
    }
  }

  return (implicant_t){.dashes = dashes, .vars = body};
}

size_t block_idx(int n, u64 dashes) {
  size_t index = 0;
  size_t k = count(n, dashes);

  for (int i = n - 1; i >= 0; i--) {
    if (k == i + 1) {
      break;
    }

    SUPPORT_OP(1);
    if ((dashes >> i) & 1) {
      SUPPORT_OP(1);
      index += binom[i][k];
      k -= 1;
    }
  }

  return index;
}

size_t inv_block_idx(int n, int k, size_t index) {
  if (k == 0)
    return 0;
  if (k == n)
    return (1 << n) - 1;

  if (binom[n - 1][k] <= index) {
    SUPPORT_OP(2);
    return (1 << (n - 1)) +
           inv_block_idx(n - 1, k - 1, index - binom[n - 1][k]);
  } else {
    SUPPORT_OP(1);
    return inv_block_idx(n - 1, k, index);
  }
}

// Returns the next smallest dash:
// 0--00-0, 0b10  => 0b10
// 0--00-0, 0b100 => 0b1000
size_t next_dash(size_t dashes, int index) {
  while (index < 32 && !(dashes & (1 << index)))
    index += 1;
  return index;
}

static inline size_t block_count(int total, int dashes) {
  if (dashes > total)
    return 0;
  return binom[total][dashes];
}

void print_implicant(implicant_t imp, int n) {
  for (int i = n - 1; i >= 0; --i) {
    u64 mask = 1ULL << i;
    if (imp.dashes & mask) {
      printf("-");
    } else if (imp.vars & mask) {
      printf("1");
    } else {
      printf("0");
    }
  }
}

void print_bin(u64 val) {
  for (int i = 63; i >= 0; i--) {
    printf("%d", (int)((val >> i) & 1));
  }
  printf("\n");
}

void print_as_hex_bytes(u64 val, char *name) {
  printf("%s: ", name);
  for (int i = 0; i < 8; i++) {
    printf("0x%02llX ", (val >> (i * 8)) & 0xFFULL);
  }
  printf("\n");
}

static inline void merge_bit1(u64 dash_n, u64 bi, u64 body_sz, u64 block,
                              u8 *not_imp, size_t bit_pow) {
  u64 bit = 1L << bit_pow;
  if (body_sz < 32) {
    // load
    size_t prev_id = band_start[dash_n] + bi * body_sz * 2; // 0100-
    u64 vals = acc8(not_imp, prev_id);

    // compute
    u64 dashed_holed =
        (vals & b_msk[bit_pow]) | ((vals & ~b_msk[bit_pow]) >> bit);
    u64 mask = (1l << body_sz) - 1;
    u64 dashed = _pext_u64(dashed_holed, b_msk[bit_pow]);
    dashed &= mask;

    // store
    size_t curr_id = band_start[dash_n + 1] + block * body_sz; // 01-0-
    acc8(not_imp, curr_id) &= ~(mask << curr_id % 8);
    acc8(not_imp, curr_id) |= dashed << curr_id % 8;
    return;
  }
  for (u64 internal = 0; internal < body_sz; internal += 32) {
    // load
    size_t prev_id =
        band_start[dash_n] + bi * body_sz * 2 + 2 * internal; // 0100-
    u64 vals = acc8(not_imp, prev_id);

    // compute
    u64 dashed_holed =
        (vals & b_msk[bit_pow]) | ((vals & ~b_msk[bit_pow]) >> bit);
    u64 dashed = _pext_u64(dashed_holed, b_msk[bit_pow]);

    // store
    size_t curr_id =
        band_start[dash_n + 1] + block * body_sz + internal; // 01-0-
    u64 x = acc8(not_imp, curr_id);
    acc8(not_imp, curr_id) |= dashed;
    u64 y = acc8(not_imp, curr_id);
    // if (x != y && bit_pow == 3) {
    printf("merge_bit1: %zu - %lu\n", bit_pow, internal);
    printf("curr_id: %zu\n", curr_id);
    printf("prev_id: %zu\n", prev_id);
    print_as_hex_bytes(vals, "vals");
    print_as_hex_bytes(x, "x   ");
    print_as_hex_bytes(y, "y   ");
    continue;
    // }
  }
}

static inline void reduce_bit1(u64 dash_n, u64 bi, uint64_t body_sz, u64 block,
                               u64 *not_imp, u64 *not_max, size_t bit_pow) {
  for (u64 internal = 0; internal < body_sz; internal += 32) {
    // load
    u64 mask_sz = min(32, body_sz - internal);
    u64 curr_id = band_start[dash_n] + bi * body_sz + internal; // 01-0-
    u64 dashes = acc8(not_imp, curr_id) >> (curr_id % 8);
    u64 dashes_masked = dashes & ((1l << mask_sz) - 1);

    // compute
    u64 dep = _pdep_u64(dashes, b_msk[bit_pow]);
    u64 dep2 = dep | (dep << (1l << bit_pow));
    u64 mask = mask_sz < 32 ? (1UL << (mask_sz * 2)) - 1 : UINT64_MAX;
    u64 dep3 = ~dep2 & mask;

    // store
    size_t prev_id =
        band_start[dash_n - 1] + block * body_sz * 2 + 2 * internal; // 0100-
    acc8(not_max, prev_id) |= dep3 << prev_id % 8;
  }
}

static inline vec mask256(u64 i) {
  const u64 A[2][4] = {
      {UINT64_MAX, 0, 0, 0},
      {UINT64_MAX, UINT64_MAX, 0, 0},
  };
  if (i == 128) {
    return _mm256_loadu_si256((const __m256i *)&A[1][0]);
  } else if (i == 256) {
    return _mm256_set1_epi64x(UINT64_MAX);
  }
  if (i == 256) {
    printf("mask256: 256\n");
  }
  u64 bit = (64 - i) % 64;

  vec a = _mm256_loadu_si256((const __m256i *)&A[0][0]);
  vec c = _mm256_srli_epi64(a, bit);
  return c;
}

void print_m256i(__m256i var) {
  u8 *arr = (u8 *)&var;
  printf("[%d %d %d %d | %d %d %d %d | %d %d %d %d | %d %d %d %d] "
         "[%d %d %d %d | %d %d %d %d | %d %d %d %d | %d %d %d %d]\n",
         arr[0], arr[1], arr[2], arr[3], arr[4], arr[5], arr[6], arr[7], arr[8],
         arr[9], arr[10], arr[11], arr[12], arr[13], arr[14], arr[15], arr[16],
         arr[17], arr[18], arr[19], arr[20], arr[21], arr[22], arr[23], arr[24],
         arr[25], arr[26], arr[27], arr[28], arr[29], arr[30], arr[31]);
}

// print_m256i_2 is a helper function to print the contents of a __m256i
// variable + var name
void print_m256i_2(__m256i var, const char *name) {
  u8 *arr = (u8 *)&var;
  printf("%s: [%d %d %d %d | %d %d %d %d | %d %d %d %d | %d %d %d %d] "
         "[%d %d %d %d | %d %d %d %d | %d %d %d %d | %d %d %d %d]\n",
         name, arr[0], arr[1], arr[2], arr[3], arr[4], arr[5], arr[6], arr[7],
         arr[8], arr[9], arr[10], arr[11], arr[12], arr[13], arr[14], arr[15],
         arr[16], arr[17], arr[18], arr[19], arr[20], arr[21], arr[22], arr[23],
         arr[24], arr[25], arr[26], arr[27], arr[28], arr[29], arr[30],
         arr[31]);
}

void print_m256i_hex(__m256i var, const char *name) {
  u8 *arr = (u8 *)&var;
  printf("%s: [0x%02X 0x%02X 0x%02X 0x%02X | 0x%02X 0x%02X 0x%02X 0x%02X | "
         "0x%02X 0x%02X 0x%02X 0x%02X | 0x%02X 0x%02X 0x%02X 0x%02X] "
         "[0x%02X 0x%02X 0x%02X 0x%02X | 0x%02X 0x%02X 0x%02X 0x%02X | 0x%02X "
         "0x%02X 0x%02X 0x%02X | 0x%02X 0x%02X 0x%02X 0x%02X]\n",
         name, arr[0], arr[1], arr[2], arr[3], arr[4], arr[5], arr[6], arr[7],
         arr[8], arr[9], arr[10], arr[11], arr[12], arr[13], arr[14], arr[15],
         arr[16], arr[17], arr[18], arr[19], arr[20], arr[21], arr[22], arr[23],
         arr[24], arr[25], arr[26], arr[27], arr[28], arr[29], arr[30],
         arr[31]);
}

static inline void merge_bit3(u64 dash_n, u64 bi, u64 body_sz, u64 block,
                              u8 *not_imp, size_t bit_pow) {
  const vec mask3 = _mm256_setr_epi8(
      0x00, 0xFF, 0x00, 0xFF, 0x00, 0xFF, 0x00, 0xFF, 0x00, 0xFF, 0x00, 0xFF,
      0x00, 0xFF, 0x00, 0xFF, 0x00, 0xFF, 0x00, 0xFF, 0x00, 0xFF, 0x00, 0xFF,
      0x00, 0xFF, 0x00, 0xFF, 0x00, 0xFF, 0x00, 0xFF);
  const vec mask4 = _mm256_setr_epi8(
      0x00, 0x00, 0xFF, 0xFF, 0x00, 0x00, 0xFF, 0xFF, 0x00, 0x00, 0xFF, 0xFF,
      0x00, 0x00, 0xFF, 0xFF, 0x00, 0x00, 0xFF, 0xFF, 0x00, 0x00, 0xFF, 0xFF,
      0x00, 0x00, 0xFF, 0xFF, 0x00, 0x00, 0xFF, 0xFF);
  const vec mask5 = _mm256_setr_epi8(
      0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00,
      0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF,
      0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF);
  const vec mask6 = _mm256_setr_epi64x(0, UINT64_MAX, 0, UINT64_MAX);
  const vec control1 =
      _mm256_set_epi8(15, 13, 11, 9, 7, 5, 3, 1, 14, 12, 10, 8, 6, 4, 2, 0, 15,
                      13, 11, 9, 7, 5, 3, 1, 14, 12, 10, 8, 6, 4, 2, 0);
  const vec control2 =
      _mm256_set_epi8(15, 14, 11, 10, 7, 6, 3, 2, 13, 12, 9, 8, 5, 4, 1, 0, 15,
                      14, 11, 10, 7, 6, 3, 2, 13, 12, 9, 8, 5, 4, 1, 0);
  const vec control3 =
      _mm256_set_epi8(15, 14, 13, 12, 7, 6, 5, 4, 11, 10, 9, 8, 3, 2, 1, 0, 15,
                      14, 13, 12, 7, 6, 5, 4, 11, 10, 9, 8, 3, 2, 1, 0);
  static const u8 mask_bytes[4][32] = {
      // bit_pow == 3
      {0x00, 0xFF, 0x00, 0xFF, 0x00, 0xFF, 0x00, 0xFF, 0x00, 0xFF, 0x00,
       0xFF, 0x00, 0xFF, 0x00, 0xFF, 0x00, 0xFF, 0x00, 0xFF, 0x00, 0xFF,
       0x00, 0xFF, 0x00, 0xFF, 0x00, 0xFF, 0x00, 0xFF, 0x00, 0xFF},
      // bit_pow == 4
      {0x00, 0x00, 0xFF, 0xFF, 0x00, 0x00, 0xFF, 0xFF, 0x00, 0x00, 0xFF,
       0xFF, 0x00, 0x00, 0xFF, 0xFF, 0x00, 0x00, 0xFF, 0xFF, 0x00, 0x00,
       0xFF, 0xFF, 0x00, 0x00, 0xFF, 0xFF, 0x00, 0x00, 0xFF, 0xFF},
      // bit_pow == 5
      {0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00,
       0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF,
       0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF},
      // bit_pow == 6
      {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF,
       0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
       0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF}};
  static const u8 control_bytes[4][32] = {
      // bit_pow == 3
      {0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
       0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15},
      // bit_pow == 4
      {0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15,
       0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15},
      // bit_pow == 5
      {0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 12, 13, 14, 15,
       0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 12, 13, 14, 15},
      // bit_pow == 6 (identity, no shuffle)
      {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
       0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}};
  static const u8 shift_right[4][32] = {
      // bit_pow == 3 (shift = 1)
      {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0,
       1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0},
      // bit_pow == 4 (shift = 2)
      {2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1,
       2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1},
      // bit_pow == 5 (shift = 4)
      {4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3,
       4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3},
      // bit_pow == 6 (shift = 8)
      {8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7,
       8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7},
  };
  static const u8 shift_left[4][32] = {
      // bit_pow == 3 (shift = 1)
      {15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14,
       15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14},
      // bit_pow == 4 (shift = 2)
      {14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13,
       14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13},
      // bit_pow == 5 (shift = 4)
      {12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
       12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11},
      // bit_pow == 6 (shift = 8)
      {8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7,
       8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7},
  };
  vec rshift = _mm256_loadu_si256((vec *)&shift_right[bit_pow - 3][0]);
  vec lshift = _mm256_loadu_si256((vec *)&shift_left[bit_pow - 3][0]);
  vec mask = _mm256_loadu_si256((vec *)&mask_bytes[bit_pow - 3][0]);
  vec control = _mm256_loadu_si256((vec *)&control_bytes[bit_pow - 3][0]);
  for (u64 internal = 0; internal < body_sz; internal += 256) {
    // load
    u64 prev_id = band_start[dash_n] + bi * body_sz * 2 + 2 * internal; // 0100-
    vec v1 = _mm256_lddqu_si256((vec *)addr(not_imp, prev_id));
    vec v2 = _mm256_lddqu_si256((vec *)addr(not_imp, prev_id + 256));

    // compute
    vec v3 = _mm256_shuffle_epi8(v1, rshift);
    vec v4 = _mm256_shuffle_epi8(v2, lshift);

    vec v5 = _mm256_or_si256(v1, v3);
    vec v6 = _mm256_or_si256(v2, v4);

    vec v7 = _mm256_andnot_si256(mask, v5);
    vec v8 = _mm256_and_si256(mask, v6);

    vec v9 = _mm256_or_si256(v7, v8);

    vec v10 = _mm256_shuffle_epi8(v9, control);
    vec v11 = _mm256_permute4x64_epi64(v10, 0b11011000);
    size_t store_mask_sz = min(256, body_sz - internal);
    vec store_mask = mask256(store_mask_sz);
    vec v12 = _mm256_and_si256(store_mask, v11);

    // store
    size_t curr_id =
        band_start[dash_n + 1] + block * body_sz + internal; // 01-0-
    vec v13 = _mm256_lddqu_si256((vec *)addr(not_imp, curr_id));
    vec v14 = _mm256_andnot_si256(store_mask, v13);
    vec v15 = _mm256_or_si256(v14, v12);
    vec old = _mm256_lddqu_si256((vec *)addr(not_imp, curr_id));
    _mm256_storeu_si256((vec *)addr(not_imp, curr_id), v15);
    vec new = _mm256_lddqu_si256((vec *)addr(not_imp, curr_id));
    if (_mm256_movemask_epi8(_mm256_cmpeq_epi8(old, new)) != 0xFFFFFFFF) {
      printf("\nmerge_bit3: %zu - %lu\n", bit_pow, internal);
      printf("curr_id: %zu\n", curr_id);
      printf("prev_id: %zu\n", prev_id);
      printf("mask_sz: %zu\n", store_mask_sz);
      print_m256i_hex(store_mask, "store_mask");
      print_m256i_hex(v1, "v1 ");
      print_m256i_hex(v2, "v2 ");
      print_m256i_hex(v3, "v3 ");
      print_m256i_hex(v4, "v4 ");
      print_m256i_hex(v5, "v5 ");
      print_m256i_hex(v6, "v6 ");
      print_m256i_hex(v7, "v7 ");
      print_m256i_hex(v8, "v8 ");
      print_m256i_hex(v9, "v9 ");
      print_m256i_hex(v10, "v10");
      print_m256i_hex(v11, "v11");
      print_m256i_hex(v12, "v12");
      print_m256i_hex(v13, "v13");
      print_m256i_hex(v14, "v14");
      print_m256i_hex(v15, "v15");
      print_m256i_hex(old, "old");
      print_m256i_hex(new, "new");
      continue;
    }
  }
}

result_t solve(const size_t n, const bool *f, u64 *not_i, u64 *not_maximal) {
  init(n);

  const size_t c = pow3(n);

  for (size_t v = 0; v < (1 << n); v++) {
    ALGO_OP(1);
    if (!f[v]) {
      set1(not_i, idx(n, v, 0));
    }
  }

  for (u64 dashes = 0; dashes < n; dashes++) {
    MEMORY_MARKER("dashes");
    u64 body_sz = 1 << (n - 1 - dashes);

    // Front index of dash added.
    for (int i = dashes; i < n; i++) {
      // Iterate all structure with this dash position
      size_t inner_block_count = block_count(i, dashes);
      size_t bit_pow = (i - dashes);
      size_t bit = 1 << (i - dashes);
      size_t mask = bit - 1;
      for (u64 bi = 0; bi < inner_block_count; bi++) {
        u64 block = block_count(i, dashes + 1) + bi;
        if (bit_pow <= 2) {
          merge_bit1(dashes, bi, body_sz, block, not_i, bit_pow);
          continue;
        }
        if (bit_pow <= 6) {
          merge_bit3(dashes, bi, body_sz, block, not_i, bit_pow);
          continue;
        }

        printf("zero:\n\t");
        for (int internal = 0; internal < body_sz; internal++) {
          size_t split_internal = (internal & mask) | ((internal & ~mask) << 1);

          size_t dashed =
              band_start[dashes + 1] + block * body_sz + internal; // 01-0-
          size_t zero =
              band_start[dashes] + bi * body_sz * 2 + split_internal; // 0100-
          size_t one = band_start[dashes] + bi * body_sz * 2 + split_internal +
                       bit; // 0110-

          u64 one_val = get(not_i, one);
          u64 zero_val = get(not_i, zero);
          if (zero_val)
            printf("1");
          else
            printf("0");
          if (internal % 8 == 7)
            printf("\n\t");
          else if (internal % 4 == 3)
            printf(",");
          u64 dash_val = one_val | zero_val;
          if (dash_val)
            set1(not_i, dashed);
        }
        printf("\none:\n\t");
        for (int internal = 0; internal < body_sz; internal++) {
          size_t split_internal = (internal & mask) | ((internal & ~mask) << 1);

          size_t dashed =
              band_start[dashes + 1] + block * body_sz + internal; // 01-0-
          size_t zero =
              band_start[dashes] + bi * body_sz * 2 + split_internal; // 0100-
          size_t one = band_start[dashes] + bi * body_sz * 2 + split_internal +
                       bit; // 0110-

          u64 one_val = get(not_i, one);
          u64 zero_val = get(not_i, zero);
          if (one_val)
            printf("1");
          else
            printf("0");
          if (internal % 8 == 7)
            printf("\n\t");
          else if (internal % 4 == 3)
            printf(",");
          u64 dash_val = one_val | zero_val;
          if (dash_val)
            set1(not_i, dashed);
        }
        printf("\n");
        if (bit_pow == 5 || bit_pow == 6) {
          merge_bit3(dashes, bi, body_sz, block, not_i, bit_pow);
          continue;
        }
      }
    }
  }

  for (int dashes = 1; dashes < n + 1; dashes++) {
    size_t blocks = binom[n][dashes];
    size_t body_size = 1 << (n - dashes);

    for (size_t bi = 0; bi < blocks; bi++) {
      size_t dash_pattern = inv_block_idx(n, dashes, bi);
      int removed_dash_index = next_dash(dash_pattern, 0);

      // consider all options to remove the dash
      for (int i = 0; i < dashes; i++) {
        size_t sub_block =
            block_idx(n, dash_pattern ^ (1 << removed_dash_index));
        size_t bit_pow = removed_dash_index - i;
        size_t bit = 1l << bit_pow;

        if (bit_pow <= 4) {
          reduce_bit1(dashes, bi, body_size, sub_block, not_i, not_maximal,
                      bit_pow);
        } else {
          for (int internal = 0; internal < body_size; internal++) {
            size_t mask = bit - 1;
            size_t split_internal =
                (internal & mask) | ((internal & ~mask) << 1);

            size_t dashed =
                band_start[dashes] + bi * body_size + internal; // 01-0-
            size_t zero = band_start[dashes - 1] + sub_block * body_size * 2 +
                          split_internal; // 0100-
            size_t one = band_start[dashes - 1] + sub_block * body_size * 2 +
                         split_internal + bit; // 0110-

            u64 dash_val = get(not_i, dashed);
            u64 zero_val = get(not_maximal, zero);
            u64 one_val = get(not_maximal, one);

            set(not_maximal, zero,
                get(not_maximal, zero) | !get(not_i, dashed));
            set(not_maximal, one, get(not_maximal, one) | !get(not_i, dashed));
          }
        }

        removed_dash_index = next_dash(dash_pattern, removed_dash_index + 1);
      }
    }
  }

  MEMORY_DONE("not_maximal");

  term_set_t primes;
  primes.count = 0;
  size_t primes_allocated = 16;
  primes.implicants =
      (implicant_t *)malloc(sizeof(implicant_t) * primes_allocated);

  for (int dashes = 0; dashes < n + 1; dashes++) {
    size_t start = band_start[dashes];
    size_t end = band_start[dashes + 1];
    for (size_t i = start; i < end; i++) {
      // if (!not_implicant[i] && !not_maximal[i]) {
      if (!get(not_i, i) && !get(not_maximal, i)) {
        if (primes_allocated == primes.count) {
          primes_allocated *= 2;
          primes.implicants = (implicant_t *)realloc(
              primes.implicants, sizeof(implicant_t) * primes_allocated);
        }
        primes.implicants[primes.count++] = inv_idx(n, dashes, i - start);
      }
    }
  }

  return primes;
}
