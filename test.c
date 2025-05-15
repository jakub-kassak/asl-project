#include <immintrin.h>
#include <stdint.h>

typedef uint8_t u8;
typedef uint64_t u64;
typedef __m256i vec;

#include <stdio.h>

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

static inline vec mask256(u64 i) {
  const u64 A[4][4] = {
      {UINT64_MAX, 0, 0, 0},
      {UINT64_MAX, UINT64_MAX, 0, 0},
      {UINT64_MAX, UINT64_MAX, UINT64_MAX, 0},
      {UINT64_MAX, UINT64_MAX, UINT64_MAX, UINT64_MAX},
  };
  const u64 B[4][4] = {
      {UINT64_MAX, 0, 0, 0},
      {0, UINT64_MAX, 0, 0},
      {0, 0, UINT64_MAX, 0},
      {0, 0, 0, UINT64_MAX},
  };
  u64 lane = i / 64;
  u64 bit = i % 64;

  vec a = _mm256_loadu_si256((const __m256i *)&A[lane][0]);
  vec b = _mm256_loadu_si256((const __m256i *)&B[lane][0]);
  print_m256i_hex(a, "a");
  print_m256i_hex(b, "b");
  vec c = _mm256_slli_epi64(b, bit);
  print_m256i_hex(c, "c");
  vec d = _mm256_xor_si256(a, c);
  print_m256i_hex(d, "d");
  return d;
}

void shifts() {
  u8 arr[32] = {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15,
                16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31};
  vec v = _mm256_loadu_si256((const __m256i *)arr);
  print_m256i_hex(v, "v");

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
  vec v1 = _mm256_srli_si256(v, 1);
  vec v2 = _mm256_srli_si256(v, 2);
  vec v3 = _mm256_srli_si256(v, 4);
  vec v4 = _mm256_srli_si256(v, 8);

  vec v1s = _mm256_shuffle_epi8(v, _mm256_lddqu_si256((vec*)&shift_right[0][0]));
  vec v2s = _mm256_shuffle_epi8(v, _mm256_lddqu_si256((vec*)&shift_right[1][0]));
  vec v3s = _mm256_shuffle_epi8(v, _mm256_lddqu_si256((vec*)&shift_right[2][0]));
  vec v4s = _mm256_shuffle_epi8(v, _mm256_lddqu_si256((vec*)&shift_right[3][0]));
  print_m256i_hex(v1, "v1");
  print_m256i_hex(v1s, "v1s");
  print_m256i_hex(v2, "v2");
  print_m256i_hex(v2s, "v2s");
  print_m256i_hex(v3, "v3");
  print_m256i_hex(v3s, "v3s");
  print_m256i_hex(v4, "v4");
  print_m256i_hex(v4s, "v4s");
  return;
}

void vectors() { // Example usage of the functions
  u8 arr[32] = {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15,
                16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31};
  u8 arr2[32] = {32,  64,  96,  128, 160, 192, 224, 256, 288, 320, 352,
                 384, 416, 448, 480, 512, 544, 576, 608, 640, 672, 704,
                 736, 768, 800, 832, 864, 896, 928, 960, 992};

  vec v1 = _mm256_loadu_si256((const __m256i *)arr);
  vec v2 = _mm256_loadu_si256((const __m256i *)arr2);
  print_m256i_hex(v1, "v1");
  print_m256i_hex(v2, "v2");

  vec v3 = _mm256_srli_si256(v1, 2);
  vec v4 = _mm256_slli_si256(v2, 2);
  print_m256i_hex(v3, "v3");
  print_m256i_hex(v4, "v4");

  vec v5 = _mm256_or_si256(v1, v3);
  vec v6 = _mm256_or_si256(v2, v4);
  print_m256i_hex(v5, "v5");
  print_m256i_hex(v6, "v6");

  vec mask = _mm256_setr_epi8(0x00, 0xFF, 0x00, 0xFF, 0x00, 0xFF, 0x00, 0xFF,
                              0x00, 0xFF, 0x00, 0xFF, 0x00, 0xFF, 0x00, 0xFF,
                              0x00, 0xFF, 0x00, 0xFF, 0x00, 0xFF, 0x00, 0xFF,
                              0x00, 0xFF, 0x00, 0xFF, 0x00, 0xFF, 0x00, 0xFF);
  mask = _mm256_setr_epi8(0x00, 0x00, 0xFF, 0xFF, 0x00, 0x00, 0xFF, 0xFF, 0x00,
                          0x00, 0xFF, 0xFF, 0x00, 0x00, 0xFF, 0xFF, 0x00, 0x00,
                          0xFF, 0xFF, 0x00, 0x00, 0xFF, 0xFF, 0x00, 0x00, 0xFF,
                          0xFF, 0x00, 0x00, 0xFF, 0xFF);
  print_m256i_hex(mask, "mask");
  vec v7 = _mm256_andnot_si256(mask, v5);
  vec v8 = _mm256_and_si256(mask, v6);
  // vec v7 = _mm256_andnot_si256(mask, v1);
  // vec v8 = _mm256_and_si256(mask, v2);
  print_m256i_hex(v7, "v7");
  print_m256i_hex(v8, "v8");

  vec v9 = _mm256_or_si256(v7, v8);
  print_m256i_hex(v9, "v9");

  const vec control1 =
      _mm256_set_epi8(15, 13, 11, 9, 7, 5, 3, 1, 14, 12, 10, 8, 6, 4, 2, 0, 15,
                      13, 11, 9, 7, 5, 3, 1, 14, 12, 10, 8, 6, 4, 2, 0);
  const vec control2 =
      _mm256_set_epi8(15, 14, 11, 10, 7, 6, 3, 2, 13, 12, 9, 8, 5, 4, 1, 0, 15,
                      14, 11, 10, 7, 6, 3, 2, 13, 12, 9, 8, 5, 4, 1, 0);
  vec v10 = _mm256_shuffle_epi8(v9, control1);
  v10 = _mm256_shuffle_epi8(v9, control2);
  print_m256i_hex(v10, "v10");

  vec v11 = _mm256_permute4x64_epi64(v10, 0b11011000);
  print_m256i_hex(v11, "v11");

  vec maski0 = mask256(1);
  print_m256i_2(maski0, "maski");
  vec maski = mask256(15);
  print_m256i_2(maski, "maski");
  vec maski2 = mask256(63);
  print_m256i_2(maski2, "maski2");
  vec maski3 = mask256(127);
  print_m256i_2(maski3, "maski3");
  vec maski4 = mask256(254);
}

void print_bin(uint64_t val) {
  for (int i = 63; i >= 0; i--) {
    printf("%d", (int)((val >> i) & 1));
  }
  printf("\n");
}

int main() {
  shifts();
  vectors();
  return 0;
  const uint64_t b_msk[] = {
      0b0101010101010101010101010101010101010101010101010101010101010101ULL,
      0b0011001100110011001100110011001100110011001100110011001100110011ULL,
      0b0000111100001111000011110000111100001111000011110000111100001111ULL,
      0b0000000011111111000000001111111100000000111111110000000011111111ULL,
      0b0000000000000000111111111111111100000000000000001111111111111111ULL,
  };
  u64 x = (1L << 32) - 1;
  print_bin(x);
  for (int i = 0; i < 5; i++) {
    u64 y = _pdep_u64(x, b_msk[i]);
    print_bin(y);
  }
}