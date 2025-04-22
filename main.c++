#include <algorithm>
#include <bitset>
#include <vector>
#include <map>
#include <stdio.h>
#include <stdlib.h>
#include <unordered_set>

using std::vector;
typedef u_int64_t u64;
typedef u_int32_t u32;
template <typename I, typename U> using map = std::map<I, U>;
const short ZERO = 0;
const short ONE = 1;
const short DASH = 2;

#ifndef DIM
// DIM == 0 means, that we don't want to compile for a specific variable count.
#define DIM 0
#endif
int n;

struct term {
  u32 dashes;
  u32 vars;

  bool operator<(const term &other) const {
    if (dashes != other.dashes)
      return dashes < other.dashes;
    return vars < other.vars;
  }

  bool operator==(const term &other) const {
    return dashes == other.dashes && vars == other.vars;
  }
};

void exitWithError(FILE *fp, const char *msg) {
  if (msg) {
    fprintf(stderr, "%s\n", msg);
  }
  if (fp) {
    fclose(fp);
  }
  exit(EXIT_FAILURE);
}

void checkCommandLineArgs(int argc, char *argv[]) {
  if (argc < 2) {
    fprintf(stderr, "usage - main.out [input file]");
    exit(EXIT_FAILURE);
  }
}

FILE *checkFileOpen(const char *filename) {
  FILE *fp = fopen(filename, "r");
  if (!fp) {
    perror("fopen");
    exit(EXIT_FAILURE);
  }
  return fp;
}

int read_n(FILE *fp) {
  char line[256];
  if (!fgets(line, sizeof(line), fp)) {
    exitWithError(fp, "Error reading first line.");
  }
  int n = 0;
  if (sscanf(line, "d %d", &n) != 1) {
    exitWithError(fp, "First line in invalid shape.");
  }
  return n;
}

void assertDimensions(int n_lines, int n) {
  if (n_lines <= 0 || n <= 0) {
    fprintf(stderr, "Invalid dimensions for the matrix.\n");
    exit(EXIT_FAILURE);
  }
  if (32 < n) {
    fprintf(stderr, "the number of variables is too large.\n");
    exit(EXIT_FAILURE);
  }

  if(DIM != 0 && n != DIM) {
    fprintf(stderr, "the number of variables(%d) does not match the dimension compiled for(%d).\n", n, DIM);
    exit(EXIT_FAILURE);
  }
}

inline term merge_minterms(term a, term b) {
  u32 dashes = a.dashes | (a.vars ^ b.vars); // diff 1 bit between a and b
  u32 vars = a.vars & (~(a.vars ^ b.vars));  // dashes[i] => !vars[i]
  return {dashes, vars};
}

inline bool dashes_align(term a, term b) { return a.dashes == b.dashes; }

inline bool has_one_bit_difference(term a, term b) {
  u32 res = a.vars ^ b.vars;
  return res != 0 && (res & (res - 1)) == 0;
}

void print_minterm(term a) {
  for (int i = n - 1; i >= 0; i--) {
    if (1 & (a.dashes >> i))
      printf("-");
    else if (1 & (a.vars >> i))
      printf("1");
    else
      printf("0");
  }
  printf("\n");
}

#ifdef DEBUG
#define PRINT_MINTERM(m) print_minterm(m)
#define DEBUG_PRINT true
#else
#define PRINT_MINTERM(m)
#define DEBUG_PRINT false
#endif

int BitsSetTable256[256];

void initializeBitsSetTable() {
  BitsSetTable256[0] = 0;
  for (int i = 0; i < 256; i++) {
    BitsSetTable256[i] = (i & 1) + BitsSetTable256[i / 2];
  }
}

u32 count_set_bits(u32 n) {
  return (BitsSetTable256[n & 0xff] + BitsSetTable256[(n >> 8) & 0xff] +
          BitsSetTable256[(n >> 16) & 0xff] + BitsSetTable256[n >> 24]);
}

void get_prime_implicants(map<term, bool> *minterms, vector<term> &output,
                          u32 n) {
  bool merge_count = false;
  map<term, bool> primeImplicants[n + 1];
  for (int i = 0; i < n; i++) {
    for (auto &e1 : minterms[i]) {
      for (auto &e2 : minterms[i + 1]) {
        term m1 = e1.first;
        term m2 = e2.first;
        PRINT_MINTERM(m1);
        PRINT_MINTERM(m2);
        if (dashes_align(m1, m2) && has_one_bit_difference(m1, m2)) {
          term merged_term = merge_minterms(m1, m2);
          PRINT_MINTERM(merged_term);
          if (primeImplicants[i].find(merged_term) ==
              primeImplicants[i].end()) {
            merge_count = true;
            primeImplicants[i][merged_term] = false;
          }
          e1.second = e2.second = true;
        }
      }
    }
  }

  u32 cnt = 0;
  for (int i = 0; i < n; i++) {
    for (auto &[minterm, merged] : minterms[i]) {
      if (!merged) {
        output.push_back(minterm);
      }
    }
  }
  if (merge_count)
    return get_prime_implicants(primeImplicants, output, n);
  for (int i = 0; i < n; i++) {
    for (auto [m, _] : primeImplicants[i])
      output.push_back(m);
  }
}

int main(int argc, char *argv[]) {
  checkCommandLineArgs(argc, argv);

  FILE *fp = checkFileOpen(argv[1]);
  n = read_n(fp);

  char line[256];
  int n_lines = 0;
  while (fgets(line, sizeof(line), fp)) {
    n_lines++;
  }

  assertDimensions(n_lines, n);

  rewind(fp);
  if (!fgets(line, sizeof(line), fp)) {
    exitWithError(fp, "Error skipping first line.");
  }

  initializeBitsSetTable();
  map<term, bool> minterm_sets[n + 1];
  for (int i = 0; i < n_lines; i++) {
    fgets(line, sizeof(line), fp);
    u32 vars = 0;
    int j = 0;
    for (; j < n; j++) {
      if (line[n - j - 1] == '1')
        vars |= 1 << j;
    }
    term minterm = {0, vars};
    u32 bit_count = count_set_bits(vars);
    PRINT_MINTERM(minterm);
    minterm_sets[bit_count][minterm] = false;
  }
  fclose(fp);

  vector<term> primes;
  get_prime_implicants(minterm_sets, primes, n);

  if(DEBUG_PRINT) {
    printf("\n");
    for (auto m : primes) {
      PRINT_MINTERM(m);
    }
  }

  FILE *out = fopen("out/output.out", "w");
  if (!out) {
    perror("fopen out/output.out");
    exit(EXIT_FAILURE);
  }

  // Write header: p d <vars> 0
  fprintf(out, "p d %d 0\n", n);

  // Write each prime implicant as a clause
  for (auto minterm : primes) {
    for (int i = n - 1; i >= 0; --i) {
      if (1 & (minterm.dashes >> i))
        continue;
      if (1 & (minterm.vars >> i))
        fprintf(out, "%d ", n - i);
      else
        fprintf(out, "-%d ", n - i);
    }
    fprintf(out, "0\n");
  }

  fclose(out);
  return 0;
}