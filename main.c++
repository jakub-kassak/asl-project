#include <algorithm>
#include <bitset>
#include <map>
#include <stdio.h>
#include <stdlib.h>
#include <unordered_set>

typedef u_int64_t u64;
template <typename I, typename U> using map = std::map<I, U>;
const short ZERO = 0;
const short ONE = 1;
const short DASH = 2;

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
    fprintf(stderr, "the number of variables is too large");
    exit(EXIT_FAILURE);
  }
}

u64 merge_minterms(u64 a, u64 b) {
  u64 result = 0;
  for (int i = 0; i < 32; ++i) {
    short ba = (a >> (2 * i)) & 0b11;
    short bb = (b >> (2 * i)) & 0b11;
    if (ba == bb) {
      result |= (ba << (2 * i));
    } else {
      result |= ((u64)0b10 << (2 * i)); // DASH
    }
  }
  return result;
}

bool dashes_align(u64 a, u64 b) {
  for (int i = 0; i < 32; ++i) {
    short ba = (a >> (2 * i)) & 0b11;
    short bb = (b >> (2 * i)) & 0b11;
    if ((ba == DASH) != (bb == DASH))
      return false;
  }
  return true;
}

bool has_one_bit_difference(u64 a, u64 b) {
  u64 res = a ^ b;
  return res != 0 && (res & (res - 1)) == 0;
}

void print_minterms(u64 a) {
  for (int i = 3; i >= 0; i--) {
    if ((0b11L & (a >> (2 * i))) == ZERO)
      printf("0");
    else if ((0b11L & (a >> (2 * i))) == ONE)
      printf("1");
    else
      printf("-");
  }
  printf("\n");
}

map<u64, bool> *get_prime_implicants(map<u64, bool> *minterms,
                                     map<u64, bool> *primeImplicants) {
  int merge_count = 0;
  auto it1 = minterms->begin();
  for (auto it1 = minterms->begin(); it1 != minterms->end(); it1++) {
    auto it2 = it1;
    it2++;
    for (; it2 != minterms->end(); it2++) {
      u64 m1 = it1->first, m2 = it2->first;
      print_minterms(m1);
      print_minterms(m2);
      if (dashes_align(m1, m2) && has_one_bit_difference(m1, m2)) {
        u64 merged_term = merge_minterms(m1, m2);
        print_minterms(merged_term);
        if (primeImplicants->find(merged_term) == primeImplicants->end()) {
          merge_count++;
          (*primeImplicants)[merged_term] = false;
        }
        (*minterms)[m1] = true;
        (*minterms)[m2] = true;
      }
    }
  }

  for (auto &[minterm, merged] : *minterms) {
    if (!merged) {
      if (primeImplicants->find(minterm) == primeImplicants->end())
        (*primeImplicants)[minterm] = false;
    }
  }

  if (merge_count > 0) {
    minterms->clear();
    primeImplicants = get_prime_implicants(primeImplicants, minterms);
  }
  return primeImplicants;
}

int main(int argc, char *argv[]) {
  checkCommandLineArgs(argc, argv);

  FILE *fp = checkFileOpen(argv[1]);
  int n = read_n(fp);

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

  map<u64, bool> minterms;
  for (int i = 0; i < n_lines; i++) {
    fgets(line, sizeof(line), fp);
    u64 mt = 0;
    int j = 0;
    for (; j < n; j++) {
      if (line[n - j - 1] == '0')
        mt |= ZERO << (2 * j);
      else
        mt |= ONE << (2 * j);
    }
    minterms[mt] = false;
  }
  fclose(fp);
  map<u64, bool> minterms2;

  map<u64, bool> *primes = get_prime_implicants(&minterms, &minterms2);

  printf("\n");
  for (auto [m, _] : *primes) {
    print_minterms(m);
  }

  FILE *out = fopen("output.out", "w");
  if (!out) {
    perror("fopen output.out");
    exit(EXIT_FAILURE);
  }

  // Write header: p d <vars> 0
  fprintf(out, "p d %d 0\n", n);

  // Write each prime implicant as a clause
  for (auto [m, _] : *primes) {
    for (int i = n - 1; i >= 0; --i) {
      short val = (m >> (2 * i)) & 0b11;
      if (val == ZERO)
        fprintf(out, "-%d ", n - i);
      else if (val == ONE)
        fprintf(out, "%d ", n - i);
    }
    fprintf(out, "0\n");
  }

  fclose(out);
  return 0;
}