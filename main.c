#include <stdio.h>
#include <stdlib.h>

#include "debug.h"

typedef int bool;
#define false (0)
#define true (1)

typedef u_int64_t u64;

#ifndef DIM
// DIM == 0 means, that we don't want to compile for a specific variable count.
#define DIM 0
#endif
int n;

typedef struct term_s {
  u64 dashes;
  u64 vars;
} term;

typedef struct marked_term_s{
  term t;
  bool mark;
} marked_term;

typedef struct marked_term_vector_s {
  u64   size;
  marked_term *data;
} marked_term_vector;

// Selection sort.
void sort_marked_term_vector(marked_term_vector vec) {
  for(u64 m = 0; m < vec.size; m++) {
    u64 m_i = m;
    term min = vec.data[m].t;

    for(u64 i = m+1; i < vec.size; i++) {
      if (vec.data[i].t.dashes < min.dashes || vec.data[i].t.dashes == min.dashes && vec.data[i].t.vars < min.vars ) {
        m_i = i;
        min = vec.data[i].t;
      }
    }

    if(m_i != m) {
      marked_term tmp = vec.data[m];
      vec.data[m] = vec.data[m_i];
      vec.data[m_i] = tmp;
    }
  }
}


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
    fprintf(stderr, "usage - main <input file> [output file]");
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
  if (n_lines < 0 || n <= 0) {
    fprintf(stderr, "Invalid dimensions for the matrix.\n");
    exit(EXIT_FAILURE);
  }
  if (64 < n) {
    fprintf(stderr, "the number of variables is too large.\n");
    exit(EXIT_FAILURE);
  }

  if(DIM != 0 && n != DIM) {
    fprintf(stderr, "the number of variables(%d) does not match the dimension compiled for(%d).\n", n, DIM);
    exit(EXIT_FAILURE);
  }
}

term merge_minterms(term a, term b) {
  u64 dashes = a.dashes | (a.vars ^ b.vars); // diff 1 bit between a and b
  u64 vars = a.vars & (~(a.vars ^ b.vars));  // dashes[i] => !vars[i]
  return (term) { dashes, vars };
}

bool dashes_align(term a, term b) { return a.dashes == b.dashes; }

bool has_one_bit_difference(term a, term b) {
  u64 res = a.vars ^ b.vars;
  return res != 0 && (res & (res - 1)) == 0;
}

bool term_eq(term a, term b) {
  return a.dashes == b.dashes && a.vars == b.vars;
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

u64 count_set_bits(u64 n) {
    u64 count = 0;
    while (n > 0) {
        count += n%2;
        n >>= 1;
    }
    return count;
}

void get_prime_implicants(marked_term_vector *minterms,  marked_term_vector *output, u64 n) {
  bool merge_count = false;
  marked_term_vector *implicants = calloc(n, sizeof(marked_term_vector));

  for (u64 i = 0; i < n; i++) {
    marked_term_vector group0 = minterms[i];
    marked_term_vector group1 = minterms[i+1];

    marked_term_vector imp    = {
      .data = malloc(group0.size * group1.size * sizeof(marked_term)),
      .size = 0,
    };

    for(u64 j = 0; j < group0.size; j++) {
      for(u64 k = 0; k < group1.size; k++) {
        term m0 = group0.data[j].t;
        term m1 = group1.data[k].t;
        PRINT_MINTERM(m0);
        PRINT_MINTERM(m1);
        if (dashes_align(m0, m1) && has_one_bit_difference(m0, m1)) {
          term merged_term = merge_minterms(m0, m1);
          PRINT_MINTERM(merged_term);

          bool found = false;
          for(u64 t = 0; t < imp.size && !found; t++) {
            found |= term_eq(imp.data[t].t, merged_term);
          }

          if (!found) {
            imp.data[imp.size].mark = false;
            imp.data[imp.size].t    = merged_term;
            imp.size += 1;
          }

          group0.data[j].mark = true;
          group1.data[k].mark = true;
        }
      }
    }

    implicants[i] = imp;
  }

  bool any_merge = false;
  for (u64 i = 0; i < n+1; i++) {
    marked_term_vector group0 = minterms[i];
    for (u64 j = 0; j < group0.size; j++) {
      any_merge |= group0.data[j].mark;
      
      if (!group0.data[j].mark) {
        // Only add to output, if it is not already in there.
        bool found = false;
        for(u64 t = 0; t < output->size && !found; t++) {
          found |= term_eq(output->data[t].t, group0.data[j].t);
        }

        if (!found) {
          output->data[output->size].t = group0.data[j].t;
          output->size += 1;
        }
      }
    }
  }

  if (any_merge) {
    return get_prime_implicants(implicants, output, n-1);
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

  marked_term_vector *minterm_sets = calloc(n+1, sizeof(marked_term_vector));

  // Assume each line has to fit into each option.
  for(int i = 0; i < n+1; i++) {
    minterm_sets[i].data = malloc(n_lines * sizeof(marked_term));
    minterm_sets[i].size = 0;
  }

  marked_term_vector *ms = minterm_sets;
  for (int i = 0; i < n_lines; i++) {
    fgets(line, sizeof(line), fp);
    u64 vars = 0;
    int j = 0;
    for (; j < n; j++) {
      if (line[n - j - 1] == '1')
        vars |= 1 << j;
    }
    term minterm = {0, vars};
    u64 bit_count = count_set_bits(vars);
    PRINT_MINTERM(minterm);
    ms[bit_count].data[ms[bit_count].size].t    = minterm;
    ms[bit_count].data[ms[bit_count].size].mark = false;
    ms[bit_count].size += 1;
  }
  fclose(fp);

  marked_term_vector primes = {
    .data = malloc(n_lines * sizeof(marked_term)),
    .size = 0,
  };

  get_prime_implicants(minterm_sets, &primes, n);

  // Sort Terms to make it easier to debug.
  sort_marked_term_vector(primes);
  if(DEBUG_PRINT) {
    printf("\n");
    for (u64 p = 0; p < primes.size; p++) {
      PRINT_MINTERM(primes.data[p].t);
    }
  }

  // Default stdout to make testing easier.
  FILE *out = stdout;
  if (argc >= 3) {
    char *output_file = argv[2];
    out = fopen(output_file, "w");
    
    if (!out) {
      fprintf(stderr, "output file: %s\n", output_file);
      perror("fopen output");
      exit(EXIT_FAILURE);
    }
  }

  // Write header: p dnf <vars> 0
  fprintf(out, "p dnf %d 0\n", n);

  // Write each prime implicant as a clause
  for (u64 p = 0; p < primes.size; p++) {
    term prime = primes.data[p].t;

    for (int i = n - 1; i >= 0; --i) {
      if (1 & (prime.dashes >> i))
        continue;
      if (1 & (prime.vars >> i))
        fprintf(out, "%d ", n - i);
      else
        fprintf(out, "-%d ", n - i);
    }
    fprintf(out, "0\n");
  }

  fclose(out);
  return 0;
}