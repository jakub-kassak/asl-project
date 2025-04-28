/// Executable that checks the correctness of the (optimized) implementation.

#include "conv.hpp"
#include "generator.hpp"

#include <iostream>

// brute-force solution, useful to compare results from our (optimizied) implementations to to check correctness
std::vector<uni_implicant> ref_solve(const size_t n, const std::vector<bool>& f) {
  std::vector<uni_implicant> all_implicants;
  const size_t c = 1 << n;

  // Iterate over all possible implicants.
  // For each, check if it is an implicant for the given `f`.
  for (uint64_t dashes = 0; dashes < c; dashes++) {
    for (uint64_t vars = 0; vars < c; vars++) {
      if (vars & dashes) { // If a `dashes` bit is 1, we require the corresponding `vars` bit to be 0.
        continue;
      }

      // The current `dashes` and `vars` describe an implicant only if forall assignments (to the variables), `v`,
      // if the current implicant is true for `v`, then `f` must also be true for `v`.
      bool not_implicant = false;
      for (size_t v = 0; v < c; v++) {
        if (((vars ^ v) & ~dashes) == 0 /* implicant is true for v ("there is no bit where `vars` and `v` differ that isn't a dash") */
            && !f[v] /* f is *not* true for v */) {
          not_implicant = true;
          break;
        }
      }
      if (!not_implicant) {
        all_implicants.push_back({
            .vars = vars,
            .dashes = dashes
        });
      }
    }
  }

  // Out of all the implicants, we now select the prime (maximal) implicants.

  std::vector<uni_implicant> prime_implicants;
  for (const uni_implicant imp1 : all_implicants) {
    // The implicant `imp1` is prime if for all implicants `imp2`, if `imp1` implies `imp2`, then `imp1` and `imp2` are the same.
    bool not_prime = false;
    for (const uni_implicant imp2 : all_implicants) {
      if ((imp1.dashes & ~imp2.dashes) == 0 && ((imp1.vars ^ imp2.vars) & ~imp2.dashes) == 0 /* `imp1` implies `imp2` */
          && imp1.dashes != imp2.dashes /* `imp1` and `imp2` are *not* the same */) {
        not_prime = true;
        break;
      }
    }
    if (!not_prime) {
      prime_implicants.push_back(imp1);
    }
  }
  return prime_implicants;
}

bool implicant_set_subset(const std::vector<uni_implicant>& s1, const std::vector<uni_implicant>& s2) {
  // Check that `s1` is contained in `s2`.
  for (const uni_implicant imp1 : s1) {
    bool found = false;
    for (const uni_implicant imp2 : s2) {
      if (imp1.dashes == imp2.dashes && imp1.vars == imp2.vars) {
        found = true;
        break;
      }
    }
    if (!found) {
      return false;
    }
  }
  return true;
}

/// Returns `true` iff `s1` and `s2` represent the same set of elements. (possibly with different ordering and multiplicities)
bool implicant_set_same(const std::vector<uni_implicant>& s1, const std::vector<uni_implicant>& s2) {
  // Check that `s1` is contained in `s2`.
  for (const uni_implicant imp1 : s1) {
    bool found = false;
    for (const uni_implicant imp2 : s2) {
      if (imp1.dashes == imp2.dashes && imp1.vars == imp2.vars) {
        found = true;
        break;
      }
    }
    if (!found) {
      return false;
    }
  }

  // Check that `s2` is contained in `s1`.
  for (const uni_implicant imp2 : s2) {
    bool found = false;
    for (const uni_implicant imp1 : s1) {
      if (imp2.dashes == imp1.dashes && imp2.vars == imp1.vars) {
        found = true;
        break;
      }
    }
    if (!found) {
      return false;
    }
  }

  return true;
}

/// Returns `true` iff there are no duplicate elements of `s`.
bool implicant_set_no_duplicates(const std::vector<uni_implicant>& s) {
  for (size_t i = 0; i < s.size(); i++) {
    for (size_t j = i + 1; j < s.size(); j++) {
      if (s[i].vars == s[j].vars && s[i].dashes == s[j].dashes) {
        return false;
      }
    }
  }
  return true;
}

int main(int argc, char **argv) {
  if (argc < 3) {
    std::cout << "Usage: " << argv[0] << " <number-of-variables> <input-seed>\n";
    return EXIT_FAILURE;
  }

  const size_t n = std::stoull(argv[1]);
  const size_t seed = std::stoull(argv[2]);

  const std::vector<bool> f = generate_random_input(n, seed);

  const std::vector<uni_implicant> ref_implicants = ref_solve(n, f);
  std::cout << "The reference solution found " << ref_implicants.size() << " prime implicants." << std::endl;
  if (implicant_set_no_duplicates(ref_implicants)) {
    std::cout << "It does not have duplicates. (good)" << std::endl;
  } else {
    std::cout << "It does have DUPLICATES. (weird!)" << std::endl;
  }

  const std::vector<uni_implicant> sol_implicants = run_solve(n, f).implicants;
  std::cout << "The solution under test found " << sol_implicants.size() << " prime implicants." << std::endl;
  if (implicant_set_no_duplicates(sol_implicants)) {
    std::cout << "It does not have duplicates. (good)" << std::endl;
  } else {
    std::cout << "It does have DUPLICATES. (bad)" << std::endl;
  }

  if (implicant_set_same(ref_implicants, sol_implicants)) {
    std::cout << "The implicant sets are the same!" << std::endl;
  } else {
    std::cout << "The implicant sets ARE NOT the same!" << std::endl;
    if (!implicant_set_subset(ref_implicants, sol_implicants)) {
      std::cout << "The reference solution has implicants that the solution under test doesn't have." << std::endl;
    }
    if (!implicant_set_subset(sol_implicants, ref_implicants)) {
      std::cout << "The solution under test has implicants that the reference solution doesn't have." << std::endl;
    }
  }
}
