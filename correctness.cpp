/// Executable that checks the correctness of the (optimized) implementation.

#include "conv.hpp"
#include "generator.hpp"

#include <format>
#include <iostream>

// brute-force solution, useful to compare results from our (optimizied)
// implementations to to check correctness
std::vector<uni_implicant> ref_solve(const size_t n,
                                     const std::vector<bool> &f) {
  std::vector<uni_implicant> all_implicants;
  const size_t c = 1 << n;

  // Iterate over all possible implicants.
  // For each, check if it is an implicant for the given `f`.
  for (uint64_t dashes = 0; dashes < c; dashes++) {
    for (uint64_t vars = 0; vars < c; vars++) {
      if (vars & dashes) { // If a `dashes` bit is 1, we require the
                           // corresponding `vars` bit to be 0.
        continue;
      }

      // The current `dashes` and `vars` describe an implicant only if forall
      // assignments (to the variables), `v`, if the current implicant is true
      // for `v`, then `f` must also be true for `v`.
      bool not_implicant = false;
      for (size_t v = 0; v < c; v++) {
        if (((vars ^ v) & ~dashes) ==
                0 /* implicant is true for v ("there is no bit where `vars` and
                     `v` differ that isn't a dash") */
            && !f[v] /* f is *not* true for v */) {
          not_implicant = true;
          break;
        }
      }
      if (!not_implicant) {
        all_implicants.push_back({.vars = vars, .dashes = dashes});
      }
    }
  }

  // Out of all the implicants, we now select the prime (maximal) implicants.

  std::vector<uni_implicant> prime_implicants;
  for (const uni_implicant imp1 : all_implicants) {
    // The implicant `imp1` is prime if for all implicants `imp2`, if `imp1`
    // implies `imp2`, then `imp1` and `imp2` are the same.
    bool not_prime = false;
    for (const uni_implicant imp2 : all_implicants) {
      if ((imp1.dashes & ~imp2.dashes) == 0 &&
          ((imp1.vars ^ imp2.vars) & ~imp2.dashes) ==
              0 /* `imp1` implies `imp2` */
          && imp1.dashes !=
                 imp2.dashes /* `imp1` and `imp2` are *not* the same */) {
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

bool implicant_set_subset(const std::vector<uni_implicant> &s1,
                          const std::vector<uni_implicant> &s2) {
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

/// Returns `true` iff `s1` and `s2` represent the same set of elements.
/// (possibly with different ordering and multiplicities)
bool implicant_set_same(const std::vector<uni_implicant> &s1,
                        const std::vector<uni_implicant> &s2) {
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
bool implicant_set_no_duplicates(const std::vector<uni_implicant> &s) {
  for (size_t i = 0; i < s.size(); i++) {
    for (size_t j = i + 1; j < s.size(); j++) {
      if (s[i].vars == s[j].vars && s[i].dashes == s[j].dashes) {
        return false;
      }
    }
  }
  return true;
}

void print_implicant(struct uni_implicant imp, int n) {
  for (int i = n - 1; i >= 0; --i) {
    uint64_t mask = 1ULL << i;
    if (imp.dashes & mask) {
      std::cout << '-';
    } else if (imp.vars & mask) {
      std::cout << '1';
    } else {
      std::cout << '0';
    }
  }
}

struct test_input {
  std::string name;
  size_t n;
  std::vector<bool> f;

  // invariant: f.size() == 1 << n
};

test_input make_all_zeros_test_case(const size_t n) {
  return (test_input){
      .name = "all zeros", .n = n, .f = std::vector<bool>(1 << n, false)};
}

test_input make_all_ones_test_case(const size_t n) {
  return (test_input){
      .name = "all ones", .n = n, .f = std::vector<bool>(1 << n, true)};
}

test_input make_pseudorandom_test_case(const size_t n, const double density,
                                       const size_t seed) {
  return (test_input){
      .name = std::format("pseudorandom with density {} and seed {}", density,
                          seed),
      .n = n,
      .f = generate_random_input(n, seed, density)};
}

std::vector<test_input> make_default_test_cases() {
  std::vector<test_input> res;
  res.push_back(make_all_zeros_test_case(0));
  res.push_back(make_all_zeros_test_case(3));
  res.push_back(make_all_zeros_test_case(7));
  res.push_back(make_all_ones_test_case(0));
  res.push_back(make_all_ones_test_case(3));
  res.push_back(make_all_ones_test_case(7));
  res.push_back(make_pseudorandom_test_case(7, 0.1, 802));
  res.push_back(make_pseudorandom_test_case(7, 0.5, 802));
  res.push_back(make_pseudorandom_test_case(7, 0.9, 802));
  res.push_back(make_pseudorandom_test_case(9, 0.1, 42));
  res.push_back(make_pseudorandom_test_case(9, 0.5, 42));
  res.push_back(make_pseudorandom_test_case(9, 0.9, 42));
  {
    // this is the example from the readme of the hellman/Quine-McCluskey repo

    const size_t n = 5;
    std::vector<bool> f(1 << n, false);
    f[0b00000] = f[0b00010] = f[0b01000] = f[0b01010] = f[0b00100] = true;
    res.push_back(
        {.name = std::format(
             "example from the readme of the hellman/Quine-McCluskey repo", n),
         .n = n,
         .f = f});
  }
  {
    const size_t n = 4;
    std::vector<bool> f(1 << n, false);
    f[0b0100] = f[0b1000] = f[0b1001] = f[0b1010] = f[0b1011] = f[0b1100] =
        f[0b1110] = f[0b1111] = true;
    res.push_back({.name = "hardcoded, manually chosen", .n = n, .f = f});
  }
  return res;
}

bool is_num(const std::string &s) {
  if (s.empty()) {
    return false;
  }
  for (const char c : s) {
    if (!std::isdigit(c)) {
      return false;
    }
  }
  return true;
}

int main(int argc, char **argv) {
  const bool is_default = argc == 1;
  const bool is_custom = argc == 3 && is_num(argv[1]) && is_num(argv[2]);
  if (!is_default && !is_custom) {
    std::cout << "Usage: " << argv[0] << " <number-of-variables> <input-seed>"
              << std::endl;
    std::cout << "(or no arguments for default test set)" << std::endl;
    return EXIT_FAILURE;
  }

  const std::vector<test_input> test_cases =
      is_custom ? std::vector<test_input>(
                      1, make_pseudorandom_test_case(std::stoull(argv[1]), 0.5,
                                                     std::stoull(argv[2])))
                : make_default_test_cases();

  size_t fail_count = 0;
  size_t ok_count = 0;
  for (const test_input &ti : test_cases) {
    std::cout << "TEST " << ti.name << ", n = " << ti.n << std::endl;
    if (ti.n < min_n) {
      std::cout << "n (" << ti.n << ") too small. Skipping test case..." << std::endl;
      continue;
    }
    if (ti.n > max_n) {
      std::cout << "n (" << ti.n << ") too large. Skipping test case..." << std::endl;
      continue;
    }
    const std::vector<uni_implicant> ref_implicants = ref_solve(ti.n, ti.f);
    if (!implicant_set_no_duplicates(ref_implicants)) {
      std::cout << "The REFERENCE solution has DUPLICATES! (very weird!)"
                << std::endl;
    }

    const std::vector<uni_implicant> sol_implicants =
        run_solve(ti.n, ti.f, false, false).implicants;
    bool fail = false;
    if (!implicant_set_no_duplicates(ref_implicants)) {
      std::cout << "The solutions under test has DUPLICATES! (bad)"
                << std::endl;
      fail = true;
    }
    if (!implicant_set_subset(ref_implicants, sol_implicants)) {
      std::cout << "The reference solution has implicants that the solution "
                   "under test doesn't have! (bad)"
                << std::endl;
      fail = true;
    }
    if (!implicant_set_subset(sol_implicants, ref_implicants)) {
      std::cout << "The solution under test has implicants that the reference "
                   "solution doesn't have! (bad)"
                << std::endl;
      fail = true;
    }
    std::cout << (fail ? "FAIL" : "OK") << std::endl;
    if (fail) {
      std::cout << "The reference set:" << std::endl;
      for (const uni_implicant imp : ref_implicants) {
        print_implicant(imp, ti.n);
        std::cout << ", ";
      }
      std::cout << std::endl;

      std::cout << "The solution set:" << std::endl;
      for (const uni_implicant imp : sol_implicants) {
        print_implicant(imp, ti.n);
        std::cout << ", ";
      }
      std::cout << std::endl;

      fail_count++;
    } else {
      ok_count++;
    }
  }
  if (fail_count) {
    std::cout << fail_count << " test cases FAILED" << std::endl;
    return EXIT_FAILURE;
  } else {
    std::cout << "ALL OK (" << ok_count << " test cases)" << std::endl;
    return EXIT_SUCCESS;
  }
}
