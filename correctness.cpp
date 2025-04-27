#include "conv.hpp"
#include "generator.hpp"

#include <iostream>

// naive, implementation solution
std::vector<uni_implicant> ref_solve(const size_t n, const std::vector<bool>& f) {
  std::vector<uni_implicant> all_implicants;
  const size_t c = 1 << n;
  for (uint64_t dashes = 0; dashes < c; dashes++) {
    for (uint64_t vars = 0; vars < c; vars++) {
      if (vars & dashes) {
        continue;
      }
      bool not_implicant = false;
      for (size_t v = 0; v < c; v++) {
        if (!f[v] && !((vars ^ v) & ~dashes)) {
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
  /*
  for (const auto imp : all_implicants) {
    std::cout << "vars " << imp.vars << ", dashes " << imp.dashes << std::endl;
  }
  */
  //all_implicants.clear();
  //all_implicants.push_back({ .vars = 0, .dashes = 0 });
  //all_implicants.push_back({ .vars = 0, .dashes = 1 });
  //std::cout << "found " << all_implicants.size() << " implicants" << std::endl;
  std::vector<uni_implicant> prime_implicants;
  for (const uni_implicant imp1 : all_implicants) {
    bool not_prime = false;
    for (const uni_implicant imp2 : all_implicants) {
      if (!(~imp2.dashes & imp1.dashes) && !((imp1.vars ^ imp2.vars) & ~imp2.dashes) && imp1.dashes != imp2.dashes) {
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

bool implicant_set_same(const std::vector<uni_implicant>& s1, const std::vector<uni_implicant>& s2) {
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
  }
}
