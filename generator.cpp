#include "generator.hpp"
#include <random>

std::vector<bool> generate_random_input(const size_t n, const size_t seed, const double density) {
  std::mt19937 rgen(seed);
  const size_t c = 1ULL << n;
  std::bernoulli_distribution dist(density);
  std::vector<bool> res(c);
  for (size_t i = 0; i < c; i++) {
    res[i] = dist(rgen);
  }
  return res;
}
