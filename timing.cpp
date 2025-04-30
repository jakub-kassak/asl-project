#include <iostream>
#include <vector>

#include "generator.hpp"
#include "conv.hpp"

#include "cost.h"

operations global_operations = {
  .algo = 0,
  .support = 0
};

int main(int argc, char **argv) {
  if (argc < 3) {
    std::cout << "Usage: " << argv[0] << " <number-of-variables> <input-seed> [density (double)]\n";
    return EXIT_FAILURE;
  }

  const size_t n = std::stoull(argv[1]);
  const size_t seed = std::stoull(argv[2]);
  const double density = (argc >= 4) ? std::stod(argv[3]) : 0.5;

  const std::vector<bool> f = generate_random_input(n, seed, density);


  if (COST_ACTIVE) {
    global_operations.algo = 0;
    global_operations.support = 0;
  }

  const auto sol_time = run_solve(n, f).time_taken;

  if (COST_ACTIVE) {
    std::cout << "Algo Operations: " << global_operations.algo << std::endl;
    std::cout << "Support Operations: " << global_operations.support << std::endl;
  }
  else {
    std::cout << sol_time << std::endl;
  }
}
