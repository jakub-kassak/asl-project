#include <iostream>
#include <vector>

#include "conv.hpp"
#include "generator.hpp"

#include "cost.h"

operations global_operations = {.algo = 0, .support = 0};

using std::cout, std::endl;

int main(int argc, char **argv) {
  if (argc < 3) {
    std::cout << "Usage: " << argv[0]
              << " <number-of-variables> <input-seed> [density (double)]"
              << std::endl;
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

  const auto run_instance = run_solve(n, f);

  // [TODO]: read from flag
  const bool verbose = false;
  if (verbose) {
    cout << "Took: " << run_instance.cycles_taken << " cycles" << endl;
  } else {
    cout << run_instance.cycles_taken << endl;
  }

  if (COST_ACTIVE) {
    if (verbose) {
      std::cout << "Algo Operations: " << global_operations.algo << std::endl;
      std::cout << "Support Operations: " << global_operations.support
                << std::endl;
    } else {
      cout << global_operations.algo << endl;
      cout << global_operations.support << endl;
    }
  } else {
    std::cout << "Took: "
              << std::chrono::duration_cast<std::chrono::nanoseconds>(
                     run_instance.time_taken)
                     .count()
              << " nanoseconds" << std::endl;
  }
}
