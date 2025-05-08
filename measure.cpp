#include <cstdlib>
#include <format>
#include <iostream>
#include <string>
#include <vector>

#include "conv.hpp"
#include "generator.hpp"

#include "cost.h"
#include "memory.h"
#include <unistd.h>

operations global_operations = {.algo = 0, .support = 0};

using std::cout, std::endl;

int main(int argc, char **argv) {
  int opt;
  size_t seed = 0;
  double density = 0.5;
  bool verbose = false;

  const std::string help_msg =
      std::format("Usage: {} [-s <seed>|-d <density>|-v|-h] <n>", argv[0]);

  while ((opt = getopt(argc, argv, "s:d:vh")) != -1) {
    switch (opt) {
    case 's':
      if (optarg == nullptr || optarg[0] == '\0') {
        cout << "'-d' needs an input" << endl;
        exit(EXIT_FAILURE);
      }
      seed = std::stoull(optarg);
      break;
    case 'd':
      if (optarg == nullptr || optarg[0] == '\0') {
        cout << "'-d' needs an input" << endl;
        exit(EXIT_FAILURE);
      }
      density = std::stod(optarg);
      break;
    case 'v':
      verbose = true;
      break;
    case 'h':
      cout << help_msg << endl;
      return 0;
    default:
      cout << help_msg << endl;
      return 1;
    }
  }

  if (argc - optind != 1) {
    std::cout << help_msg << endl;
    exit(EXIT_FAILURE);
  }

  const int n = std::stoull(argv[optind]);

  const std::vector<bool> f = generate_random_input(n, seed, density);

  if (COST_ACTIVE) {
    global_operations.algo = 0;
    global_operations.support = 0;
  }

  const auto run_instance = run_solve(n, f, verbose);

  if (COST_ACTIVE) {
    if (verbose) {
      cout << "Algo Operations: " << global_operations.algo << endl;
      cout << "Support Operations: " << global_operations.support << endl;
    } else {
      cout << global_operations.algo << endl;
      cout << global_operations.support << endl;
    }
  } else if (MEMORY_ACTIVE) {
    cout << "Memory Tracking done." << endl;
  } else {
    if (verbose) {
      cout << "Took: " << run_instance.cycles_taken << " cycles" << endl;
      cout << "Took: "
           << std::chrono::duration_cast<std::chrono::nanoseconds>(
                  run_instance.time_taken)
                  .count()
           << " nanoseconds" << endl;
    } else {
      cout << run_instance.cycles_taken << endl;
      cout << std::chrono::duration_cast<std::chrono::nanoseconds>(
                  run_instance.time_taken)
                  .count()
           << endl;
    }
  }
}
