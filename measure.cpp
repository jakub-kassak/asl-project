#include <cmath>
#include <cstdlib>
#include <format>
#include <iostream>
#include <string>
#include <vector>

#include "conv.hpp"
#include "generator.hpp"

#include "cost.h"
#include "memory.h"
#include "timing.h"
#include <unistd.h>

operations global_operations = {.algo = 0, .support = 0};

int timings_count = 0;
timing timings[TIMING_CAPACITY];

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
        cout << "'-s' needs an input" << endl;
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
    global_operations.A = 0;
    global_operations.B = 0;
    global_operations.C = 0;
    global_operations.D = 0;
  } else if (TIMING_ACTIVE) {
    timings_count = 0;
  }

  const auto run_instance = run_solve(n, f, verbose, true);

  if (COST_ACTIVE) {
    if (verbose) {
      cout << "Algo Operations: " << global_operations.algo << endl;
      cout << "Support Operations: " << global_operations.support << endl;
      cout << "A Operations: " << global_operations.A << endl;
      cout << "B Operations: " << global_operations.B << endl;
      cout << "C Operations: " << global_operations.C << endl;
      cout << "D Operations: " << global_operations.D << endl;
    } else {
      cout << global_operations.algo << " ops" << endl;
      cout << global_operations.support << " ops" << endl;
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
      cout << endl << "Internal measurements: " << timings_count << endl;
      if (timings_count > 0) {
        cout << timings[0].name << ": 0 (start)" << endl;
      }
      for (int i = 1; i < timings_count; i++) {
        uint64_t since_start = timings[i].time - timings[0].time;
        uint64_t delta = timings[i].time - timings[i - 1].time;

        cout << timings[i].name << ": " << delta
             << "\t(log: " << std::log(delta)
             << ",\tsince start:" << since_start << ")" << endl;
      }
    } else {
      cout << run_instance.cycles_taken << " cycles " << endl;
      cout << std::chrono::duration_cast<std::chrono::nanoseconds>(
                  run_instance.time_taken)
                  .count()
           << " ns" << endl;
    }
  }
}
