#include <iostream>
#include <vector>

#include "generator.hpp"
#include "conv.hpp"

int main(int argc, char **argv) {
  if (argc < 3) {
    std::cout << "Usage: " << argv[0] << " <number-of-variables> <input-seed>\n";
    return EXIT_FAILURE;
  }

  const size_t n = std::stoull(argv[1]);
  const size_t seed = std::stoull(argv[2]);

  const std::vector<bool> f = generate_random_input(n, seed);

  const auto sol_time = run_solve(n, f).time_taken;
  
  std::cout << sol_time << std::endl;
}
