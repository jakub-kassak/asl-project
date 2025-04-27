#include <chrono>
#include <cstdint>
#include <vector>

struct uni_implicant {
  uint64_t vars;
  uint64_t dashes;
};

struct run_result {
  std::vector<uni_implicant> implicants;
  std::chrono::nanoseconds time_taken;
};

run_result run_solve(size_t n, const std::vector<bool>& f);
