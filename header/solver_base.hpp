#ifndef QUINE_MCCLUSKEY_HPP
#define QUINE_MCCLUSKEY_HPP
/**
 * This is the interface to the reference implementation that
 * we didn't write ourselves but from GitHub (hellman/Quine-McCluskey).
 */

#include <bitset>
#include <vector>
#include <cstdint>
#include <functional>
#include <algorithm>

using std::vector;
using std::function;

typedef uint64_t HS_WORD;

// 2^8 = 256 bits for 3^5 = 243 bits
static constexpr uint64_t BITSET3_LOG2 = 8;
static constexpr uint64_t BITSET3_LOG3 = 5;
static constexpr uint64_t BITSET3_PER3 = 243;
typedef std::bitset<1ull << BITSET3_LOG2> BITSET3;

struct QuineMcCluskey {
    int n, h, n_h;
    size_t n_blocks;
    vector<BITSET3> S;

    QuineMcCluskey(int _n);

    void reserve(size_t amount);

    uint64_t get_RAM_usage() const;

    void set(uint64_t xbin);

    void run();

    void iter(function<void(uint64_t x)> const & func) const;

    void iter_sorted(function<void(uint64_t x)> const & func) const;
};

#endif // QUINE_MCCLUSKEY_HPP
