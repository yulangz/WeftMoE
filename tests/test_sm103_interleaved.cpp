// CPU test for the exact ticket mapping used by a scheduler domain.
#include <cassert>
#include <cstdint>
#include <vector>
#define WEFT_HOST_ASSERT(x) assert(x)
#include "fused/scheduler/mega_moe.cuh"

template <uint32_t A, uint32_t B>
void check(uint32_t blocks, uint32_t ring, uint32_t lead) {
    std::vector<uint32_t> first(blocks), second(blocks);
    for (uint32_t t = 0; t < (A + B) * blocks; ++t) {
        auto [fc1, m, n] = weftmoe::sm100::sched::interleaved_tile<A, B>(t, blocks, lead);
        assert(m < blocks);
        if (fc1) {
            assert(m < ring || second[m - ring] == B);
            assert(n < A && first[m]++ == n);
        } else {
            assert(first[m] == A);
            assert(n < B && second[m]++ == n);
        }
    }
    for (uint32_t m = 0; m < blocks; ++m)
        assert(first[m] == A && second[m] == B);
}

int main() {
    for (unsigned ring = 1; ring <= 32; ++ring)
        for (unsigned blocks : {ring + 1, 2 * ring, 5 * ring + 3})
            for (unsigned lead = 0; lead < ring; ++lead) {
                check<1, 1>(blocks, ring, lead);
                check<8, 16>(blocks, ring, lead);
                check<20, 14>(blocks, ring, lead);
                check<1, 32>(blocks, ring, lead);
            }
}
