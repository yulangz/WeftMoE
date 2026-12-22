// CPU test for the exact ticket mapping used by a scheduler domain.
#include <cassert>
#include <cstdint>
#include <vector>
#define WEFT_HOST_ASSERT(x) assert(x)
#include "fused/scheduler/mega_moe.cuh"

template <uint32_t A, uint32_t B>
void check(uint32_t blocks, uint32_t ring, uint32_t lead) {
    const auto drain = weftmoe::sm100::sched::interleaved_drain<A, B>(blocks, lead);
    std::vector<uint32_t> first(blocks), second(blocks);
    for (uint32_t t = 0; t < (A + B) * blocks; ++t) {
        auto [fc1, m, n] = weftmoe::sm100::sched::interleaved_tile<A, B>(t, blocks, lead);
        assert(m < blocks);
        if (t + 1 == drain) assert(fc1 && m == blocks - 1 && n == A - 1);
        if (t >= drain) {
            // A cluster can already be waiting on the final local FC2.
            // A stolen task must neither produce its inputs nor release a
            // slot needed by a producer for that block.
            assert(!fc1 && m + ring >= blocks);
        }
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
    // I=8320 with affinity pads 65 FC1 clusters to 33 per domain. With
    // 70 M blocks and 8 slots, ticket 2348 is a producer for the last FC2.
    using namespace weftmoe::sm100::sched;
    constexpr auto producer = interleaved_tile<33, 1>(2348, 70, 4);
    static_assert(producer.first && producer.block == 69 && producer.column == 6);
    static_assert(2348 < interleaved_drain<33, 1>(70, 4));
    check<33, 1>(70, 8, 4);
    // Bounded FP8 inference with an uneven split across the two domains.
    constexpr ScheduleColumns fp8(2 * 640, 1024, true);
    static_assert(fp8.domains == 2 && fp8.first == 1536 && fp8.second == 1024);
    check<3, 2>(44, 11, 5);
    // Both stages have a padded column. A cluster with the final FC2
    // cannot steal the peer's last real FC1 column for the same block.
    constexpr ScheduleColumns wide(2 * 1408, 2304, true);
    static_assert(wide.domains == 2 && wide.first == 3072 && wide.second == 2560);
    constexpr auto last_fc2 = interleaved_tile<6, 5>(2199, 200, 20);
    constexpr auto peer_fc1 = interleaved_tile<6, 5>(2093, 200, 20);
    static_assert(!last_fc2.first && last_fc2.block == 199);
    static_assert(peer_fc1.first && peer_fc1.block == last_fc2.block && peer_fc1.column == 4);
    static_assert(2093 < interleaved_drain<6, 5>(200, 20));
    check<6, 5>(200, 40, 20);
    for (unsigned ring = 1; ring <= 32; ++ring)
        for (unsigned blocks : {ring + 1, 2 * ring, 5 * ring + 3})
            for (unsigned lead = 0; lead < ring; ++lead) {
                check<1, 1>(blocks, ring, lead);
                check<8, 16>(blocks, ring, lead);
                check<20, 14>(blocks, ring, lead);
                check<1, 32>(blocks, ring, lead);
            }
}
