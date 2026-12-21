// Execute the device dependency algorithm on the CPU with equivalent C++ atomics.
#include <array>
#include <atomic>
#include <barrier>
#include <cassert>
#include <cstdint>
#include <memory>
#include <thread>
#include <vector>
#define WEFT_HOST_ASSERT(x) assert(x)
#include "fused/scheduler/mega_moe.cuh"

using namespace weftmoe::sm100;

struct HostAccess {
    static void toggle(const uint64_t* ptr, uint64_t bits) {
        std::atomic_ref(*const_cast<uint64_t*>(ptr)).fetch_xor(bits, std::memory_order_release);
    }
    static uint64_t load(const uint64_t* ptr) {
        return std::atomic_ref(*const_cast<uint64_t*>(ptr)).load(std::memory_order_acquire);
    }
};

// Release the last missing bit only after the reader observes the old
// value. A read of an unrelated word or a wait on padding fails promptly.
struct DelayedBit {
    static inline uint64_t* delayed;
    static inline uint64_t bit;
    static inline unsigned reads;
    static uint64_t load(const uint64_t* ptr) {
        const uint64_t value = *ptr;
        assert(++reads <= 3);
        if (ptr == delayed && bit) {
            *delayed ^= bit;
            bit = 0;
        }
        return value;
    }
};

template <unsigned Blocks, unsigned K>
void check_wait() {
    using Dependency = sched::L2KBlockDependency<Blocks * 128, 128, K, DelayedBit>;
    constexpr unsigned group = K / 64;
    for (unsigned lap : {0, 1}) {
        for (unsigned missing = 0; missing < Blocks; ++missing) {
            const unsigned start = missing / group * group;
            std::array<uint64_t, Dependency::kWords> snapshot{};
            // Leave all unrelated bits in their previous generation.
            for (unsigned b = 0; b < Blocks; ++b) {
                bool ready = b >= start && b < start + group && b != missing;
                if (ready != bool(lap)) snapshot[b / 64] |= uint64_t(1) << (b % 64);
            }
            DelayedBit::delayed = &snapshot[missing / 64];
            DelayedBit::bit = uint64_t(1) << (missing % 64);
            DelayedBit::reads = 0;
            Dependency(snapshot.data(), lap).wait(start / group);
            const bool straddles = start / 64 != (start + group - 1) / 64;
            assert(DelayedBit::reads == 2u + straddles && DelayedBit::bit == 0);
        }
    }
}

template <unsigned Blocks, unsigned K>
void check(layout::Workspace ws) {
    using Dependency = sched::L2KBlockDependency<Blocks * 128, 128, K, HostAccess>;
    constexpr unsigned words = (Blocks + 63) / 64, group = K / 64;
    static_assert(Dependency::kWords == words);
    static_assert(Blocks % group == 0);
    check_wait<Blocks, K>();
    constexpr unsigned slots = 3;
    auto ptr = [&](unsigned slot) { return ws.get_l2_full_mask_ptr<words>(slot); };
    assert(ptr(1) == ptr(0) + words);
    assert(reinterpret_cast<uintptr_t>(ptr(0)) % alignof(uint64_t) == 0);
    const unsigned last = layout::MegaMoESignals::kNumMaxRingBlocks / words - 1;
    assert(ptr(last) + words <= ws.signals->l2_full_mask + layout::MegaMoESignals::kNumMaxRingBlocks);
    constexpr uint64_t sentinel = 0xa55a01;
    *ptr(slots) = sentinel;

    // Four publishers race on each word. Two readers visit K groups in
    // opposite directions. A slot cannot be reused until all consumers retire.
    std::array<std::atomic<unsigned>, Blocks> payload{};
    constexpr unsigned producers = 4, consumers = 2;
    std::barrier retired(producers + consumers);
    std::vector<std::thread> threads;
    for (unsigned worker = 0; worker < producers + consumers; ++worker) {
        threads.emplace_back([&, worker] {
            for (unsigned launch = 0; launch < 2; ++launch) {
                for (unsigned block = 0; block < 7 * slots + 1; ++block) {
                    const unsigned generation = block / slots, tag = 1 + block + 100 * launch;
                    auto* mask = ptr(block % slots);
                    if (worker < producers) {
                        for (unsigned b = worker; b < Blocks; b += producers) {
                            unsigned n = Blocks - 1 - b;
                            payload[n].store(tag, std::memory_order_relaxed);
                            Dependency::arrive(mask, n);
                        }
                    } else {
                        Dependency dependency(mask, generation);
                        for (unsigned g = 0; g < Blocks / group; ++g) {
                            const unsigned k = worker == producers ? g : Blocks / group - 1 - g;
                            dependency.wait(k);
                            for (unsigned b = k * group; b < (k + 1) * group; ++b)
                                assert(payload[b].load(std::memory_order_relaxed) == tag);
                        }
                    }
                    retired.arrive_and_wait();
                    if (!worker) {
                        for (unsigned w = 0; w < words; ++w) {
                            uint64_t expected = 0;
                            if (!(generation & 1))
                                for (unsigned b = 0; b < 64 && 64 * w + b < Blocks; ++b)
                                    expected |= uint64_t(1) << b;
                            assert(mask[w] == expected);
                        }
                    }
                    retired.arrive_and_wait();
                }
                if (!worker) {
                    for (unsigned slot = 0; slot < slots; ++slot) {
                        Dependency::clear(ptr(slot));
                        for (unsigned w = 0; w < words; ++w) assert(ptr(slot)[w] == 0);
                    }
                    assert(*ptr(slots) == sentinel);
                }
                retired.arrive_and_wait();
            }
        });
    }
    for (auto& thread : threads) thread.join();
    *ptr(slots) = 0;
}

int main() {
    auto signals = std::make_unique<layout::MegaMoESignals>();
    layout::Workspace ws{};
    ws.signals = signals.get();
    check<8, 64>(ws);      // I=512
    check<64, 64>(ws);     // I=4096
    check<64, 256>(ws);
    check<66, 64>(ws);     // I=4224
    check<66, 128>(ws);
    check<128, 64>(ws);    // I=8192
    check<128, 256>(ws);
    check<130, 128>(ws);   // I=8320
    check<132, 256>(ws);   // I=8448
    check<256, 64>(ws);    // I=16384
    check<256, 256>(ws);
    check<132, 192>(ws);   // Synthetic straddling groups at bits 63 and 126.
}
