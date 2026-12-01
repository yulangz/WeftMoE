#pragma once

namespace weftmoe_training::local {

constexpr unsigned kM = 128U, kN = forward_tuning::kFc1TileN, kK = 64U;
constexpr unsigned kThreads = 384U, kMathThreads = 256U;
constexpr unsigned kPullBufferBytes = 4096U;
constexpr bool kFP8NetworkRowScales = forward_tuning::kMainHidden < 4096U &&
    forward_tuning::kMainHidden % 512U == 0U;
constexpr unsigned kStages = forward_tuning::kStaticV4Fc1Stages;
constexpr unsigned kFc1Tiles = 2U * forward_tuning::kMainIntermediate / kN;
constexpr unsigned kFc2Tiles = forward_tuning::kMainHidden / kN;
using Resources =
    unified_worker_tuning::Resources<384, 96, 288, 208, 80, 80, 4096, 1>;
using Barrier = cutlass::arch::ClusterTransactionBarrier;
using Mma = hopper::BF16Mma<kN>;

// The peer CTA's TMA producer publishes one descriptor per CTA. Each of the
// nine consumer warps in both CTAs acknowledges before a slot can be reused.
struct ClusterTasks {
  alignas(16) uint4 info[2][2];
  Barrier full[2], empty[2];
};

// Input stages never alias the epilogue. The producer can prefetch the next
// task while math writes the previous task's SwiGLU or remote contribution.
struct Shared {
  alignas(1024) transport::BFloat16 a[kStages][kM * kK];
  alignas(1024) transport::BFloat16 b[kStages][kN * kK];
  alignas(1024) transport::BFloat16 output[kM * kN];
  alignas(1024) unsigned char pull[3][kPullBufferBytes];
  Barrier full[kStages], empty[kStages], pull_full[3];
  ClusterTasks tasks;
};

// Block weights need two scales per N128 for interleaved gate/up, rather
// than a sparse N-element scale plane.
inline constexpr unsigned kFP8ScaleElements = kM + 2U * (kN / 128U);
inline constexpr std::size_t kFP8SharedBytes = sizeof(Shared) + kStages * kFP8ScaleElements * sizeof(float);
__device__ __forceinline__ float *fp8_scales(Shared &s, unsigned stage) {
  return reinterpret_cast<float *>(reinterpret_cast<unsigned char *>(&s) + sizeof(Shared)) +
      stage * kFP8ScaleElements;
}

struct Task {
  unsigned expert, block, column, rows, row, generation;
  bool fc2;
  bool padding = false;
};

constexpr unsigned kFc1Pairs = kFc1Tiles / 2;
constexpr unsigned kFc2Pairs = (kFc2Tiles + 1) / 2;
constexpr unsigned kFc2Readers = 2 * kFc2Pairs;

#if defined(CUTE_ARCH_MMA_SM90A_ENABLED)
struct TaskReader {
  unsigned sequence = 0, next_rows = 0;
  const unsigned depth;
  __device__ explicit TaskReader(const ForwardKernelArgs &a) : depth(a.ring.depth) {}
  __device__ bool next(Task &t) {
    if (next_rows) {
      ++t.block;
      t.rows = next_rows;
      t.row += kM;
      if (t.row == depth * kM) {
        t.row = 0;
        ++t.generation;
      }
      next_rows = 0;
      return true;
    }
    extern __shared__ __align__(1024) unsigned char storage[];
    auto &q = reinterpret_cast<Shared *>(storage)->tasks;
    const unsigned stage = sequence % 2;
    q.full[stage].wait((sequence / 2) % 2);
    // tile carries expert, canonical M block, N tile and valid M. ring
    // carries physical row, generation, phase and canonical row offset.
    const uint4 tile = q.info[stage][0], ring = q.info[stage][1];
    t = {tile.x, tile.y, tile.z, min(kM, tile.w), ring.x, ring.y, ring.z != 0};
    // An odd final FC2 column still needs two multicast participants.
    // The peer loads the same column and retires its reads without storing.
    if constexpr (kFc2Tiles % 2) {
      t.padding = t.fc2 && t.column == kFc2Tiles;
      if (t.padding) --t.column;
    }
    next_rows = tile.w - t.rows;
    __syncwarp();
    if ((threadIdx.x % 32) == 0) q.empty[stage].arrive(1);
    ++sequence;
    return tile.w != 0;
  }
};

__device__ inline void publish_descriptor(ClusterTasks &q, unsigned stage, unsigned rank,
                                          uint4 tile, uint4 ring) {
  const auto barrier = cute::set_block_rank(cute::cast_smem_ptr_to_uint(&q.full[stage]), rank);
  const auto dst = cute::set_block_rank(cute::cast_smem_ptr_to_uint(q.info[stage]), rank);
  q.full[stage].arrive_and_expect_tx(2 * sizeof(uint4), rank);
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.u32 [%0], {%1,%2,%3,%4}, [%5];"
               :: "r"(dst), "r"(tile.x), "r"(tile.y), "r"(tile.z), "r"(tile.w), "r"(barrier) : "memory");
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.u32 [%0], {%1,%2,%3,%4}, [%5];"
               :: "r"(dst + 16), "r"(ring.x), "r"(ring.y), "r"(ring.z), "r"(ring.w), "r"(barrier) : "memory");
}

// Claim only after the descriptor slot is free. A bounded ring can be
// smaller than the unconstrained live frontier. In that case, advance the
// other phase whenever the preferred task still needs an unissued producer
// or an unissued reader of the previous generation of its physical slot.
__device__ inline unsigned claim_phase_pair(const ForwardKernelArgs &a, unsigned blocks, unsigned depth,
                                             bool &fc2) {
  auto *state = a.ring.state;
  const bool prefer_fc2 = fc2;
  unsigned x = atomicAdd(&state->forward_fc1_head, 0u);
  unsigned y = atomicAdd(&state->forward_fc2_head, 0u);
  while (true) {
    const unsigned xb = x / kFc1Pairs, yb = y / kFc2Pairs;
    if (xb >= blocks && yb >= blocks) return ~0u;
    const bool x_ok = xb < blocks && (xb < depth || xb - depth < yb);
    const bool y_ok = yb < blocks && yb < xb;
    fc2 = y_ok && (prefer_fc2 || !x_ok);
    if (x_ok || y_ok) {
      auto &index = fc2 ? y : x;
      const auto observed = atomicCAS(fc2 ? &state->forward_fc2_head : &state->forward_fc1_head,
                                      index, index + 1);
      if (observed == index) return index;
    }
    x = atomicAdd(&state->forward_fc1_head, 0u);
    y = atomicAdd(&state->forward_fc2_head, 0u);
  }
}

// Notify publishes the M128 block prefix and, for M256 tickets, a separate
// group prefix rounded at each expert boundary. Cache the first 32 ranges in
// warp registers; search the group prefix cooperatively for later experts.
template <unsigned Fc1Burst, unsigned Fc2Burst, unsigned TaskM>
struct PeerProducerSchedule : TaskReader {
  static_assert(Fc1Burst >= 1 && Fc1Burst <= 4);
  static_assert(Fc2Burst >= 1 && Fc2Burst <= 4);
  static_assert(TaskM == kM || TaskM == 2 * kM);
  const ForwardKernelArgs &a;
  unsigned groups, group_begin, group_end, block_begin, rows;
  unsigned warm, phase_ticket = 0;
  bool guarded, first_drained = false;
  const unsigned slices;
  const std::uint64_t *group_prefix;

  __device__ explicit PeerProducerSchedule(const ForwardKernelArgs &args)
      : TaskReader(args), a(args), slices(args.ring.depth >= 2 ? TaskM / kM : 1),
        group_prefix(slices == 1 ? args.ring.expert_blocks : args.ring.expert_m256) {
    const unsigned lane = threadIdx.x % 32, owned = a.dispatch.sizes.owned_expert_count;
    rows = lane < owned ? a.ring.expert_rows[lane] : 0;
    block_begin = lane < owned ? a.ring.expert_blocks[lane] : 0;
    group_begin = lane < owned ? group_prefix[lane] : 0;
    group_end = lane < owned ? group_prefix[lane + 1] : 0;
    groups = group_prefix[owned];
    // Seed enough complete FC1 groups for one wave of FC2 pairs.
    const unsigned clusters = gridDim.x / 2;
    const unsigned initial = ((clusters + kFc2Pairs - 1) / kFc2Pairs) * kFc1Pairs;
    warm = max(2u, (initial + clusters - 1) / clusters);
    // Check both frontiers whenever X/S can wrap or FC2 could outrun FC1.
    guarded = a.ring.state->blocks > a.ring.depth || Fc2Burst * kFc1Pairs > kFc2Pairs;
  }

  // Find the last start <= g. Equal starts skip empty experts. Each ballot
  // reduces the candidate range to at most ceil((end - begin) / 32).
  __device__ unsigned tail_expert(unsigned g, unsigned lane) const {
    unsigned begin = 32, end = a.dispatch.sizes.owned_expert_count;
    while (end - begin > 1) {
      const unsigned stride = (end - begin + 31) / 32;
      const unsigned probe = begin + (lane + 1) * stride;
      const auto mask = __ballot_sync(~0u, probe < end && group_prefix[probe] <= g);
      begin += __popc(mask) * stride;
      end = min(end, begin + stride);
    }
    return begin;
  }

  __device__ void issue(ClusterTasks &q, unsigned seq) {
    const unsigned lane = threadIdx.x % 32;
    const unsigned stage = seq % 2, phase = (seq / 2) % 2;
    q.empty[stage].wait(phase ^ 1u);
    bool fc2 = !warm && phase_ticket < Fc2Burst;
    unsigned pair = 0;
    if (!lane) {
      if (guarded) {
        pair = claim_phase_pair(a, groups, a.ring.depth / slices, fc2);
      } else {
        auto *state = a.ring.state;
        fc2 |= first_drained;
        if (!fc2) {
          pair = atomicAdd(&state->forward_fc1_head, 1u);
          first_drained = fc2 = pair >= groups * kFc1Pairs;
        }
        if (fc2) {
          pair = atomicAdd(&state->forward_fc2_head, 1u);
          if (pair >= groups * kFc2Pairs) pair = ~0u;
          else {
            const unsigned required = (pair / kFc2Pairs + 1) * kFc1Pairs;
            unsigned claimed;
            do {
              asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];"
                           : "=r"(claimed) : "l"(&state->forward_fc1_head) : "memory");
            } while (claimed < required);
          }
        }
      }
    }
    pair = __shfl_sync(~0u, pair, 0);
    fc2 = __shfl_sync(~0u, unsigned(fc2), 0);
    uint4 tile{}, ring{};
    if (pair != ~0u) {
      const auto columns = fc2 ? kFc2Pairs : kFc1Pairs;
      const auto g = pair / columns;
      const unsigned owners = __ballot_sync(~0u, group_begin <= g && g < group_end);
      unsigned expert, start, count, offset;
      if (owners) {
        expert = __ffs(owners) - 1;
        start = __shfl_sync(~0u, block_begin, expert);
        offset = __shfl_sync(~0u, group_begin, expert);
        count = __shfl_sync(~0u, rows, expert);
      } else {
        expert = tail_expert(g, lane);
        offset = group_prefix[expert];
        count = a.ring.expert_rows[expert];
        start = a.ring.expert_blocks[expert];
      }
      const unsigned first_block = (g - offset) * slices;
      const unsigned block = start + first_block;
      tile = make_uint4(expert, block, 2 * (pair % columns) + lane,
                        min(slices * kM, count - first_block * kM));
      ring = make_uint4(block % a.ring.depth * kM, block / a.ring.depth + 1, fc2, 0);
      if (warm) {
        --warm;
      } else if (fc2) {
        phase_ticket = min(phase_ticket + 1, Fc2Burst);
      } else if constexpr (Fc1Burst == 1) {
        phase_ticket = 0;
      } else {
        phase_ticket = max(phase_ticket, Fc2Burst) + 1;
        if (phase_ticket == Fc2Burst + Fc1Burst) phase_ticket = 0;
      }
    }
    if (lane < 2) publish_descriptor(q, stage, lane, tile, ring);
    __syncwarp();
  }
  // Publish before consuming the ticket locally. Both M128 slices of an M256
  // task reuse one descriptor and advance the same physical ring cursor.
  __device__ bool next(Task &t) {
    if (next_rows) return TaskReader::next(t);
    extern __shared__ __align__(1024) unsigned char storage[];
    auto &q = reinterpret_cast<Shared *>(storage)->tasks;
    const unsigned seq = sequence;
    issue(q, seq);
    if (TaskReader::next(t)) return true;
    // Both CTAs must consume the terminal descriptor before DSM is retired.
    q.empty[seq % 2].wait((seq / 2) % 2);
    return false;
  }
};
#endif

__device__ __forceinline__ void arrive(std::uint64_t &word, unsigned count) {
  reduce_add_release_device(reinterpret_cast<unsigned long long *>(&word),
                            count);
}

} // namespace weftmoe_training::local
