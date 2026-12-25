#pragma once
// DYX1 is a bitwise BF16 transport. Only the receiver's original
// pack_backward_input generates NVFP4 codes and their two sets of scales.
#if !defined(WEFT_USE_GIN) || defined(WEFT_ORDERED_GRADIENT)
#error "Exact dY requires single-window four-node GIN without two-node ordered return"
#endif

namespace weftmoe::sm100::exact_dy {
constexpr uint32_t magic = 0x31585944; // "DYX1" in little endian

CUTLASS_DEVICE size_t body_offset(size_t blocks) {
    return (16 + 4 * blocks + 15) & ~size_t(15);
}

// In the worst case all 128-element blocks are raw. Keep space for
// their descriptions even then. Mirrored by blackwell_gin.dy_exact_stride.
template <int H> CUTLASS_DEVICE size_t stride(const BackwardWindow &w) {
    static_assert(H % 128 == 0);
    return (16 + size_t(w.cap) * (H / 128) * 260 + 127) & ~size_t(127);
}

#ifdef WEFT_GIN_DY_ACTIVE
// The dX return skips its own destination, including in relay mode.
// Each peer needs a disjoint slot through the final GIN flush.
CUTLASS_DEVICE size_t send_start(const BackwardWindow &w) {
    return size_t(w.send) + w.node * w.live_stride;
}

template <int H> CUTLASS_DEVICE void init(const BackwardWindow &w) {
    const size_t span = stride<H>(w), start = send_start(w);
    assert(w.nodes == 4 && w.live && w.rows <= w.cap);
    assert(span * 4 <= size_t(w.send) && span * 4 <= size_t(w.live_stride));
    assert(start + span * 4 <= size_t(w.recv));
    // One thread resets all three independent ticket counters before
    // the existing initial grid barrier, including on graph replay.
#pragma unroll
    for (int peer = 0; peer < 4; ++peer) {
        if (peer == w.node) continue;
        const unsigned rows = w.live[8 * w.cap + peer];
        assert(rows <= w.rows);
        const uint32_t blocks = rows * (H / 128);
        auto *header = reinterpret_cast<uint32_t *>(w.buffer + start + peer * span);
        header[0] = magic;
        header[1] = rows;
        header[2] = blocks;
        header[3] = 0;
        for (size_t i = blocks; i % 4; ++i)
            header[4 + i] = 0;
    }
}
#else
// Called before the kernel's initial grid rendezvous. The source owns its
// own broadcast slice, so the counter is reset once on every graph replay.
template <int H> CUTLASS_DEVICE void init(const BackwardWindow &w) {
    const uint32_t blocks = w.rows * (H / 128);
    auto *header = reinterpret_cast<uint32_t *>(w.buffer + w.node * stride<H>(w));
    header[0] = magic;
    header[1] = w.rows;
    header[2] = blocks;
    header[3] = 0;
    for (size_t i = blocks; i % 4; ++i)
        header[4 + i] = 0;
}
#endif

CUTLASS_DEVICE uint2 read_bits(const uint16_t *src, int64_t inner) {
    if (inner == 1 && (reinterpret_cast<uintptr_t>(src) & 7) == 0)
        return *reinterpret_cast<const uint2 *>(src);
    // Never convert through float, even on a noncontiguous gradient.
    return make_uint2(uint32_t(src[0]) | (uint32_t(src[inner]) << 16),
                      uint32_t(src[2 * inner]) | (uint32_t(src[3 * inner]) << 16));
}

// One warp owns one block. The 192-byte body has a stable index. Only
// raw blocks reserve a 64-byte suffix, so no prefix scan or host copy is
// needed to discover the packet length.
#ifdef WEFT_GIN_DY_ACTIVE
template <int H, int SMs, class Comm>
CUTLASS_DEVICE void pack(const BackwardWindow &w, Comm &comm, int peer, int reserved) {
    if (int(blockIdx.x) < reserved) return;
    const auto &io = comm.io;
    const int lane = comm.tid % 32;
    constexpr int width = H / 128;
    const size_t rows = w.live[8 * w.cap + peer];
    if (!rows) return;
    const size_t blocks = rows * width;
    auto *packet = w.buffer + send_start(w) + peer * stride<H>(w);
    auto *header = reinterpret_cast<uint32_t *>(packet);
    auto *body = packet + body_offset(blocks);
    auto *tail = body + blocks * 192;
    // Each warp tests one original row position before loading BF16.
    // Repeated experts on one peer share exactly one compact row.
    for (size_t index = (blockIdx.x - reserved) * 4 + comm.tid / 32;
         index < size_t(w.rows) * width; index += (SMs - reserved) * 4) {
        const int row = index / width, col = index % width * 128 + lane * 4;
        const unsigned pos = w.live[peer * w.cap + row];
        if (!pos) continue;
        if (pos > rows) {
            assert(false && "Invalid sparse DYX1 send map");
            continue;
        }
        const size_t b = size_t(pos - 1) * width + index % width;
#else
template <int H, int SMs, class Comm>
CUTLASS_DEVICE void pack(const BackwardWindow &w, Comm &comm) {
    const auto &io = comm.io;
    const int lane = comm.tid % 32;
    const size_t blocks = w.rows * (H / 128);
    auto *packet = w.buffer + w.node * stride<H>(w);
    auto *header = reinterpret_cast<uint32_t *>(packet);
    auto *body = packet + body_offset(blocks);
    auto *tail = body + blocks * 192;
    for (size_t b = blockIdx.x * 4 + comm.tid / 32; b < blocks; b += SMs * 4) {
        const int row = b / (H / 128), col = b % (H / 128) * 128 + lane * 4;
#endif
        const auto *src = reinterpret_cast<const uint16_t *>(io.dy) + int64_t(row) * io.dy_stride + col * io.dy_inner;
        const uint2 raw = read_bits(src, io.dy_inner);

        // Code zero denotes either signed zero. Every nonzero bit pattern
        // (including subnormals and NaNs) needs one of 15 consecutive
        // exponent codes. The sign and all seven fraction bits are verbatim.
        const unsigned v[4] = {raw.x & 65535, raw.x >> 16, raw.y & 65535, raw.y >> 16};
        unsigned lo = 255, hi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned e = (v[j] >> 7) & 255;
            if (v[j] & 0x7fff) lo = min(lo, e);
            hi = max(hi, e);
        }
        hi = __reduce_max_sync(0xffffffff, hi);
        const unsigned base = hi > 14 ? hi - 14 : 0;
        auto *dst = body + b * 192;
        if (__any_sync(0xffffffff, lo < base)) {
            unsigned ticket = 0;
            if (!lane) {
                ticket = atomicAdd(header + 3, 1u);
                header[4 + b] = ~ticket;
            }
            ticket = __shfl_sync(0xffffffff, ticket, 0);
            assert(ticket < blocks);
            // At most one reservation per block. The last 8 lanes own
            // the suffix, in exactly the original byte order.
            if (lane < 24)
                reinterpret_cast<uint2 *>(dst)[lane] = raw;
            else
                reinterpret_cast<uint2 *>(tail + size_t(ticket) * 64)[lane - 24] = raw;
        } else {
            unsigned sm = 0, codes = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned e = (v[j] >> 7) & 255;
                const unsigned code = (v[j] & 0x7fff) ? e - base + 1 : 0;
                codes |= code << (4 * j);
                sm |= ((v[j] & 127) | ((v[j] >> 8) & 128)) << (8 * j);
            }
            if (!lane) header[4 + b] = base;
            reinterpret_cast<uint32_t *>(dst)[lane] = sm;
            reinterpret_cast<uint16_t *>(dst + 128)[lane] = codes;
        }
    }
}

CUTLASS_DEVICE uint2 expand(unsigned sm, unsigned codes, unsigned base) {
    unsigned v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned byte = (sm >> (8 * j)) & 255;
        const unsigned code = (codes >> (4 * j)) & 15;
        const unsigned e = code ? base + code - 1 : 0;
        v[j] = ((byte & 128) << 8) | (e << 7) | (byte & 127);
    }
    return make_uint2(v[0] | (v[1] << 16), v[2] | (v[3] << 16));
}

template <int H, int SMs>
CUTLASS_DEVICE void unpack(const BackwardWindow &w, int peer, int tid, int reserved) {
    if (int(blockIdx.x) < reserved) return;
    const auto *packet = w.buffer + peer * stride<H>(w);
    const auto *header = reinterpret_cast<const uint32_t *>(packet);
    const size_t blocks = header[2], count = header[3];
    if (header[0] != magic || header[1] > w.cap || blocks != size_t(header[1]) * (H / 128) || count > blocks) {
        assert(false && "Malformed DYX1 header");
        return;
    }
    const auto *body = packet + body_offset(blocks);
    const auto *tail = body + blocks * 192;
    auto *target = reinterpret_cast<uint2 *>(w.dy_stage) + peer * w.cap * (H / 4);
    const int lane = tid % 32;
    if (!blocks) return;
    // Four independent bodies per warp. Narrow for short rows so that a
    // batch never straddles a skipped row or runs past the final packet.
    constexpr int width = H / 128;
    constexpr int batch = width % 4 == 0 ? 4 : (width % 2 == 0 ? 2 : 1);
#ifdef WEFT_GIN_DY_ACTIVE
    const size_t warp = (blockIdx.x - reserved) * 4 + tid / 32;
#pragma unroll 1
    for (size_t out = warp * batch; out < size_t(w.cap) * width; out += (SMs - reserved) * 4 * batch) {
        const int row = out / width;
        const unsigned pos = w.live[(4 + peer) * w.cap + row];
        if (!pos) continue;
        if (pos > header[1]) {
            assert(false && "Invalid sparse DYX1 receive map");
            continue;
        }
        const size_t first = size_t(pos - 1) * width + out % width;
#else
    // Read several independent bodies before testing descriptors. Every
    // block, including a raw escape, has 192 bytes at this fixed address.
    // Only the extra 64-byte suffix must wait for its ticket. No load may
    // touch the unused end of a received slice, even for an uneven peer.
    size_t first = ((blockIdx.x - reserved) * 4 + tid / 32) * batch;
#pragma unroll 1
    for (; first + batch <= blocks; first += (SMs - reserved) * 4 * batch) {
#endif
        unsigned desc[batch], sm[batch], codes[batch];
#pragma unroll
        for (int j = 0; j < batch; ++j) {
            const auto *src = body + (first + j) * 192;
            desc[j] = header[4 + first + j];
            sm[j] = reinterpret_cast<const uint32_t *>(src)[lane];
            codes[j] = reinterpret_cast<const uint16_t *>(src + 128)[lane];
        }
#pragma unroll
        for (int j = 0; j < batch; ++j) {
            const size_t b = first + j;
            uint2 value = expand(sm[j], codes[j], desc[j]);
            if (desc[j] > 241) {
                const unsigned ticket = ~desc[j];
                if (ticket >= count) {
                    assert(false && "Malformed DYX1 suffix ticket");
                    continue;
                }
                value = lane < 24 ? reinterpret_cast<const uint2 *>(body + b * 192)[lane] :
                                    reinterpret_cast<const uint2 *>(tail + size_t(ticket) * 64)[lane - 24];
            }
#ifdef WEFT_GIN_DY_ACTIVE
            target[(out + j) * 32 + lane] = value;
#else
            target[b * 32 + lane] = value;
#endif
        }
    }
}

#ifdef WEFT_GIN_DY_ACTIVE
template <int H, int SMs, class Comm>
CUTLASS_DEVICE void copy_self(const BackwardWindow &w, Comm &comm, int reserved) {
    if (int(blockIdx.x) < reserved) return;
    const auto &io = comm.io;
    auto *dst = reinterpret_cast<uint2 *>(w.dy_stage) + w.node * w.cap * (H / 4);
    const size_t tid = (blockIdx.x - reserved) * 128 + comm.tid;
    for (size_t i = tid; i < size_t(w.rows) * (H / 4); i += (SMs - reserved) * 128) {
        const int row = i / (H / 4), col = i % (H / 4) * 4;
        const auto *src = reinterpret_cast<const uint16_t *>(io.dy) + int64_t(row) * io.dy_stride + col * io.dy_inner;
        dst[i] = read_bits(src, io.dy_inner);
    }
}

template <int H, int SMs, class Comm>
CUTLASS_DEVICE void dispatch(const BackwardRail &rail, Comm &comm) {
    const auto &w = rail.windows[0];
    const auto &link = *reinterpret_cast<const GinConnection *>(w.connection);
    const int reserved = (link.contexts + 3) / 4;
    assert(!rail.windows[1].connection && reserved < SMs);
    const size_t start = send_start(w), span = stride<H>(w);
    pack<H, SMs>(w, comm, (w.node + 1) % 4, 0);
    comm.grid_sync();
    auto bytes = [&](int peer) {
        const auto *header = reinterpret_cast<const volatile uint32_t *>(w.buffer + start + peer * span);
        const size_t blocks = header[2];
        return body_offset(blocks) + blocks * 192 + size_t(header[3]) * 64;
    };
    // A grid barrier publishes the next source and acquires the last
    // receive. Issuers touch neither. Empty directions still send a header.
#pragma unroll 1
    for (int hop = 1; hop <= 3; ++hop) {
        const int stripe = blockIdx.x * 4 + comm.tid / 32;
        if (!(comm.tid % 32) && stripe < link.contexts)
            exchange_stripe(link.comm, link.windows, start, 0, span, bytes, false,
                            link.contexts, stripe, link.drain, hop);
        if (hop > 1)
            unpack<H, SMs>(w, (w.node + 5 - hop) % 4, comm.tid, reserved);
        if (hop < 3)
            pack<H, SMs>(w, comm, (w.node + hop + 1) % 4, reserved);
        else
            copy_self<H, SMs>(w, comm, reserved);
        comm.grid_sync();
    }
    unpack<H, SMs>(w, (w.node + 1) % 4, comm.tid, 0);
    comm.template sync<61>();
}
#else
template <int H, int SMs, class Comm>
CUTLASS_DEVICE void dispatch(const BackwardRail &rail, Comm &comm) {
    const auto &w = rail.windows[0];
    assert(w.nodes == 4 && !rail.windows[1].connection && !w.live && w.rows <= w.cap);
    const size_t span = stride<H>(w);
    assert(span * 4 <= size_t(w.send));
    pack<H, SMs>(w, comm);
    comm.grid_sync();
    // Read the completed device counter only after every pack warp has
    // published its descriptors and tail. Credit and signal logic is GIN's.
    const auto *header = reinterpret_cast<const volatile uint32_t *>(w.buffer + w.node * span);
    auto bytes = [&](int) {
        const size_t blocks = w.rows * (H / 128);
        return body_offset(blocks) + blocks * 192 + size_t(header[3]) * 64;
    };
    const auto &link = *reinterpret_cast<const GinConnection *>(w.connection);
    const int reserved = (link.contexts + 3) / 4;
    if (reserved < SMs) {
        // Decode the immutable local packet during hop one. After that,
        // consume only the previous hop's completed slice.
#pragma unroll 1
        for (int hop = 1; hop <= 3; ++hop) {
            exchange_window(w, span, bytes, true, 0, hop);
            unpack<H, SMs>(w, (int(w.node) + 5 - hop) % 4, comm.tid, reserved);
            comm.grid_sync();
        }
        unpack<H, SMs>(w, (int(w.node) + 1) % 4, comm.tid, 0);
    } else {
        exchange_window(w, span, bytes, true);
        comm.grid_sync();
#pragma unroll 1
        for (int peer = 0; peer < 4; ++peer)
            unpack<H, SMs>(w, peer, comm.tid, 0);
    }
    comm.template sync<61>();
}
#endif
} // namespace weftmoe::sm100::exact_dy
