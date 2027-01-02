// Lets the host program change what the game reads from the disc image, e.g.
// to put pictures of its own in place of some of the game's.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace ps2x::disc {

// Reads bytes of the disc image as they are.
using ReadImage = bool (*)(uint64_t offset, uint8_t *dst, size_t size);

// Called on the thread that reads, after each successful read of sectors of
// the image: `size` bytes from `offset` on are in `dst`, to change in place.
using ReadFilter = void (*)(uint64_t offset, uint8_t *dst, size_t size, ReadImage readImage);

inline std::atomic<ReadFilter> &readFilter() {
    static std::atomic<ReadFilter> filter{nullptr};
    return filter;
}

inline void setReadFilter(ReadFilter filter) { readFilter().store(filter, std::memory_order_release); }

} // namespace ps2x::disc
