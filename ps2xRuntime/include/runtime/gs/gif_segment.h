#ifndef PS2_GIF_SEGMENT_H
#define PS2_GIF_SEGMENT_H

#include <cstdint>

// One contiguous piece of a GIF packet that a DMA chain gathers from several
// places in guest memory. Sizes are whole quadwords.
struct GifSegment
{
    const uint8_t *data = nullptr;
    uint32_t size = 0;
};

#endif
