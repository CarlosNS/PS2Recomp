#ifndef PS2_GIF_ARBITER_H
#define PS2_GIF_ARBITER_H

#include <cstdint>
#include <functional>
#include <vector>

#include "runtime/gs/gif_segment.h"

class GS;

enum class GifPathId : uint8_t
{
    Path1 = 1,
    Path2 = 2,
    Path3 = 3,
};

struct GifArbiterPacket
{
    GifPathId pathId;
    bool path2DirectHl = false;
    bool path3Image = false;
    std::vector<uint8_t> data;
    // Borrowed pieces of guest memory, used instead of data; they must stay
    // unchanged until drain().
    std::vector<GifSegment> segments;
};

class GifArbiter
{
public:
    using ProcessPacketFn = std::function<void(const uint8_t *, uint32_t)>;
    using ProcessSegmentsFn = std::function<void(const GifSegment *, size_t)>;

    GifArbiter() = default;
    explicit GifArbiter(ProcessPacketFn processFn);

    void setProcessPacketFn(ProcessPacketFn fn)
    {
        m_processFn = std::move(fn);
        m_directGs = nullptr;
    }
    // The GS whose processGIFPacket() is all that the packet function does.
    void setDirectGs(GS *gs) { m_directGs = gs; }
    // It, for a packet that nothing queued goes before; null when the packet
    // has to go through submit().
    GS *directGs() const { return m_queue.empty() ? m_directGs : nullptr; }
    void setProcessSegmentsFn(ProcessSegmentsFn fn) { m_processSegmentsFn = std::move(fn); }

    void submit(GifPathId pathId, const uint8_t *data, uint32_t sizeBytes, bool path2DirectHl = false);
    // Takes the bytes without copying them (a DMA chain gathered into a
    // buffer from acquireBuffer()).
    void submit(GifPathId pathId, std::vector<uint8_t> &&data, bool path2DirectHl = false);

    // An empty buffer that keeps the capacity of a packet already drained:
    // packets are queued every frame and reusing their storage avoids a
    // fresh allocation (and page faults, for large ones) each time.
    std::vector<uint8_t> acquireBuffer();

    // A packet left in guest memory as pieces (a DMA chain): no copy. The
    // pieces must not change before drain(), which the DMA path guarantees by
    // draining before it returns to the game.
    void submitSegments(GifPathId pathId, std::vector<GifSegment> &&segments);
    std::vector<GifSegment> acquireSegmentList();

    void drain();

    // submit() and drain() in one: with nothing queued the packet goes
    // straight to the GS, not through a copy.
    void submitAndDrain(GifPathId pathId, const uint8_t *data, uint32_t sizeBytes, bool path2DirectHl = false)
    {
        if (!m_queue.empty() || !m_processFn)
        {
            submit(pathId, data, sizeBytes, path2DirectHl);
            drain();
        }
        else if (data && sizeBytes >= 16u)
        {
            m_processFn(data, sizeBytes);
        }
    }
    // The same for a packet in pieces, the first of which holds a whole tag.
    // False, and nothing done, when it has to go through the queue.
    bool processNow(const GifSegment *segments, size_t count)
    {
        if (!m_queue.empty() || !m_processSegmentsFn)
            return false;
        m_processSegmentsFn(segments, count);
        return true;
    }
    bool empty() const { return m_queue.empty(); }

private:
    ProcessPacketFn m_processFn;
    GS *m_directGs = nullptr;
    ProcessSegmentsFn m_processSegmentsFn;
    std::vector<std::vector<GifSegment>> m_spareSegmentLists;
    std::vector<GifArbiterPacket> m_queue;
    std::vector<std::vector<uint8_t>> m_spare;

    static bool isImagePacket(const uint8_t *data, uint32_t sizeBytes);
    static uint8_t pathPriority(GifPathId id);
};

#endif
