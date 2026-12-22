#include "runtime/gs/ps2_gif_arbiter.h"
#include <algorithm>
#include <cstring>

GifArbiter::GifArbiter(ProcessPacketFn processFn)
    : m_processFn(std::move(processFn))
{
}

bool GifArbiter::isImagePacket(const uint8_t *data, uint32_t sizeBytes)
{
    if (!data || sizeBytes < 16u)
        return false;

    uint64_t tagLo = 0;
    std::memcpy(&tagLo, data, sizeof(tagLo));
    const uint8_t flg = static_cast<uint8_t>((tagLo >> 58) & 0x3u);
    return flg == 2u;
}

void GifArbiter::submit(GifPathId pathId, const uint8_t *data, uint32_t sizeBytes, bool path2DirectHl)
{
    if (!data || sizeBytes < 16 || !m_processFn)
        return;

    GifArbiterPacket pkt;
    pkt.pathId = pathId;
    pkt.path2DirectHl = (pathId == GifPathId::Path2) && path2DirectHl;
    pkt.path3Image = (pathId == GifPathId::Path3) && isImagePacket(data, sizeBytes);
    pkt.data = acquireBuffer();
    pkt.data.assign(data, data + sizeBytes);
    m_queue.push_back(std::move(pkt));
}

void GifArbiter::submit(GifPathId pathId, std::vector<uint8_t> &&data, bool path2DirectHl)
{
    if (data.size() < 16 || !m_processFn)
    {
        data.clear();
        m_spare.push_back(std::move(data));
        return;
    }

    GifArbiterPacket pkt;
    pkt.pathId = pathId;
    pkt.path2DirectHl = (pathId == GifPathId::Path2) && path2DirectHl;
    pkt.path3Image = (pathId == GifPathId::Path3) &&
                     isImagePacket(data.data(), static_cast<uint32_t>(data.size()));
    pkt.data = std::move(data);
    m_queue.push_back(std::move(pkt));
}

void GifArbiter::submitSegments(GifPathId pathId, std::vector<GifSegment> &&segments)
{
    uint64_t total = 0u;
    for (const GifSegment &segment : segments)
        total += segment.size;
    if (total < 16u || !m_processFn || segments.empty() || segments.front().size < 16u)
    {
        // Too small to hold a tag, or a first piece that would need a tag
        // split over two pieces: go through a gathered copy.
        if (total >= 16u && m_processFn)
        {
            std::vector<uint8_t> data = acquireBuffer();
            for (const GifSegment &segment : segments)
                data.insert(data.end(), segment.data, segment.data + segment.size);
            submit(pathId, std::move(data));
        }
        segments.clear();
        m_spareSegmentLists.push_back(std::move(segments));
        return;
    }

    GifArbiterPacket pkt;
    pkt.pathId = pathId;
    pkt.path3Image = (pathId == GifPathId::Path3) && isImagePacket(segments.front().data, segments.front().size);
    pkt.segments = std::move(segments);
    m_queue.push_back(std::move(pkt));
}

std::vector<GifSegment> GifArbiter::acquireSegmentList()
{
    if (m_spareSegmentLists.empty())
        return {};
    std::vector<GifSegment> list = std::move(m_spareSegmentLists.back());
    m_spareSegmentLists.pop_back();
    list.clear();
    return list;
}

std::vector<uint8_t> GifArbiter::acquireBuffer()
{
    if (m_spare.empty())
        return {};
    std::vector<uint8_t> buffer = std::move(m_spare.back());
    m_spare.pop_back();
    buffer.clear();
    return buffer;
}

void GifArbiter::drain()
{
    if (!m_processFn)
        return;

    // Nearly always one path's packets, already in order.
    bool ordered = true, image = false, directHl = false;
    for (size_t i = 0; i < m_queue.size(); ++i)
    {
        ordered = ordered && (i == 0 || pathPriority(m_queue[i - 1].pathId) <= pathPriority(m_queue[i].pathId));
        image = image || m_queue[i].path3Image;
        directHl = directHl || m_queue[i].path2DirectHl;
    }
    if (!ordered || (image && directHl))
        std::stable_sort(m_queue.begin(), m_queue.end(),
                         [](const GifArbiterPacket &a, const GifArbiterPacket &b)
                         {
                             // DIRECTHL cannot preempt PATH3 IMAGE transfers.
                             if (a.path2DirectHl != b.path2DirectHl || a.path3Image != b.path3Image)
                             {
                                 if (a.path3Image && b.path2DirectHl)
                                     return true;
                                 if (a.path2DirectHl && b.path3Image)
                                     return false;
                             }
                             return pathPriority(a.pathId) < pathPriority(b.pathId);
                         });

    for (size_t i = 0; i < m_queue.size(); ++i)
    {
        auto &pkt = m_queue[i];
        if (!pkt.segments.empty())
        {
            if (m_processSegmentsFn)
            {
                m_processSegmentsFn(pkt.segments.data(), pkt.segments.size());
            }
            else
            {
                std::vector<uint8_t> gathered;
                for (const GifSegment &segment : pkt.segments)
                    gathered.insert(gathered.end(), segment.data, segment.data + segment.size);
                m_processFn(gathered.data(), static_cast<uint32_t>(gathered.size()));
            }
        }
        else if (!pkt.data.empty())
        {
            m_processFn(pkt.data.data(), static_cast<uint32_t>(pkt.data.size()));
        }
    }
    // Keep a few buffers for the next packets; DQ8 queues a handful per
    // frame, so more would only hold memory.
    constexpr size_t kMaxSpare = 8;
    for (GifArbiterPacket &pkt : m_queue)
    {
        if (pkt.segments.capacity() != 0 && m_spareSegmentLists.size() < kMaxSpare)
            m_spareSegmentLists.push_back(std::move(pkt.segments));
        if (pkt.data.capacity() != 0 && m_spare.size() < kMaxSpare)
            m_spare.push_back(std::move(pkt.data));
    }
    m_queue.clear();
}

uint8_t GifArbiter::pathPriority(GifPathId id)
{
    return static_cast<uint8_t>(id);
}
