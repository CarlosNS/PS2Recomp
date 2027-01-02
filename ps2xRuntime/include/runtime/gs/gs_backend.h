#pragma once

#include "runtime/gs/gs_types.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

struct GSPreparedPresentation
{
    virtual ~GSPreparedPresentation() = default;
    uint64_t sourceVsyncTick = 0u;
    // Whether displaying it would wait for nothing: the picture is finished.
    virtual bool Ready() const { return true; }
};
using GSPresentationTicket = std::shared_ptr<const GSPreparedPresentation>;

struct GSVertexGroup
{
    const GSVertex *vertices;
    uint32_t vertexCount;
    const uint32_t *firsts;
    uint32_t primitiveCount;
    uint32_t corners;
    bool goesOn;
};

class GSRasterBackend
{
public:
    virtual ~GSRasterBackend() = default;

    virtual void Initialize(uint8_t *vram, uint32_t vramSize) = 0;
    virtual void Reset() = 0;

    virtual void Submit(const GSPrimitiveBatch &batch) = 0;
    // A run of primitives in order. Backends with per-call costs (a lock, a
    // timer) override it to pay them once per run rather than per primitive.
    virtual void SubmitMany(const GSPrimitiveBatch *const *batches, size_t count)
    {
        for (size_t i = 0; i < count; ++i)
            Submit(*batches[i]);
    }

    virtual void BeginTransfer(const GSTransferCommand &command) = 0;
    virtual void UploadImage(const uint8_t *data, uint32_t sizeBytes) = 0;
    // UploadImage() for a caller done with the bytes: a backend that keeps
    // them can take the vector instead of a copy.
    virtual void UploadImageOwned(std::vector<uint8_t> &bytes)
    {
        UploadImage(bytes.data(), static_cast<uint32_t>(bytes.size()));
    }

    virtual void Flush() = 0;
    virtual void TextureFlush() = 0;
    virtual void Sync(GSSyncReason reason) = 0;
    virtual PresentationFrame Present(const GSPresentationRequest &request) = 0;
    // Present() for a caller that keeps the last frame it got from here: a
    // backend may answer with frame.unchanged set and no pixels when that
    // frame is still exactly what the display shows.
    virtual PresentationFrame PresentIfChanged(const GSPresentationRequest &request) { return Present(request); }

    virtual bool ClearFramebuffer(const GSContext &context, uint32_t rgba) = 0;
    virtual uint32_t ConsumeLocalToHostBytes(uint8_t *dst, uint32_t maxBytes) = 0;

    virtual uint32_t ReadVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y) const = 0;
    virtual void WriteVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y, uint32_t value) = 0;
    virtual void SnapshotVram(std::vector<uint8_t> &out) const = 0;
    virtual GSTransferSnapshot GetTransferSnapshot() const = 0;

    // Display has one consumer on the window thread; concurrent repeats are
    // unsupported. The owner outlives calls, but tickets may outlive the owner.
    virtual bool SupportsPreparedPresentation() const { return false; }
    // Only queued preparation may run under the frontend's state lock.
    virtual bool QueuesPreparedPresentation() const { return false; }
    virtual GSPresentationTicket PreparePresentation(const GSPresentationRequest &) { return {}; }
    virtual PresentationFrame DisplayPreparedPresentation(const GSPresentationTicket &) { return {}; }
    // Shutdown must wake a producer blocked waiting for a free snapshot slot.
    virtual void CancelPreparedPresentations() noexcept {}

    // One more primitive with the state and the number of vertices of the last
    // Submit(), except that either may be part of a strip or a fan and the other
    // not. `goesOn`: a strip's, whose first two vertices are the last two of the
    // one before. False, with nothing done: it needs a Submit().
    virtual bool SubmitMore(const GSVertex *, uint32_t, bool) { return false; }
    // Several more, whose vertices lie together: each has as many as those of
    // the last Submit(), from its place in `firsts` on. `goesOn`: the first two
    // vertices are the last two of the primitive before, which was a strip's.
    virtual bool SubmitMore(const GSVertexGroup &) { return false; }
};
