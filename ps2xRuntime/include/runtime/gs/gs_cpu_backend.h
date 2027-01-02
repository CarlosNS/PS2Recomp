#pragma once

#include "runtime/gs/gs_backend.h"

#include <array>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

// One host-to-local transfer whose pixels a raster job writes later: the
// command, the transfer position its bytes start at, and where they are in
// the job's data.
struct GSUploadSegment
{
    GSTransferCommand transfer{};
    GSTransferSnapshot start{};
    size_t offset = 0;
    size_t size = 0;
};

class GSCpuBackend final : public GSRasterBackend
{
public:
    GSCpuBackend();
    ~GSCpuBackend() override;

    void Initialize(uint8_t *vram, uint32_t vramSize) override;
    void Reset() override;

    void Submit(const GSPrimitiveBatch &batch) override;
    void BeginTransfer(const GSTransferCommand &command) override;
    void UploadImage(const uint8_t *data, uint32_t sizeBytes) override;

    void Flush() override;
    void TextureFlush() override;
    void Sync(GSSyncReason reason) override;
    PresentationFrame Present(const GSPresentationRequest &request) override;
    PresentationFrame PresentIfChanged(const GSPresentationRequest &request) override;

    bool ClearFramebuffer(const GSContext &context, uint32_t rgba) override;
    uint32_t ConsumeLocalToHostBytes(uint8_t *dst, uint32_t maxBytes) override;

    uint32_t ReadVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y) const override;
    void WriteVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y, uint32_t value) override;
    void SnapshotVram(std::vector<uint8_t> &out) const override;
    GSTransferSnapshot GetTransferSnapshot() const override;

    // Hands a host frame buffer that is no longer shown back for the next
    // presentation on this thread, so a frame does not allocate (and the
    // kernel zero) 1.3 MB each time.
    static void RecycleHostFrame(std::vector<uint8_t> &&pixels);

private:
    void ResetUnlocked();
    void DrainUnlocked() const;
    void EnqueuePrimitive(const GSPrimitiveBatch &batch);
    bool EnqueueSpriteChunks(const GSPrimitiveBatch &batch);
    bool QueueUploadIfBusy(const uint8_t *data, uint32_t sizeBytes);
    void FlushPendingUploadUnlocked() const;
    bool SnapshotForPresentation(const GSPresentationRequest &request, std::vector<uint8_t> &out) const;
    PresentationFrame PresentSnapshot(const GSPresentationRequest &request, bool reuse);
    uint32_t ReadVramUnlocked(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y) const;
    void WriteVramUnlocked(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y, uint32_t value);

    void DrawPrimitive(const GSPrimitiveBatch &batch);

    void PerformLocalToLocalTransfer();
    void PerformLocalToHostTransfer();
    PresentationFrame PresentFromLocalMemory(const GSPresentationRequest &request);
    bool CopyFrameToHostRgba(const GSFrameReg &frame,
                             uint32_t width,
                             uint32_t height,
                             std::vector<uint8_t> &outPixels,
                             bool preserveAlpha,
                             bool useLocalMemoryLayout,
                             bool frameBaseIsPages,
                             uint32_t sourceOriginX,
                             uint32_t sourceOriginY,
                             bool doubleSourceRows = false) const;

    using WriteVramFunc = void (*)(uint8_t *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);
    using ReadVramFunc = uint32_t (*)(uint8_t *, uint32_t, uint32_t, uint32_t, uint32_t);

    static constexpr size_t kPsmHandlerCount = 1u << 6u;
    mutable std::mutex m_mutex;
    struct RasterThreads;
    std::unique_ptr<RasterThreads> m_threads;
    unsigned m_threadCount = 1;
    uint8_t *m_vram = nullptr;
    uint32_t m_vramSize = 0;
    std::array<ReadVramFunc, kPsmHandlerCount> m_readVramFuncs{};
    std::array<WriteVramFunc, kPsmHandlerCount> m_writeVramFuncs{};

    GSTransferCommand m_transfer{};
    GSTransferSnapshot m_transferState{};
    // A host-to-local transfer gathered for one raster job (QueueUploadIfBusy).
    struct PendingUpload
    {
        bool active = false;
        std::vector<uint8_t> data;
        std::vector<GSUploadSegment> segments;
        uint64_t after = 0;
    };
    mutable PendingUpload m_pendingUpload;
    std::vector<uint8_t> m_localToHostBuffer;
    size_t m_localToHostReadPos = 0;
};
