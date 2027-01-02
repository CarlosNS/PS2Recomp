#pragma once

// Uploads whose bytes nobody has to copy, because they stay as they are for
// as long as someone holds on to them (see ps2_guest_sources.h).
//
// Apart from gs_backend.h so that the recompiled game, which includes that one,
// does not have to be built again.

#include <cstdint>
#include <memory>

struct GSKeptBytes
{
    const uint8_t *data = nullptr;
    uint32_t size = 0u;
    uint64_t version = 0u; // the same bytes for the same place and version
    std::shared_ptr<const void> lease;
};

// The ones an UploadImage() of this thread may point into, if any.
inline thread_local const GSKeptBytes *g_gsKeptBytes = nullptr;

class GSKeptUploadBackend
{
public:
    virtual ~GSKeptUploadBackend() = default;

    // The same as UploadImage().
    virtual void UploadImageKept(const GSKeptBytes &bytes) = 0;
};
