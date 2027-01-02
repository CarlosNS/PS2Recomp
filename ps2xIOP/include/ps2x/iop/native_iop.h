#pragma once

#include "ps2x/iop/iop_host.h"

#include "ps2x/archive.h"

#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace ps2x::iop
{
    // Runs a game's own IRX modules, sound drivers mostly, on an emulated IOP
    // with an SPU2. The audio callback calls render() while the EE thread loads
    // modules and makes calls, so every entry point takes the same lock.
    class NativeIop
    {
    public:
        explicit NativeIop(IopHost &host);
        ~NativeIop();

        NativeIop(const NativeIop &) = delete;
        NativeIop &operator=(const NativeIop &) = delete;

        // Module file names (for example "LIBSD.IRX") that run natively.
        // Once any are set, IOP memory handed to the EE is this IOP's.
        void setModules(std::vector<std::string> names);
        bool enabled() const;
        bool claims(std::string_view guestPath) const;
        // Load a claimed module; arguments are NUL-separated as sceSifLoadModule passes them.
        int32_t load(std::string_view guestPath, std::string_view arguments);

        // A server a native module registered, with its record and receive buffer.
        bool server(uint32_t sid, uint32_t &record, uint32_t &buffer) const;
        // Blocking SIF RPC. The reply is written to receiveAddress in EE memory.
        bool call(uint32_t sid, uint32_t function, uint32_t sendAddress, uint32_t sendSize,
                  uint32_t receiveAddress, uint32_t receiveSize);

        // True when this thread's last call() was answered from the query
        // cache (PS2X_IOP_QUERY_RPC): the IOP provably had nothing new to say.
        // Reading clears it.
        static bool takeLastCallCached() noexcept;

        // IOP memory as the EE sees it through SIF DMA and the IOP heap calls.
        bool write(uint32_t address, const void *data, uint32_t size);
        bool read(uint32_t address, void *data, uint32_t size);
        uint32_t allocate(uint32_t size);
        void release(uint32_t address);

        // Fill up to count interleaved 48 kHz stereo frames, running the IOP
        // in step, and return how many were made. Once the EE reports its
        // clock (setGuestClock), the IOP never runs more than about one frame
        // ahead of the game: a game that falls behind real time (slow device,
        // loading stall) would otherwise find its sound buffers played past
        // the data it had written (dropouts, stale memory played as noise).
        // Time the IOP could not use in time is lost, not made up for: run
        // faster than the game, it would play past the data all the same.
        uint32_t render(int16_t *frames, uint32_t count);
        // Wait until render() may make something: the EE's clock moved on, or
        // one of its calls needs time to pass on the IOP. False after `limit`.
        bool waitForWork(std::chrono::milliseconds limit);
        // The EE's emulated time in 48 kHz samples, reported at each vblank.
        void setGuestClock(uint64_t samples);
        // Samples the IOP has produced so far: how far the game's sound has
        // actually played. Any thread, no lock.
        uint64_t samplesProduced() const noexcept;
        // Nanoseconds the last render() on this thread waited for the IOP lock
        // (held by EE-side RPC calls, writes and reads).
        static uint64_t lastRenderLockWaitNs() noexcept;
        bool active() const;

        // The whole IOP with the sound it is making, for save states.
        void serialize(save::Archive &ar);

    private:
        class Impl;
        std::unique_ptr<Impl> m_impl;
    };
}
