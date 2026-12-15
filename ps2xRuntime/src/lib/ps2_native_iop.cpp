#include "runtime/ps2_native_iop.h"

#include "ps2_iop_transport.h"
#include "raylib.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <mutex>

namespace ps2_native_iop
{
    namespace
    {
        // raylib's stream callback carries no user pointer.
        std::atomic<ps2x::iop::NativeIop *> g_source{nullptr};
        // The stream starts on the guest's thread while a host menu may set
        // volume or pause from its own.
        std::mutex g_streamMutex;
        AudioStream g_stream{};
        bool g_streaming = false;
        float g_volume = 1.0f;
        bool g_paused = false;

        // PS2X_AUDIO_STATS=1: every 10 s, to stderr, how the audio callback
        // kept up: how often it ran, how long rendering took (and of that,
        // waiting for the IOP lock), the longest gap between calls, and how
        // much less audio was asked for than the time that passed: the
        // device does not ask while it plays silence after running dry, so
        // that shortfall is the length of the dropouts (crackles).
        struct AudioStats
        {
            using Clock = std::chrono::steady_clock;
            bool enabled = [] {
                const char *value = std::getenv("PS2X_AUDIO_STATS");
                return value && value[0] == '1';
            }();
            Clock::time_point windowStart{}, lastCall{};
            uint64_t calls = 0, frames = 0, minFrames = UINT64_MAX, maxFrames = 0;
            double renderNs = 0, maxRenderNs = 0, lockNs = 0, maxLockNs = 0, maxGapMs = 0;
            uint64_t slowRenders = 0, silentCalls = 0;

            void record(Clock::time_point start, Clock::time_point end, uint64_t count, uint64_t lockWait,
                        const int16_t *pcm)
            {
                if (windowStart == Clock::time_point{})
                    windowStart = start;
                const double periodMs = 1000.0 * static_cast<double>(count) / 48000.0;
                if (lastCall != Clock::time_point{})
                    maxGapMs = std::max(maxGapMs, std::chrono::duration<double, std::milli>(start - lastCall).count());
                lastCall = start;
                const double ns = std::chrono::duration<double, std::nano>(end - start).count();
                ++calls;
                frames += count;
                minFrames = std::min(minFrames, count);
                maxFrames = std::max(maxFrames, count);
                renderNs += ns;
                maxRenderNs = std::max(maxRenderNs, ns);
                lockNs += static_cast<double>(lockWait);
                maxLockNs = std::max(maxLockNs, static_cast<double>(lockWait));
                if (ns > 0.5e6 * periodMs)
                    ++slowRenders;
                bool silent = true;
                for (uint64_t i = 0; silent && i < count * 2u; ++i)
                    silent = pcm[i] == 0;
                silentCalls += silent ? 1u : 0u;
                const double windowS = std::chrono::duration<double>(end - windowStart).count();
                if (windowS < 10.0)
                    return;
                std::fprintf(stderr,
                             "[audio:stats] last %.1f s: %llu callbacks, %.0f frames/s (%llu-%llu per call), render avg %.2f ms max %.2f ms "
                             "(IOP lock wait total %.0f ms, max %.2f ms), renders over half their period %llu, longest gap %.1f ms, "
                             "asked %.0f ms less than the time passed, silent calls %llu\n",
                             windowS, static_cast<unsigned long long>(calls), static_cast<double>(frames) / windowS,
                             static_cast<unsigned long long>(minFrames), static_cast<unsigned long long>(maxFrames),
                             renderNs / 1e6 / static_cast<double>(calls), maxRenderNs / 1e6, lockNs / 1e6, maxLockNs / 1e6,
                             static_cast<unsigned long long>(slowRenders), maxGapMs,
                             1000.0 * windowS - 1000.0 * static_cast<double>(frames) / 48000.0,
                             static_cast<unsigned long long>(silentCalls));
                *this = AudioStats{};
                enabled = true;
                lastCall = start;
            }
        };

        void fill(void *buffer, unsigned int frames)
        {
            static AudioStats stats;
            const auto start = stats.enabled ? AudioStats::Clock::now() : AudioStats::Clock::time_point{};
            if (ps2x::iop::NativeIop *source = g_source.load(std::memory_order_acquire))
                source->render(static_cast<int16_t *>(buffer), frames);
            if (stats.enabled)
                stats.record(start, AudioStats::Clock::now(), frames, ps2x::iop::NativeIop::lastRenderLockWaitNs(),
                             static_cast<const int16_t *>(buffer));
            // PS2X_AUDIO_DUMP=file keeps a copy of everything played, as raw
            // 48 kHz stereo s16, to compare against a reference offline.
            static FILE *dump = [] {
                const char *path = std::getenv("PS2X_AUDIO_DUMP");
                return path && *path ? std::fopen(path, "wb") : nullptr;
            }();
            if (dump)
                std::fwrite(buffer, 4u, frames, dump);
        }
    }

    void setModules(PS2Runtime &runtime, std::vector<std::string> names)
    {
        if (ps2x::iop::NativeIop *native = PS2IopTransport::native(&runtime))
            native->setModules(std::move(names));
    }

    void setVolume(float volume)
    {
        std::lock_guard lock(g_streamMutex);
        g_volume = volume;
#if !defined(PLATFORM_VITA)
        if (g_streaming)
            SetAudioStreamVolume(g_stream, g_volume);
#endif
    }

    void setPaused(bool paused)
    {
        std::lock_guard lock(g_streamMutex);
        if (g_paused == paused)
            return;
        g_paused = paused;
#if !defined(PLATFORM_VITA)
        if (!g_streaming)
            return;
        if (paused)
            PauseAudioStream(g_stream);
        else
            ResumeAudioStream(g_stream);
#endif
    }

    void startAudio(PS2Runtime &runtime)
    {
#if !defined(PLATFORM_VITA)
        std::lock_guard lock(g_streamMutex);
        ps2x::iop::NativeIop *native = PS2IopTransport::native(&runtime);
        if (g_streaming || !native || !IsAudioDeviceReady())
            return;
        // 1024 frames is about 21 ms, and the IOP renders a buffer in well under that.
        SetAudioStreamBufferSizeDefault(1024);
        g_stream = LoadAudioStream(48000u, 16u, 2u);
        if (!IsAudioStreamValid(g_stream))
        {
            std::cerr << "[iop] could not open an audio stream; the native IOP runs silently" << std::endl;
            return;
        }
        g_source.store(native, std::memory_order_release);
        SetAudioStreamCallback(g_stream, &fill);
        SetAudioStreamVolume(g_stream, g_volume);
        PlayAudioStream(g_stream);
        if (g_paused)
            PauseAudioStream(g_stream);
        g_streaming = true;
#else
        (void)runtime;
#endif
    }

    void stopAudio()
    {
#if !defined(PLATFORM_VITA)
        std::lock_guard lock(g_streamMutex);
        if (!g_streaming)
            return;
        // Unloading takes the mixer lock, so no callback is running after it.
        UnloadAudioStream(g_stream);
        g_source.store(nullptr, std::memory_order_release);
        g_streaming = false;
#endif
    }
}
