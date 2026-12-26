#include "runtime/ps2_native_iop.h"

#include "ps2_iop_transport.h"
#include "raylib.h"
#include "ThreadNaming.h"

#include <algorithm>
#include <array>
#include <limits>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <thread>
#include <vector>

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

            template <typename Output>
            void record(Clock::time_point start, Clock::time_point end, uint64_t count, uint64_t lockWait,
                        const int16_t *pcm, Output *output)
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
                if (output)
                {
                    double average = 1.0, lowest = 1.0;
                    uint64_t starved = 0u;
                    uint32_t cuts = 0u;
                    output->takeStats(average, lowest, starved, cuts);
                    std::fprintf(stderr, "[audio:stats] following the game's clock: playback rate avg %.3f, lowest %.3f, "
                                         "%.0f ms faded out for lack of sound, %u cuts in the game's own sound\n",
                                 average, lowest, 1000.0 * static_cast<double>(starved) / 48000.0, cuts);
                }
                *this = AudioStats{};
                enabled = true;
                lastCall = start;
            }
        };

        // Guest-clocked output (see reportGuestClock). The IOP can only run
        // as far as the game's clock allows, so render() may come back short.
        // A small queue absorbs the vblank-sized steps of that clock; when the
        // game runs slow the queue reads out slower (a slight drop in pitch
        // rather than a gap), and when it stalls the sound fades out.
        std::atomic<bool> g_guestClocked{false};
        const bool g_freeRun = [] {
            const char *value = std::getenv("PS2X_AUDIO_FREE_RUN");
            return value && value[0] == '1';
        }();

        // Plays the sound the IOP makes at the game's pace without changing
        // its pitch. Below full speed the IOP makes less than 48000 samples a
        // second; resampling that slower would play it lower, like a record
        // slowing down. Instead WSOLA time-stretching: 40 ms Hann grains, 50%
        // overlap, each grain taken where it best continues the previous one
        // (within 5 ms of where the playback rate puts it), so tempo follows
        // the game and pitch stays. At rate 1 the grains line up exactly and
        // the sound passes through unchanged.
        class GuestClockedOutput
        {
        public:
            // The IOP runs on a thread of its own, as the game's time goes by,
            // and not when the device asks: a device that wants 85 ms at once
            // would stop the IOP and then hurry it past the music the game had
            // given it. Made here, `make` waits for that time at most a moment.
            void make(ps2x::iop::NativeIop &source)
            {
                using namespace std::chrono_literals;
                const uint32_t queued = m_made.load(std::memory_order_relaxed) -
                                        m_taken.load(std::memory_order_acquire) + m_waiting.load(std::memory_order_relaxed);
                if (queued > 3u * m_target)
                {
                    // The device is not playing it.
                    std::this_thread::sleep_for(5ms);
                    return;
                }
                if (!source.waitForWork(20ms))
                    return;
                std::array<int16_t, kSlice * 2u> slice;
                const uint32_t made = source.render(slice.data(), kSlice);
                uint32_t at = m_made.load(std::memory_order_relaxed);
                for (uint32_t index = 0; index < made; ++index)
                {
                    const uint32_t place = (at + index) % kRing * 2u;
                    m_ring[place] = slice[index * 2u];
                    m_ring[place + 1u] = slice[index * 2u + 1u];
                    listen(slice[index * 2u], slice[index * 2u + 1u]);
                }
                m_made.store(at + made, std::memory_order_release);
            }

            GuestClockedOutput()
            {
                for (uint32_t index = 0; index < kGrain; ++index)
                    m_window[index] = static_cast<float>(
                        0.5 - 0.5 * std::cos(2.0 * 3.14159265358979323846 * index / kGrain));
            }

            void fill(int16_t *out, uint32_t frames)
            {
                const uint32_t taken = m_taken.load(std::memory_order_relaxed);
                const uint32_t made = std::min(m_made.load(std::memory_order_acquire) - taken, kCapacity - inputFrames());
                compact();
                for (uint32_t index = 0; index < made; ++index)
                {
                    const uint32_t place = (taken + index) % kRing * 2u;
                    m_in.push_back(static_cast<float>(m_ring[place]));
                    m_in.push_back(static_cast<float>(m_ring[place + 1u]));
                }
                m_taken.store(taken + made, std::memory_order_release);
                // Rate = how fast the IOP has been making sound lately (per
                // 100 ms, smoothed over about half a second), nudged by how far
                // the queue is from its target, so tempo drifts with the game
                // instead of wobbling.
                m_madeWindow += made;
                m_playedWindow += frames;
                if (m_playedWindow >= 4800u)
                {
                    const double pace = static_cast<double>(m_madeWindow) / static_cast<double>(m_playedWindow);
                    m_pace += 0.2 * (std::min(pace, 1.1) - m_pace);
                    m_madeWindow = m_playedWindow = 0u;
                }
                const double error = (static_cast<double>(unread()) - m_target) / static_cast<double>(m_target);
                const double target = std::clamp(m_pace * (1.0 + 0.5 * error), kMinRate, kMaxRate);
                m_rate += 0.1 * (target - m_rate);

                for (uint32_t index = 0; index < frames; ++index)
                {
                    if (m_outPos == kHop)
                        makeGrain();
                    out[index * 2u] = clip(m_ola[m_outPos * 2u]);
                    out[index * 2u + 1u] = clip(m_ola[m_outPos * 2u + 1u]);
                    ++m_outPos;
                }
                m_rateSum += m_rate;
                m_minRate = std::min(m_minRate, m_rate);
                ++m_calls;
                m_waiting.store(unread(), std::memory_order_relaxed);
            }

            // For the stats line: average and lowest rate, frames with nothing
            // to play, and cuts in what the game itself was playing.
            void takeStats(double &average, double &lowest, uint64_t &starved, uint32_t &cuts)
            {
                cuts = m_cuts.exchange(0u, std::memory_order_relaxed);
                average = m_calls ? m_rateSum / static_cast<double>(m_calls) : 1.0;
                lowest = m_calls ? m_minRate : 1.0;
                starved = m_starvedFrames;
                m_rateSum = 0.0;
                m_calls = 0u;
                m_minRate = 10.0;
                m_starvedFrames = 0u;
            }

        private:
            static constexpr uint32_t kGrain = 1920u;          // 40 ms
            static constexpr uint32_t kHop = kGrain / 2u;      // output step, 20 ms
            static constexpr uint32_t kSeek = 240u;            // +-5 ms search
            // Queued past the play position: the IOP is asked for up to twice this,
            // as far as the clock of the game allows; a slow stretch lives off it.
            // PS2X_AUDIO_QUEUE_MS, 40 to 300.
            const uint32_t m_target = [] {
                const char *value = std::getenv("PS2X_AUDIO_QUEUE_MS");
                const int ms = value && *value ? std::atoi(value) : 85;
                return static_cast<uint32_t>(std::clamp(ms, 40, 300)) * 48u;
            }();
            static constexpr uint32_t kCapacity = 32768u;
            static constexpr uint32_t kSlice = 240u;           // 5 ms: what the IOP is held for
            static constexpr uint32_t kRing = 65536u;          // frames, a power of two
            static constexpr double kMinRate = 0.5, kMaxRate = 1.03;

            uint32_t inputFrames() const { return static_cast<uint32_t>(m_in.size() / 2u - m_start); }
            // Input not yet played: from the nominal next grain position on.
            uint32_t unread() const
            {
                const double rest = static_cast<double>(inputFrames()) - m_next;
                return rest > 0.0 ? static_cast<uint32_t>(rest) : 0u;
            }
            const float *frame(uint32_t index) const { return m_in.data() + (m_start + index) * 2u; }
            static int16_t clip(float value)
            {
                return static_cast<int16_t>(std::lrint(std::clamp(value, -32768.0f, 32767.0f)));
            }
            void compact()
            {
                if (m_start > kCapacity / 2u)
                {
                    m_in.erase(m_in.begin(), m_in.begin() + static_cast<std::ptrdiff_t>(m_start) * 2);
                    m_start = 0u;
                }
            }
            void drop(uint32_t count)
            {
                count = std::min(count, inputFrames());
                m_start += count;
                m_next -= count;
                m_reference -= static_cast<int64_t>(count);
            }

            static constexpr uint32_t kStep = 4u;              // compared one frame in four, 12 kHz
            static constexpr uint32_t kCompared = kHop / kStep;

            // How alike `kCompared` samples of both are, whatever their volume.
            static float likeness(const float *candidate, const float *wanted)
            {
                // Four sums at once: this loop is most of what stretching costs.
                static_assert(kCompared % 4u == 0u);
                float dot[4] = {}, energy[4] = {1.0f, 0.0f, 0.0f, 0.0f};
                for (uint32_t index = 0; index < kCompared; index += 4u)
                    for (uint32_t lane = 0; lane < 4u; ++lane)
                    {
                        const float x = candidate[index + lane];
                        dot[lane] += x * wanted[index + lane];
                        energy[lane] += x * x;
                    }
                return ((dot[0] + dot[1]) + (dot[2] + dot[3])) /
                       std::sqrt((energy[0] + energy[1]) + (energy[2] + energy[3]));
            }

            // Both channels together, one frame in four from `start` on.
            void gather(uint32_t start, uint32_t count, float *out) const
            {
                const float *source = frame(start);
                for (uint32_t index = 0; index < count; ++index, source += 2u * kStep)
                    out[index] = source[0] + source[1];
            }

            // Where in [lo, hi] a grain best continues the previous one.
            uint32_t bestStart(uint32_t lo, uint32_t hi, uint32_t reference) const
            {
                std::array<float, kCompared> wanted;
                gather(reference, kCompared, wanted.data());
                uint32_t best = lo;
                float bestScore = -std::numeric_limits<float>::infinity();
                const auto consider = [&](uint32_t start, const float *candidate) {
                    const float score = likeness(candidate, wanted.data());
                    if (score > bestScore)
                    {
                        bestScore = score;
                        best = start;
                    }
                };
                // Every fourth position (12 kHz), then around the best of them:
                // the whole search was a fifth of the sound thread's time. The
                // first ones read the same samples, each from the next one on.
                std::array<float, kCompared + 2u * kSeek / kStep + 1u> samples;
                const uint32_t places = (std::min(hi - lo, 2u * kSeek)) / kStep + 1u;
                gather(lo, kCompared + places - 1u, samples.data());
                for (uint32_t place = 0; place < places; ++place)
                    consider(lo + place * kStep, samples.data() + place);
                const uint32_t coarse = best;
                for (uint32_t start = std::max(lo, coarse - std::min(coarse, 3u)); start <= std::min(hi, coarse + 3u); ++start)
                    if (start != coarse)
                    {
                        gather(start, kCompared, samples.data());
                        consider(start, samples.data());
                    }
                return best;
            }

            void makeGrain()
            {
                // Shift the overlap-add buffer by one hop.
                std::copy(m_ola.begin() + kHop * 2u, m_ola.end(), m_ola.begin());
                std::fill(m_ola.begin() + kHop * 2u, m_ola.end(), 0.0f);
                m_outPos = 0u;

                const uint32_t have = inputFrames();
                const uint32_t nominal = static_cast<uint32_t>(std::max(0.0, m_next));
                // Wait, once out of sound, until there is some to spare again;
                // the grain windows fade out and back in on their own.
                const uint32_t needed = nominal + kSeek + kGrain + (m_playing ? 0u : kHop);
                if (have < needed)
                {
                    m_playing = false;
                    m_reference = -1;
                    m_starvedFrames += kHop;
                    return;
                }
                uint32_t start = nominal;
                if (m_reference >= 0 && m_playing)
                {
                    const uint32_t reference = static_cast<uint32_t>(m_reference);
                    const uint32_t lo = nominal > kSeek ? nominal - kSeek : 0u;
                    if (reference + kHop <= have)
                        start = bestStart(lo, nominal + kSeek, reference);
                }
                m_playing = true;
                for (uint32_t index = 0; index < kGrain; ++index)
                {
                    const float *source = frame(start + index);
                    m_ola[index * 2u] += source[0] * m_window[index];
                    m_ola[index * 2u + 1u] += source[1] * m_window[index];
                }
                m_reference = start + kHop;
                m_next += kHop * m_rate;
                // Nothing before the next search window or the next reference is needed.
                const double keepFrom = std::min(m_next - kSeek, static_cast<double>(start + kHop));
                if (keepFrom > 1.0)
                    drop(static_cast<uint32_t>(keepFrom) - 1u);
            }

            // A sound that stops from one sample to the next, and comes back the
            // same way within 0.1 s: the game's music without data to play.
            void listen(int left, int right)
            {
                const int loud = std::abs(left) + std::abs(right);
                if (loud == 0)
                {
                    ++m_silence;
                    return;
                }
                if (m_silence >= 480u && m_silence <= 4800u && m_before > 100)
                    m_cuts.fetch_add(1u, std::memory_order_relaxed);
                m_silence = 0u;
                m_before = loud;
            }

            // From make() to fill(), each on its thread.
            std::vector<int16_t> m_ring = std::vector<int16_t>(kRing * 2u);
            std::atomic<uint32_t> m_made{0u}, m_taken{0u};
            std::atomic<uint32_t> m_waiting{0u};               // taken and not played yet
            std::atomic<uint32_t> m_cuts{0u};
            uint32_t m_silence = 0u;
            int m_before = 0;

            std::vector<float> m_in;
            uint32_t m_start = 0u;
            std::vector<int16_t> m_scratch;
            std::vector<float> m_window = std::vector<float>(kGrain);
            std::vector<float> m_ola = std::vector<float>(kGrain * 2u);
            uint32_t m_outPos = kHop;
            double m_next = 0.0; // nominal start of the next grain, in queued frames
            int64_t m_reference = -1; // where the last grain would naturally go on, -1 after a gap
            bool m_playing = false;
            double m_rate = 1.0, m_pace = 1.0;
            uint32_t m_madeWindow = 0u, m_playedWindow = 0u;
            double m_rateSum = 0.0, m_minRate = 10.0;
            uint64_t m_calls = 0u, m_starvedFrames = 0u;
        };
        GuestClockedOutput g_output;

        std::thread g_maker;
        std::atomic<bool> g_making{false};

        void makeSound(ps2x::iop::NativeIop &source)
        {
            // Its name in PS2X_THREADS is the device thread's: both must be on time.
            ThreadNaming::SetCurrentThreadName("Sound");
            while (g_making.load(std::memory_order_acquire))
            {
                if (g_guestClocked.load(std::memory_order_acquire))
                    g_output.make(source);
                else
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
        }

        void fill(void *buffer, unsigned int frames)
        {
            // The device's own thread. With a name PS2X_THREADS can put it
            // ahead of the ones that fill every core: late, it is heard.
            thread_local const bool named = [] {
                ThreadNaming::SetCurrentThreadName("Sound");
                return true;
            }();
            (void)named;
            static AudioStats stats;
            const auto start = stats.enabled ? AudioStats::Clock::now() : AudioStats::Clock::time_point{};
            auto *pcm = static_cast<int16_t *>(buffer);
            if (ps2x::iop::NativeIop *source = g_source.load(std::memory_order_acquire))
            {
                if (g_guestClocked.load(std::memory_order_acquire))
                    g_output.fill(pcm, frames);
                else
                    source->render(pcm, frames);
            }
            if (stats.enabled)
                stats.record(start, AudioStats::Clock::now(), frames, ps2x::iop::NativeIop::lastRenderLockWaitNs(),
                             pcm, g_guestClocked.load(std::memory_order_relaxed) ? &g_output : nullptr);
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

    bool soundPlayed(uint64_t &samples)
    {
        ps2x::iop::NativeIop *source = g_source.load(std::memory_order_acquire);
        if (!source)
            return false;
        samples = source->samplesProduced();
        return true;
    }

    void reportGuestClock(uint64_t samples)
    {
        if (g_freeRun)
            return;
        if (ps2x::iop::NativeIop *source = g_source.load(std::memory_order_acquire))
        {
            source->setGuestClock(samples);
            g_guestClocked.store(true, std::memory_order_release);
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
        g_making.store(true, std::memory_order_release);
        g_maker = std::thread([native] { makeSound(*native); });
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
        g_making.store(false, std::memory_order_release);
        if (g_maker.joinable())
            g_maker.join();
        g_source.store(nullptr, std::memory_order_release);
        g_streaming = false;
#endif
    }
}
