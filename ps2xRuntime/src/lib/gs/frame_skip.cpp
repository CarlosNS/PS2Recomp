#include "runtime/gs/frame_skip.h"

#include "runtime/host_options.h"

#include <algorithm>
#include <cstdlib>

namespace ps2x
{
    namespace
    {
        // Behind real time by this much, the next frame is not drawn. More than
        // the frames of a scene that fits come early or late.
        constexpr double kBehindMicros = 12000.0;
        // The game makes up for a vblank at most: what it falls behind beyond
        // that is lost, and skipping more would not bring it back.
        constexpr double kMostMicros = 20000.0;
        // Forgotten in every frame, so that an early one is not held against
        // all those after it.
        constexpr double kForgivenMicros = 500.0;
        // Frames further apart than this belong to a pause, not to a slow scene.
        constexpr double kPauseMicros = 1000000.0;
    }

    bool FrameSkipper::draw(bool toDisplay, int wanted, uint64_t tick, uint64_t vblankMicros,
                            Clock::time_point (*now)())
    {
        if (toDisplay)
            m_inDisplay = true;
        else if (m_inDisplay)
            // First off-screen draw after the displayed buffer: a new frame.
            startFrame(wanted, tick, vblankMicros, now());
        return m_skipping && !stale(tick);
    }

    void FrameSkipper::startFrame(int wanted, uint64_t tick, uint64_t vblankMicros, Clock::time_point now)
    {
        m_inDisplay = false;
        if (wanted != m_setting)
        {
            m_setting = wanted;
            m_behind = 0.0;
        }
        else if (wanted == kFrameSkipAuto)
        {
            followLoad(tick, vblankMicros, now);
        }
        m_frameTick = tick;
        m_frameHost = now;

        const int inRow = m_setting == kFrameSkipAuto ? (m_behind > kBehindMicros ? 1 : 0) : std::max(m_setting, 0);
        m_skippedInRow = m_skipping ? m_skippedInRow + 1 : 0;
        m_skipping = m_skippedInRow < inRow;
        if (!m_skipping)
            m_skippedInRow = 0;
    }

    // What a frame takes over its own time adds up, and a skipped one, which
    // takes less, makes up for it. So as many are drawn as fit: two in three
    // where every other one would leave time over.
    void FrameSkipper::followLoad(uint64_t tick, uint64_t vblankMicros, Clock::time_point now)
    {
        const double host = std::chrono::duration<double, std::micro>(now - m_frameHost).count();
        if (tick <= m_frameTick || host > kPauseMicros)
            return;
        const double own = static_cast<double>(tick - m_frameTick) * static_cast<double>(vblankMicros);
        m_behind = std::clamp(m_behind + host - own - kForgivenMicros, 0.0, kMostMicros);
    }

    FrameSkipper &frameSkipper()
    {
        static FrameSkipper skipper;
        return skipper;
    }

    bool dropVu1Program(bool continues, uint64_t tick)
    {
        static const bool runAll = [] {
            const char *value = std::getenv("PS2X_FRAMESKIP_VU1");
            return value && value[0] == '1';
        }();
        // A program goes on only from where it really stopped.
        static bool lastDropped = false;
        if (!continues)
            lastDropped = !runAll && frameSkipper().dropping(tick);
        return lastDropped;
    }
}
