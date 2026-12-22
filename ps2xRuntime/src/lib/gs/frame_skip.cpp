#include "runtime/gs/frame_skip.h"

#include "runtime/host_options.h"

#include <algorithm>
#include <cstdlib>

namespace ps2x
{
    namespace
    {
        constexpr double kBehind = 1.05;
        constexpr double kKeepsUp = 1.02;
        constexpr std::chrono::milliseconds kShortestHold{1000};
        constexpr std::chrono::milliseconds kLongestHold{16000};
        // Every frame drawn for this long without falling behind: it works now.
        constexpr std::chrono::milliseconds kSettled{3000};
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
            m_alternating = false;
            m_lag = 1.0;
            m_modeSince = now;
            m_hold = kShortestHold;
        }
        else if (wanted == kFrameSkipAuto)
        {
            followLoad(tick, vblankMicros, now);
        }
        m_frameTick = tick;
        m_frameHost = now;

        const int inRow = m_setting == kFrameSkipAuto ? (m_alternating ? 1 : 0) : std::max(m_setting, 0);
        m_skippedInRow = m_skipping ? m_skippedInRow + 1 : 0;
        m_skipping = m_skippedInRow < inRow;
        if (!m_skipping)
            m_skippedInRow = 0;
    }

    // While every frame is drawn, falling behind real time is what tells that
    // it is too much. While alternating, the game keeps up and that says
    // nothing about drawing them all, so that is tried again after a while,
    // and less and less often if it keeps failing. A drawn frame that takes
    // too long on its own (a renderer that works on this thread) puts it off.
    void FrameSkipper::followLoad(uint64_t tick, uint64_t vblankMicros, Clock::time_point now)
    {
        const double host = std::chrono::duration<double, std::micro>(now - m_frameHost).count();
        if (tick <= m_frameTick || host > kPauseMicros)
            return;
        const double ratio = host / (static_cast<double>(tick - m_frameTick) * static_cast<double>(vblankMicros));
        m_lag = m_lag * 0.75 + ratio * 0.25;

        const auto inMode = now - m_modeSince;
        if (!m_alternating)
        {
            if (m_lag <= kBehind)
            {
                if (inMode >= kSettled)
                    m_hold = kShortestHold;
                return;
            }
            m_alternating = true;
        }
        else
        {
            if (!m_skipping && ratio > kBehind)
            {
                m_modeSince = now;
                return;
            }
            if (inMode < m_hold || m_lag > kKeepsUp)
                return;
            m_alternating = false;
            m_hold = std::min(m_hold * 2, kLongestHold);
        }
        m_lag = 1.0;
        m_modeSince = now;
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
